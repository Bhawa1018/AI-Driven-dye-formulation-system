"""
app.py
======
Bulk Dye Recipe Assistant - Simple interface for factory dye formulation.
Calculates required dye and chemical quantities for bulk production batches.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config as C                                    # noqa: E402
import viz_theme as T                                 # noqa: E402
from shade_master import build_shade_master           # noqa: E402
from factory_data import dataset_sha256, import_real_data  # noqa: E402

MODEL_PATH = os.path.join(C.MODEL_DIR, "stage_models.joblib")

st.set_page_config(
    page_title="Bulk Dye Recipe Assistant",
    page_icon="??",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------------------------
# Simple, clean styling
# ---------------------------------------------------------------------------
st.markdown(f"""
<style>
  .stApp {{ background: {T.PAGE}; }}
  .block-container {{ padding-top: 1.5rem; max-width: 1400px; }}
  h1, h2, h3, h4 {{ color: {T.INK}; letter-spacing: -0.015em; }}
  h1 {{ font-size: 1.85rem; margin-bottom: 0.2rem; }}

  .kpi {{
      background: {T.SURFACE}; border: 1px solid {T.GRID};
      border-radius: 10px; padding: 14px 16px; height: 100%;
  }}
  .kpi .label {{
      font-size: 0.72rem; text-transform: uppercase; letter-spacing: .06em;
      color: {T.INK_MUTED}; font-weight: 600; margin-bottom: 4px;
  }}
  .kpi .value {{ font-size: 1.6rem; font-weight: 700; color: {T.INK};
                 line-height: 1.15; }}
  .kpi .sub {{ font-size: 0.8rem; color: {T.INK_2}; margin-top: 4px; }}

  .banner {{
      background: {T.SURFACE}; border: 1px solid {T.GRID};
      border-left: 4px solid {T.SERIES[0]};
      border-radius: 8px; padding: 12px 16px; margin: 8px 0 16px 0;
      color: {T.INK_2}; font-size: 0.9rem; line-height: 1.5;
  }}
  .banner.warn {{ border-left-color: {T.STATUS['warning']}; }}
  div[data-testid="stDataFrame"] {{ border: 1px solid {T.GRID}; border-radius: 8px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data and model loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    import joblib
    if os.path.exists(MODEL_PATH):
        try:
            bundle = joblib.load(MODEL_PATH)
            try:
                if bundle.get("dataset_sha256") == dataset_sha256():
                    return bundle
            except Exception:
                return bundle
            return bundle
        except Exception:
            pass

    try:
        C.master_path()
    except FileNotFoundError:
        if not os.path.exists(C.REAL_DATA_XLSX):
            return None
        import_real_data()

    with st.spinner("Preparing dye recipe models from factory records..."):
        import train_stage_models
        return train_stage_models.main()


@st.cache_data(show_spinner=False)
def load_shades() -> pd.DataFrame:
    return build_shade_master()


bundle = load_models()

if bundle is None:
    st.title("Bulk Dye Recipe Assistant")
    st.error(
        "Factory workbook was not found. Please ensure `Data collection real.xlsx` "
        "is present and run `python run_all.py --fast`."
    )
    st.stop()

shades = load_shades()


# ---------------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------------
def build_input_row(sel: dict) -> pd.DataFrame:
    row = {
        "shade_family": sel["family"],
        "depth_class": sel["depth_class"],
        "fabric_structure": sel["structure"],
        "composition": sel["composition"],
        "pretreatment": sel["pretreatment"],
        "special_finish": sel["finish"],
        "dye_class": sel["dye_class"],
        "customer": sel["customer"],
        "gsm": float(sel["gsm"]),
        "cellulose_fraction": C.COMPOSITION_CELLULOSE_FRACTION[sel["composition"]],
        "dye_partition_K": np.nan,
        "n_dyes": int(sel["n_dyes"]),
        "is_repeat": bool(sel["is_repeat"]),
        "labdip_machine": sel["lab_machine"],
        "labdip_batch_kg": 0.01,
        "labdip_liquor_ratio": float(sel["lab_lr"]),
        "labdip_rpm": float(sel["lab_rpm"]),
        "labdip_salt_g_l": float(sel["lab_salt"]),
        "labdip_soda_g_l": float(sel["lab_soda"]),
        "labdip_temp_c": float(sel["lab_temp"]),
        "labdip_time_min": np.nan,
    }
    for j in range(4):
        row[f"labdip_dye{j + 1}_owf"] = float(sel["lab_conc"][j])
    row["labdip_total_owf"] = float(sum(sel["lab_conc"]))

    for stage in C.STAGES[1:]:
        row[f"{stage}_machine"] = sel["stage_machine"][stage]
        row[f"{stage}_batch_kg"] = float(sel["stage_batch"][stage])
        row[f"{stage}_liquor_ratio"] = float(sel["stage_lr"][stage])
        row[f"{stage}_rpm"] = float(sel["stage_rpm"][stage])
    return pd.DataFrame([row])


def predict_all_stages(bundle: dict, row: pd.DataFrame) -> dict:
    import ml_pipeline as M
    out = {}
    for stage, art in bundle["stages"].items():
        X, _, _ = M.build_features(row, "labdip", stage)
        X = X[art["cat_cols"] + art["num_cols"]]
        p = np.asarray(art["model"].predict(X), float)[0]
        rec = {f"dye{j + 1}_owf": float(max(p[j], 0.0)) for j in range(4)}
        rec["salt_g_l"] = float(max(p[4], 0.0))
        rec["soda_g_l"] = float(max(p[5], 0.0))
        rec["trials"] = float(np.clip(p[6], 1.0, C.TRIAL_MAX))
        rec["total_owf"] = sum(rec[f"dye{j + 1}_owf"] for j in range(4))
        rec["r2"] = art["r2_recipe"]
        rec["mape"] = art["mape_dyes_pct"]
        out[stage] = rec
    return out


def kpi(col, label: str, value: str, sub: str = ""):
    col.markdown(
        f"""<div class='kpi'>
          <div class='label'>{label}</div>
          <div class='value'>{value}</div>
          <div class='sub'>{sub}</div>
        </div>""",
        unsafe_allow_html=True
    )


# ===========================================================================
# SIDEBAR - INPUTS
# ===========================================================================
st.sidebar.markdown("## Recipe Inputs")
st.sidebar.caption("Select your shade and enter the bulk batch size.")

shade_names = shades["shade_name"].tolist()
shade_name = st.sidebar.selectbox(
    "Shade",
    shade_names,
    index=0,
    help="Select the required shade from the approved factory records."
)
srow = shades[shades["shade_name"] == shade_name].iloc[0]

bulk_batch_kg = st.sidebar.number_input(
    "Bulk Batch Weight (kg)",
    min_value=10.0,
    max_value=1000.0,
    value=float(srow.get("bulk_batch_kg", 130.0)),
    step=5.0,
    help="Total dry weight of fabric to be dyed in the bulk machine."
)

bulk_lr = st.sidebar.slider(
    "Bulk Liquor Ratio (Water:Fabric)",
    min_value=6.0,
    max_value=20.0,
    value=float(srow.get("bulk_liquor_ratio", 11.5)),
    step=0.5,
    help="Liters of water per 1 kg of fabric."
)

# Optional advanced settings for fabric and lab dip
with st.sidebar.expander("More Settings (Optional)", expanded=False):
    st.caption("Default values are loaded from the approved shade record.")
    
    st.markdown("**Fabric Details**")
    fam_options = sorted(shades["shade_family"].dropna().unique())
    family = st.selectbox(
        "Shade Family", fam_options,
        index=fam_options.index(srow["shade_family"]) if srow["shade_family"] in fam_options else 0
    )
    depth_class = st.selectbox(
        "Depth Class", C.DEPTH_CLASSES,
        index=C.DEPTH_CLASSES.index(srow["depth_class"])
    )
    structures = sorted(shades["fabric_structure"].dropna().unique())
    structure = st.selectbox("Fabric Structure", structures)
    gsm = st.number_input(
        "Fabric Weight (GSM)",
        min_value=50.0, max_value=500.0,
        value=float(srow["gsm"]), step=5.0
    )
    compositions = sorted(shades["composition"].dropna().unique())
    composition = st.selectbox(
        "Composition", compositions,
        index=compositions.index(srow["composition"])
    )
    pretreatments = sorted(shades["pretreatment"].dropna().unique())
    pretreatment = st.selectbox(
        "Pre-treatment", pretreatments,
        index=pretreatments.index(srow["pretreatment"])
    )
    finishes = sorted(shades["special_finish"].dropna().unique())
    finish = st.selectbox(
        "Special Finish", finishes,
        index=finishes.index(srow["special_finish"])
    )
    customers = sorted(shades["customer"].dropna().unique())
    customer = st.selectbox(
        "Customer", customers,
        index=customers.index(srow["customer"])
    )
    is_repeat = st.selectbox(
        "Repeat Shade", ["No", "Yes"],
        index=1 if bool(srow["is_repeat"]) else 0
    ) == "Yes"

    st.markdown("**Lab Dip Recipe**")
    dye_classes = sorted(shades["dye_class"].dropna().unique())
    dye_class = st.selectbox(
        "Dye System", dye_classes,
        index=dye_classes.index(srow["dye_class"])
    )
    n_dyes = st.slider("Number of Dyes", 1, 4, int(srow["n_dyes_typical"]))
    primaries = [str(srow.get(f"dye{j}_name", "") or f"Dye {j}") for j in range(1, n_dyes + 1)]

    lab_conc = []
    for j in range(4):
        if j < n_dyes:
            val = float(srow[f"labdip_dye{j + 1}_owf"])
            lab_conc.append(st.number_input(
                f"Lab {primaries[j]} (% owf)",
                min_value=0.0, max_value=10.0, value=val,
                step=0.01, format="%.4f", key=f"c{j}"
            ))
        else:
            lab_conc.append(0.0)

    c_s1, c_s2 = st.columns(2)
    lab_lr = c_s1.number_input("Lab Liquor Ratio", 5.0, 50.0, float(srow["labdip_liquor_ratio"]), step=0.5)
    lab_rpm = c_s2.number_input("Lab RPM", 10.0, 60.0, float(srow.get("labdip_rpm", 30.0)), step=1.0)
    c_s3, c_s4 = st.columns(2)
    lab_salt = c_s3.number_input("Lab Salt (g/L)", 0.0, 100.0, float(srow["labdip_salt_g_l"]), step=1.0)
    lab_soda = c_s4.number_input("Lab Soda (g/L)", 0.0, 40.0, float(srow["labdip_soda_g_l"]), step=0.5)
    lab_temp = st.number_input("Lab Temp (?C)", 40.0, 100.0, float(srow["labdip_temp_c"]), step=1.0)
    lab_machine = st.selectbox("Lab Machine", C.STAGE_MACHINES["labdip"])

    st.markdown("**Machines**")
    bulk_machine = st.selectbox("Bulk Machine", C.STAGE_MACHINES["bulk"])
    bulk_rpm = st.slider("Bulk RPM", 20, 60, int(srow.get("bulk_rpm", 42)))

# Set up stage dictionaries for model inference
stage_batch = {
    "s1kg": 1.0,
    "s7kg": 7.0,
    "minibulk": 25.0,
    "bulk": float(bulk_batch_kg)
}
stage_lr = {
    "s1kg": float(srow.get("s1kg_liquor_ratio", 30.0)),
    "s7kg": float(srow.get("s7kg_liquor_ratio", 25.0)),
    "minibulk": float(srow.get("minibulk_liquor_ratio", 18.0)),
    "bulk": float(bulk_lr)
}
stage_rpm = {
    "s1kg": 30,
    "s7kg": 35,
    "minibulk": 40,
    "bulk": int(bulk_rpm) if "bulk_rpm" in locals() else 42
}
stage_machine = {
    "s1kg": C.STAGE_MACHINES["s1kg"][0],
    "s7kg": C.STAGE_MACHINES["s7kg"][0],
    "minibulk": C.STAGE_MACHINES["minibulk"][0],
    "bulk": bulk_machine if "bulk_machine" in locals() else C.STAGE_MACHINES["bulk"][0]
}

sel = dict(
    family=family if "family" in locals() else srow["shade_family"],
    depth_class=depth_class if "depth_class" in locals() else srow["depth_class"],
    structure=structure if "structure" in locals() else srow["fabric_structure"],
    composition=composition if "composition" in locals() else srow["composition"],
    pretreatment=pretreatment if "pretreatment" in locals() else srow["pretreatment"],
    finish=finish if "finish" in locals() else srow["special_finish"],
    dye_class=dye_class if "dye_class" in locals() else srow["dye_class"],
    customer=customer if "customer" in locals() else srow["customer"],
    gsm=gsm if "gsm" in locals() else float(srow["gsm"]),
    n_dyes=n_dyes if "n_dyes" in locals() else int(srow["n_dyes_typical"]),
    is_repeat=is_repeat if "is_repeat" in locals() else bool(srow["is_repeat"]),
    lab_machine=lab_machine if "lab_machine" in locals() else C.STAGE_MACHINES["labdip"][0],
    lab_lr=lab_lr if "lab_lr" in locals() else float(srow["labdip_liquor_ratio"]),
    lab_rpm=lab_rpm if "lab_rpm" in locals() else float(srow.get("labdip_rpm", 30.0)),
    lab_salt=lab_salt if "lab_salt" in locals() else float(srow["labdip_salt_g_l"]),
    lab_soda=lab_soda if "lab_soda" in locals() else float(srow["labdip_soda_g_l"]),
    lab_temp=lab_temp if "lab_temp" in locals() else float(srow["labdip_temp_c"]),
    lab_time=np.nan,
    lab_conc=lab_conc if "lab_conc" in locals() else [float(srow[f"labdip_dye{j+1}_owf"]) if j < int(srow["n_dyes_typical"]) else 0.0 for j in range(4)],
    stage_batch=stage_batch,
    stage_lr=stage_lr,
    stage_rpm=stage_rpm,
    stage_machine=stage_machine
)


# ===========================================================================
# MAIN SCREEN
# ===========================================================================
st.markdown("# Bulk Dye Recipe Assistant")
st.markdown("Calculate required dyestuffs and chemical weights for bulk production batches.")

total_lab_conc = sum(sel["lab_conc"])
if total_lab_conc <= 0:
    st.warning("Please ensure at least one dye concentration is greater than 0.")
    st.stop()

# Predict recipe for production
row_df = build_input_row(sel)
preds = predict_all_stages(bundle, row_df)
bulk = preds["bulk"]

# Quantities calculation
active_dyes = sel["n_dyes"]
active_primaries = [str(srow.get(f"dye{j}_name", "") or f"Dye {j}") for j in range(1, active_dyes + 1)]

total_water_liters = float(bulk_batch_kg) * float(bulk_lr)
salt_total_kg = (bulk["salt_g_l"] * total_water_liters) / 1000.0
soda_total_kg = (bulk["soda_g_l"] * total_water_liters) / 1000.0

dye_grams = [
    (bulk[f"dye{j + 1}_owf"] / 100.0) * float(bulk_batch_kg) * 1000.0
    for j in range(active_dyes)
]
total_dye_grams = sum(dye_grams)

# Summary Info Banner
st.markdown(
    f"""<div class='banner'>
      <b>Shade:</b> {shade_name} &nbsp;|&nbsp; 
      <b>Batch Weight:</b> {bulk_batch_kg:g} kg &nbsp;|&nbsp; 
      <b>Water Ratio:</b> 1:{bulk_lr:g} ({total_water_liters:,.0f} L) &nbsp;|&nbsp; 
      <b>Fabric:</b> {sel['composition']}, {sel['gsm']:g} GSM
    </div>""",
    unsafe_allow_html=True
)

# 4 Key Metric Cards
c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Fabric Batch Weight", f"{bulk_batch_kg:,.1f} kg", "Dry fabric to dye")
kpi(c2, "Total Water Volume", f"{total_water_liters:,.0f} L", f"Liquor ratio 1:{bulk_lr:g}")
kpi(c3, "Total Dyestuffs", f"{total_dye_grams:,.1f} g", f"Total concentration: {bulk['total_owf']:.4f} % owf")
kpi(c4, "Chemicals Needed", f"{salt_total_kg:,.1f} kg Salt", f"+ {soda_total_kg:,.1f} kg Soda Ash")

st.markdown("")

# ---------------------------------------------------------------------------
# SECTION 1: Required Dyestuffs Table
# ---------------------------------------------------------------------------
st.markdown("### 1. Required Colors / Dyestuffs")
st.caption(f"Exact weight of dyestuff powders to weigh for {bulk_batch_kg:g} kg fabric batch.")

dye_table_data = []
for j in range(active_dyes):
    g_val = dye_grams[j]
    kg_val = g_val / 1000.0
    dye_table_data.append({
        "Dyestuff Name": active_primaries[j],
        "Concentration (% owf)": f"{bulk[f'dye{j + 1}_owf']:.4f} %",
        "Quantity to Weigh (Grams)": f"{g_val:,.1f} g",
        "Quantity to Weigh (Kilograms)": f"{kg_val:.3f} kg",
    })

dye_df = pd.DataFrame(dye_table_data)
st.dataframe(dye_df, hide_index=True, use_container_width=True)

st.markdown("")

# ---------------------------------------------------------------------------
# SECTION 2: Required Chemicals and Water
# ---------------------------------------------------------------------------
st.markdown("### 2. Required Chemicals & Water")
st.caption(f"Chemicals calculated for total liquor volume of {total_water_liters:,.0f} Liters.")

chem_table_data = [
    {
        "Material": "Water (Liquor)",
        "Concentration": f"Ratio 1:{bulk_lr:g}",
        "Quantity to Add": f"{total_water_liters:,.0f} Liters",
        "Notes": "Total water for machine bath"
    },
    {
        "Material": "Common Salt (Glauber's salt)",
        "Concentration": f"{bulk['salt_g_l']:.1f} g / Liter",
        "Quantity to Add": f"{salt_total_kg:,.2f} kg",
        "Notes": "Dissolve in liquor for exhaustion"
    },
    {
        "Material": "Soda Ash",
        "Concentration": f"{bulk['soda_g_l']:.1f} g / Liter",
        "Quantity to Add": f"{soda_total_kg:,.2f} kg",
        "Notes": "Alkali for reactive dye fixation"
    }
]

chem_df = pd.DataFrame(chem_table_data)
st.dataframe(chem_df, hide_index=True, use_container_width=True)

st.markdown("")

# ---------------------------------------------------------------------------
# Download Recipe Card
# ---------------------------------------------------------------------------
combined_download_rows = []
for j in range(active_dyes):
    combined_download_rows.append({
        "Category": "Dye",
        "Item": active_primaries[j],
        "Concentration": f"{bulk[f'dye{j + 1}_owf']:.4f} % owf",
        "Quantity": f"{dye_grams[j]:.1f} g",
        "Batch Size": f"{bulk_batch_kg:g} kg"
    })
combined_download_rows.extend([
    {
        "Category": "Chemical",
        "Item": "Common Salt",
        "Concentration": f"{bulk['salt_g_l']:.1f} g/L",
        "Quantity": f"{salt_total_kg:.2f} kg",
        "Batch Size": f"{bulk_batch_kg:g} kg"
    },
    {
        "Category": "Chemical",
        "Item": "Soda Ash",
        "Concentration": f"{bulk['soda_g_l']:.1f} g/L",
        "Quantity": f"{soda_total_kg:.2f} kg",
        "Batch Size": f"{bulk_batch_kg:g} kg"
    },
    {
        "Category": "Water",
        "Item": "Water Volume",
        "Concentration": f"Ratio 1:{bulk_lr:g}",
        "Quantity": f"{total_water_liters:,.0f} L",
        "Batch Size": f"{bulk_batch_kg:g} kg"
    }
])
download_df = pd.DataFrame(combined_download_rows)

st.download_button(
    "Download Bulk Recipe Card (CSV)",
    download_df.to_csv(index=False).encode("utf-8"),
    file_name=f"bulk_recipe_{shade_name.replace(' ', '_')}_{int(bulk_batch_kg)}kg.csv",
    mime="text/csv"
)

# ---------------------------------------------------------------------------
# Optional: View Smaller Stages (1 kg, 7 kg, Mini-Bulk)
# ---------------------------------------------------------------------------
with st.expander("Show Smaller Stages (1 kg, 7 kg, Mini-Bulk) - Optional", expanded=False):
    stage_rows = []
    for stage in C.STAGES:
        if stage == "labdip":
            rec = {f"dye{j + 1}_owf": sel["lab_conc"][j] for j in range(4)}
            rec.update(salt_g_l=sel["lab_salt"], soda_g_l=sel["lab_soda"], total_owf=total_lab_conc)
            b_kg = 0.01
            lr_val = sel["lab_lr"]
        else:
            rec = preds[stage]
            b_kg = stage_batch[stage]
            lr_val = stage_lr[stage]

        entry = {
            "Stage": C.STAGE_LABELS[stage].split(" (")[0],
            "Batch (kg)": round(b_kg, 2),
            "Liquor Ratio": f"1:{lr_val:.1f}",
            "Total % owf": round(rec["total_owf"], 4),
        }
        for j in range(active_dyes):
            grams = (rec[f"dye{j + 1}_owf"] / 100.0) * b_kg * 1000.0
            entry[f"{active_primaries[j]} (g)"] = round(grams, 2)
        entry["Salt (g/L)"] = round(rec["salt_g_l"], 1)
        entry["Soda (g/L)"] = round(rec["soda_g_l"], 1)
        stage_rows.append(entry)

    all_stages_df = pd.DataFrame(stage_rows)
    st.dataframe(all_stages_df, hide_index=True, use_container_width=True)

st.markdown("---")
st.markdown(
    "<span style='color:#666; font-size:0.85rem;'>"
    "<b>Notice:</b> These recipe recommendations are derived from approved factory production records. "
    "Please verify all weights and conditions with the dye house supervisor before production."
    "</span>",
    unsafe_allow_html=True
)
