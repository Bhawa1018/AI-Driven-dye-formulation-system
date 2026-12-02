"""Import approved factory job cards into the modelling schema."""

from __future__ import annotations

import hashlib
import os
from datetime import time

import numpy as np
import pandas as pd

try:
    from . import config as C
except ImportError:
    import config as C


SOURCE_XLSX = C.REAL_DATA_XLSX

STAGE_COLUMNS = {
    "labdip": {
        "batch": None, "lr": "LAB DIP LIQUOR RATIO", "rpm": "RPM",
        "dyes": ["APPROVED DYE (%) - DYE 1", "APPROVED DYE (%) - DYE 2",
                 "APPROVED DYE (%) - DYE 3", "APPROVED DYE (%) - DYE 4"],
        "salt": "SALT LAB DIP (GRAM PER LITER)",
        "soda": "SODA LAB DIP (GRAM PER LITER)", "temp": "TEPERATURE",
        "time": None, "trials": "NUMBER OF TRIALS", "machine": None,
    },
    "s1kg": {
        "batch": "Actual weigt for 1 kg sample", "lr": "liquor ratio ",
        "rpm": "RPM.1",
        "dyes": ["APPROVED DYE (%) - DYE 1.1", "APPROVED DYE (%) - DYE 2.1",
                 "APPROVED DYE (%) - DYE 3.1", "APPROVED DYE (%) - DYE 4.1"],
        "salt": "salt (gram per leter)", "soda": "soda ash (gram per leter)",
        "temp": "temperate", "time": "Dyeing time", "trials": "trials ",
        "machine": "machine type of 1kg sample",
    },
    "s7kg": {
        "batch": "Actual weigt for 7 kg sample", "lr": "liquor ratio .1",
        "rpm": "RPM.2",
        "dyes": ["APPROVED DYE (%) - DYE 1.2", "APPROVED DYE (%) - DYE 2.2",
                 "APPROVED DYE (%) - DYE 3.2", "APPROVED DYE (%) - DYE 4.2"],
        "salt": "salt (gram per leter).1", "soda": "soda ash (gram per leter).1",
        "temp": "temperate.1", "time": "Dyeing time.1", "trials": "trials .1",
        "machine": "machine type of 7 kg sample",
    },
    "minibulk": {
        "batch": "Actual weigt for mini bulk sample", "lr": "liquor ratio .2",
        "rpm": "RPM.3",
        "dyes": ["APPROVED DYE (%) - DYE 1.3", "APPROVED DYE (%) - DYE 2.3",
                 "APPROVED DYE (%) - DYE 3.3", "APPROVED DYE (%) - DYE 4.3"],
        "salt": "salt (gram per leter).2",
        "soda": "soda ash (gram per leter).2", "temp": "temperate.2",
        "time": "Dyeing time.2", "trials": "trials .2",
        "machine": "machine type of mini bulk sample",
    },
    "bulk": {
        "batch": "Actual weigt for  bulk sample", "lr": "liquor ratio .3",
        "rpm": "RPM.4",
        "dyes": ["APPROVED DYE (%) - DYE 1.4", "APPROVED DYE (%) - DYE 2.4",
                 "APPROVED DYE (%) - DYE 3.4", "APPROVED DYE (%) - DYE 4.4"],
        "salt": "salt (gram per leter).3", "soda": "soda ash (gram per leter).3",
        "temp": "temperate.3", "time": "Dyeing time.3", "trials": "trials .3",
        "machine": "machine type of  bulk sample",
    },
}


def _number(series: pd.Series, column: str) -> pd.Series:
    result = pd.to_numeric(series, errors="coerce")
    if result.isna().any():
        rows = result.index[result.isna()].tolist()[:5]
        raise ValueError(f"Column {column!r} has non-numeric or missing values at rows {rows}")
    return result.astype(float)


def _liquor_ratio(value) -> float:
    if isinstance(value, time):
        ratio = float(value.minute)
    elif isinstance(value, pd.Timestamp):
        ratio = float(value.minute)
    elif isinstance(value, (int, float, np.number)):
        ratio = float(value)
    else:
        text = str(value).strip()
        if ":" in text:
            parts = text.split(":")
            ratio = float(parts[1])
        else:
            ratio = float(text)
    if not 1 <= ratio <= 100:
        raise ValueError(f"Liquor ratio must be in the range 1:1 to 1:100; got {value!r}")
    return ratio


def _composition(label: str) -> tuple[str, float]:
    text = " ".join(str(label).upper().replace("%", " % ").split())
    cotton_pct = 100.0 if "100" in text else None
    if cotton_pct is None:
        import re
        match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*COTTON", text)
        if match is None:
            raise ValueError(f"Cannot determine cotton fraction from {label!r}")
        cotton_pct = float(match.group(1))
    if cotton_pct >= 99.5:
        return "100% Cotton", 1.0
    return f"Cotton-Spandex ({cotton_pct:g}/{100 - cotton_pct:g})", cotton_pct / 100.0


def _canonicalize(raw: pd.DataFrame) -> pd.DataFrame:
    required = {
        "JOB ID", "SHADE CODE ", "VISIBLE COLOUR", "DEPTH CLASS", "BUYER",
        "REPETED OT NOT", "FABRIC TYPE", "FIBRE COMPOSITION", "GSM",
        "IS IT PRE THREATED OR NOT", "SPECIAL FINISHED", "DYE CLASS",
        "NUMBER OF DYE", "APPROVAL STATUS", "PROCESS REMARK",
    }
    for spec in STAGE_COLUMNS.values():
        required.update(spec["dyes"])
        required.update(x for x in spec.values() if isinstance(x, str))
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Workbook is missing required columns: {missing}")

    approved = raw["APPROVAL STATUS"].astype(str).str.strip().str.casefold() == "approved"
    raw = raw.loc[approved].copy()
    if raw.empty:
        raise ValueError("The workbook contains no approved job-card rows.")
    if raw["JOB ID"].astype(str).duplicated().any():
        raise ValueError("Approved job IDs must be unique.")

    out = pd.DataFrame(index=raw.index)
    out["job_id"] = raw["JOB ID"].astype(str).str.strip()
    out["shade_code"] = raw["SHADE CODE "].astype(str).str.strip()
    out["shade_name"] = out["shade_code"]
    out["shade_family"] = raw["VISIBLE COLOUR"].astype(str).str.strip().str.title()
    out["depth_class"] = (
        raw["DEPTH CLASS"].astype(str).str.strip().str.casefold()
        .map({"light": "Pastel/Light", "medium": "Medium",
              "dark": "Dark", "deep": "Extra Dark"})
    )
    if out["depth_class"].isna().any():
        bad = raw.loc[out["depth_class"].isna(), "DEPTH CLASS"].unique().tolist()
        raise ValueError(f"Unmapped depth classes: {bad}")
    out["customer"] = raw["BUYER"].astype(str).str.strip().str.upper()
    out["is_repeat"] = raw["REPETED OT NOT"].astype(str).str.strip().str.upper().eq("YES")
    out["fabric_structure"] = raw["FABRIC TYPE"].astype(str).str.strip().str.title()
    compositions = raw["FIBRE COMPOSITION"].map(_composition)
    out["composition"] = compositions.map(lambda item: item[0])
    out["cellulose_fraction"] = compositions.map(lambda item: item[1])
    out["gsm"] = _number(raw["GSM"], "GSM")
    out["pretreatment"] = (
        raw["IS IT PRE THREATED OR NOT"].astype(str).str.strip().str.upper()
        .map({"YES": "Pre-treated", "NO": "Not pre-treated"})
    )
    if out["pretreatment"].isna().any():
        raise ValueError("Pre-treatment values must be YES or NO.")
    out["special_finish"] = raw["SPECIAL FINISHED"].fillna("None").astype(str).str.strip()
    out["dye_class"] = raw["DYE CLASS"].astype(str).str.strip().str.title()
    out["dye_class_raw"] = raw["DYE CLASS"].astype(str).str.strip()
    out["n_dyes"] = _number(raw["NUMBER OF DYE"], "NUMBER OF DYE").astype(int)
    out["approval_status"] = raw["APPROVAL STATUS"].astype(str).str.strip()
    out["process_remark"] = raw["PROCESS REMARK"].fillna("").astype(str).str.strip()
    out["dye_partition_K"] = np.nan

    for stage, spec in STAGE_COLUMNS.items():
        if stage == "labdip":
            out[f"{stage}_batch_kg"] = 0.01
            out[f"{stage}_machine"] = "Lab Dip (machine not recorded)"
        else:
            out[f"{stage}_batch_kg"] = _number(raw[spec["batch"]], spec["batch"])
            out[f"{stage}_machine"] = (
                raw[spec["machine"]].astype(str).str.strip().str.title()
            )
        out[f"{stage}_liquor_ratio"] = raw[spec["lr"]].map(_liquor_ratio)
        out[f"{stage}_rpm"] = _number(raw[spec["rpm"]], spec["rpm"])
        out[f"{stage}_salt_g_l"] = _number(raw[spec["salt"]], spec["salt"])
        out[f"{stage}_soda_g_l"] = _number(raw[spec["soda"]], spec["soda"])
        out[f"{stage}_temp_c"] = _number(raw[spec["temp"]], spec["temp"])
        out[f"{stage}_time_min"] = (
            np.nan if spec["time"] is None else _number(raw[spec["time"]], spec["time"])
        )
        out[f"{stage}_trials"] = _number(raw[spec["trials"]], spec["trials"]).astype(int)
        for j, column in enumerate(spec["dyes"], start=1):
            out[f"{stage}_dye{j}_owf"] = pd.to_numeric(raw[column], errors="coerce").fillna(0.0)
        dye_cols = [f"{stage}_dye{j}_owf" for j in range(1, 5)]
        out[f"{stage}_total_owf"] = out[dye_cols].sum(axis=1)
        if stage == "labdip":
            out[f"{stage}_adj_factor"] = 1.0
        else:
            out[f"{stage}_adj_factor"] = (
                out[f"{stage}_total_owf"] / out["labdip_total_owf"]
            )

    if not out["n_dyes"].isin([1, 2, 3, 4]).all():
        raise ValueError("Number of dyes must be between 1 and 4.")
    for stage in C.STAGES:
        active = (out[[f"{stage}_dye{j}_owf" for j in range(1, 5)]] > 0).sum(axis=1)
        if not active.eq(out["n_dyes"]).all():
            raise ValueError(
                f"The number of non-zero {stage} dyes does not match NUMBER OF DYE.")
    if (out["labdip_total_owf"] <= 0).any():
        raise ValueError("Every approved row must have a positive lab-dip recipe.")

    for j in range(1, 5):
        out[f"dye{j}_name"] = raw[f"DYE NAME {j:02d}"].fillna("").astype(str).str.strip()
    out["labdip_machine"] = out["labdip_machine"]
    out["corrective_trials"] = sum(out[f"{stage}_trials"] - 1 for stage in C.STAGES)
    out["rft_bulk"] = out["bulk_trials"].eq(1).astype(int)
    return out.reset_index(drop=True)


def dataset_sha256(path: str | None = None) -> str:
    source = path or C.master_path()
    digest = hashlib.sha256()
    with open(source, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def import_real_data(source_path: str = SOURCE_XLSX) -> pd.DataFrame:
    if not os.path.exists(source_path):
        raise FileNotFoundError(
            f"Real factory workbook not found: {source_path}. "
            "Place Data collection real.xlsx in the project root."
        )
    raw = pd.read_excel(source_path, sheet_name=0)
    df = _canonicalize(raw)
    C.write_csv(df, C.MASTER_CSV)

    shade_cols = [
        "shade_code", "shade_name", "shade_family", "depth_class", "n_dyes",
        "dye_class", "gsm", "composition", "pretreatment", "special_finish",
        "customer", "fabric_structure", "is_repeat", "labdip_total_owf",
        "labdip_rpm", "labdip_temp_c",
        "labdip_salt_g_l", "labdip_soda_g_l", "labdip_liquor_ratio",
        "cellulose_fraction",
    ] + [f"labdip_dye{j}_owf" for j in range(1, 5)] + [
        f"dye{j}_name" for j in range(1, 5)
    ]
    shades = df[shade_cols].drop_duplicates("shade_code").copy()
    shades.insert(0, "shade_no", np.arange(1, len(shades) + 1))
    shades["depth_label"] = shades["depth_class"]
    shades["colour_direction"] = shades["shade_family"]
    shades["n_dyes_typical"] = shades["n_dyes"]
    shades["criticality"] = 0.6
    C.write_csv(shades, C.SHADE_MASTER_CSV)

    profile = pd.DataFrame([{
        "source_file": os.path.basename(source_path),
        "approved_jobs": len(df),
        "distinct_shades": df["shade_code"].nunique(),
        "shade_families": df["shade_family"].nunique(),
        "dye_classes": df["dye_class"].nunique(),
        "minimum_bulk_batch_kg": df["bulk_batch_kg"].min(),
        "maximum_bulk_batch_kg": df["bulk_batch_kg"].max(),
        "source_sha256": dataset_sha256(source_path),
    }])
    C.write_csv(profile, os.path.join(C.TBL_DIR, "real_data_profile.csv"))
    print(f"[factory_data] imported {len(df):,} approved jobs from "
          f"{os.path.basename(source_path)}")
    print(f"[factory_data] canonical dataset: {C.MASTER_CSV}")
    return df


if __name__ == "__main__":
    import_real_data()
