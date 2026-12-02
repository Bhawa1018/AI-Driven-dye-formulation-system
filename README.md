# AI-Driven Dye Formulation & Scale-Up Platform

The project now trains on the approved factory records in
`Data collection real.xlsx`; the synthetic dataset is no longer used by the
main pipeline or the app.

## Run locally

Install dependencies, then import the workbook and rebuild the models:

```powershell
pip install -r requirements.txt
python src/factory_data.py
python run_all.py --fast
streamlit run app.py
```

`python run_all.py` runs the model benchmark with hyper-parameter search.
`--fast` skips that search. `python src/data_generator.py` is retained as a
compatibility command and now imports the real workbook; it does not generate
synthetic records.

## Data flow

1. `src/factory_data.py` reads approved rows from the first sheet of
   `Data collection real.xlsx`.
2. It normalizes the job cards into the modelling schema and writes
   `textile_dyeing_scaleup_master.csv` plus shade records derived from the same
   approved jobs.
3. `src/ml_pipeline.py` benchmarks direct and sequential models using a held-out
   split.
4. `src/train_stage_models.py` trains the four per-stage models used by
   `app.py`.

The workbook currently contains 500 approved jobs and 498 distinct shade
codes. Liquor ratios, stage recipes, trial counts and machine conditions are
read from the source records. Empty fourth-dye cells are treated as zero only
where the source reports fewer than four dyes. Lab-dip dyeing time is not in
the workbook and is not treated as an observed feature.

## Important limitations

- Validation results are estimates from this dataset and its held-out split;
  they are not a guarantee of production performance.
- There are no spectrophotometer ΔE measurements or dye-house cost fields in
  the workbook. The app therefore does not report cost or ROI estimates.
- The previous synthetic-only EDA and cost-benefit scripts are excluded from
  the active pipeline; they stop with an explanatory error if run on this data.
- A 3% relative recipe-error threshold is only an assumed benchmark threshold;
  it is not a measured colour-acceptance specification.
- Check predicted recipes with the dye-house before production use.
- `RESEARCH_PAPER.md` is an earlier draft based on synthetic data and is not a
  report of the current real-data results.

## Source data and privacy

`Data collection real.xlsx` is local source material and is ignored by Git.
Do not publish or commit it unless the data owner has explicitly approved that
sharing. A fresh local checkout needs the workbook in the project root before
running the import or app.
