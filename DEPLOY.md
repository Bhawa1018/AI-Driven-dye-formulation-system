# Running and deploying the real-data prototype

## Local run

The app reads the approved factory records from `Data collection real.xlsx`.
Keep that workbook in the project root and run:

```powershell
pip install -r requirements.txt
python src/factory_data.py
python run_all.py --fast
streamlit run app.py
```

The first command normalizes the source workbook. The pipeline trains models
from the normalized data and the app checks that a stored model matches the
current dataset before using it.

## Hosting

The source workbook and normalized dataset may contain confidential factory
information. They are excluded from Git. Do not upload or commit them to a
hosting provider, even a private repository, without approval from the data
owner and the organization's data-protection review.

A hosted deployment must provide the authorized real dataset through an
approved private storage mechanism and run `python src/factory_data.py` before
training. The current prototype expects the workbook at the project root; it
is not configured for remote secret/data storage. Until that is approved and
configured, use the app locally.

`RESEARCH_PAPER.md` and historical files under `outputs/` may contain results
from the former synthetic-data workflow. They are not deployment artefacts or
claims about the real-data model.
