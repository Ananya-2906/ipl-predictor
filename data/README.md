# Data

## Source

**IPL Complete Dataset (2008–2024)** by Patrick B on Kaggle:
https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020

The data is built from ball-by-ball records published by Cricsheet (https://cricsheet.org).

## Files (place in `data/raw/`)

| File | Rows | Contents |
|---|---|---|
| `matches.csv` | 1,095 | One row per match: season, date, venue, teams, toss winner and decision, winner, result type |
| `deliveries.csv` | ~260k | One row per ball. Not used by the current model, which only needs match-level data |

Coverage: IPL 2008 to 2024. Seasons are labelled inconsistently in the raw file
(e.g. `2007/08`, `2009/10`, `2020/21`), so the cleaning step takes the year from `date` instead.

## How to download

Either download the zip from the Kaggle page and extract both CSVs into `data/raw/`, or:

```python
import kagglehub, shutil, os
path = kagglehub.dataset_download("patrickb1912/ipl-complete-dataset-20082020")
for f in ["matches.csv", "deliveries.csv"]:
    shutil.copy(os.path.join(path, f), "data/raw/")
```

`data/processed/` is created by the pipeline. Its two small CSVs are committed so the
Streamlit app can run online without the raw data; rerun the pipeline to regenerate them.
