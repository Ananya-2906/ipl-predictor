# IPL Pre-Match Win Predictor

**Live app:** https://ipl-predictor-ananya.streamlit.app/

Predicts the winner of an IPL match **after the toss, before the first ball**, using only
information available at that moment. The emphasis is on honest evaluation: no
information from the future leaks into features, models are compared with time-based
validation, and the results are reported as they are, including where the model fails.

## Key results

| Model | CV accuracy (2015–21) | CV log loss | Test accuracy (2022–24) | Test log loss |
|---|---|---|---|---|
| Baseline: "chasing side wins" | 0.564 | 0.687 | 0.486 | 0.702 |
| **Logistic Regression (selected)** | 0.547 | **0.685** | 0.450 | 0.718 |
| Random Forest | 0.528 | 0.686 | 0.477 | 0.708 |
| XGBoost | 0.528 | 0.700 | 0.509 | 0.724 |

- **Pre-match features carry a weak signal.** The best models reach about 55% in
  cross-validation and do not beat a one-line "chaser wins" rule.
- **On 2022–2024 every model is at chance.** With 218 test matches the standard error
  of accuracy is about 3.4 points, so 45–51% is consistent with a coin flip.
- **Why:** the model relies on two edges, batting second and home advantage, and both
  weakened after 2021 (see below).

## What the model learned

Logistic Regression coefficients with 95% intervals from 1,000 bootstrap refits
(trained on 2008–2021, features standardised):

![Coefficients](reports/coefficients.png)

| Feature | Coefficient | 95% CI | Clear effect? |
|---|---|---|---|
| Team bats first | −0.23 | [−0.38, −0.10] | Yes: chasing helps |
| Home advantage | +0.18 | [+0.05, +0.33] | Yes |
| Recent form (last 10) | +0.10 | [−0.05, +0.25] | No |
| Venue record | +0.07 | [−0.08, +0.22] | No |
| Won the toss | +0.03 | [−0.11, +0.17] | No |
| Head-to-head | 0.00 | [−0.14, +0.15] | No |

## Why the test seasons fail

![Chase win rate by season](reports/chase_by_season.png)

| | 2008–2021 | 2022–2024 |
|---|---|---|
| Chasing side win rate | 55.5% | 48.6% |
| Home side win rate | 55.4% | 48.9% |

The final model backs the chasing side in 81% of test matches, so its accuracy fell
with that edge. The drop in the chase win rate is suggestive but **not significant at
5%** (two-proportion z = 1.82, p = 0.068), and single seasons vary widely
(2015: 44%, 2016: 68%). Possible causes, **not tested here**: the Impact Player rule
from 2023, and the 2022 league stage being played at a few venues in Maharashtra.

![Calibration](reports/calibration.png)

## Method

**Data.** [IPL Complete Dataset 2008–2024](https://www.kaggle.com/datasets/patrickb1912/ipl-complete-dataset-20082020)
(built from [Cricsheet](https://cricsheet.org)), 1,095 matches. See [data/README.md](data/README.md).

**Cleaning** (`src/clean.py`)
- Merged renamed franchises (e.g. Delhi Daredevils → Delhi Capitals, Kings XI Punjab →
  Punjab Kings). Kept Deccan Chargers / Sunrisers Hyderabad separate because they are
  different franchises, not renamings.
- Normalised 58 venue spellings to 36 grounds. Took the season from the match date.
- Dropped 5 no-result matches. Kept ties (decided by super over), D/L results and playoffs.

**Features** (`src/features.py`): one row per match, 1,090 rows.

| Feature | Meaning |
|---|---|
| `form_diff` | Win rate over each team's last 10 matches, team A minus team B |
| `h2h_a` | Team A's win rate in past meetings with team B |
| `venue_diff` | Win rate at this venue, team A minus team B |
| `home` | +1 team A at home, −1 team B at home, 0 neutral |
| `team_a_won_toss` | 1 / 0 |
| `team_a_bats_first` | 1 / 0, from toss winner and decision |

- **No leakage by construction:** matches are processed in date order. Each match's
  features are read from the history *before* its own result is added.
- **Leakage test:** flipping every result from 2024 onwards must leave all earlier
  features unchanged. It does.
- **Random team order:** each match is randomly oriented as team A vs team B, because
  the raw `team1` column hides home advantage. Home is then added back as an explicit
  feature.
- Win rates use +1/+2 smoothing, so a team with no history starts at 0.5.

**Evaluation** (`src/train.py`)
- **Time-based split:** train on 2008–2021 (872 matches), test once on 2022–2024
  (218 matches). A random split would let the model learn from the future.
- **Forward-chaining CV** for model selection: for each season 2015–2021, train on all
  earlier seasons and predict that season.
- **Selection by CV log loss**, not test accuracy. Log loss rewards calibrated
  probabilities, which is what the app shows.
- Metrics: accuracy, log loss, Brier score, ROC-AUC, plus a calibration plot.

**Interpretation** (`src/analyze.py`): bootstrap coefficient intervals, chase and home
win rates by season, a two-proportion z-test, and test accuracy broken down by season.

**App** (`app.py`)
- Refits the selected model on all seasons (2008–2024) and computes features for a new
  fixture with the same `History` class used in training, so training and serving
  cannot drift apart.
- Averages the log-odds over both team orders, so swapping the teams gives the same
  answer. Because the intercept then cancels, the prediction splits exactly into one
  contribution per feature, shown in the "Why?" chart.

## Limitations

- **Pre-match only.** The model has no playing XIs, injuries, player form, pitch or
  weather. Those matter more than anything used here.
- **Data ends with the 2024 final.** The app knows nothing about 2025 or later seasons.
- **Small sample:** about 70 matches a season, so season-level effects are noisy.
- **Home grounds are hand-coded** (`HOME_GROUNDS` in `src/features.py`) and approximate.

## Possible next steps

- Player-level features from ball-by-ball data (`deliveries.csv`), e.g. batting and
  bowling strength of the likely XI.
- An Elo-style team rating instead of fixed-window form.
- Update to newer Cricsheet data and check whether the chasing edge has returned.

## Project structure

```
app.py                 Streamlit app
src/clean.py           raw matches -> data/processed/matches_clean.csv
src/features.py        leakage-safe features -> data/processed/features.csv
src/train.py           CV, model comparison, test, saves models/model.joblib
src/analyze.py         coefficients, chase/home trends, failure analysis
notebooks/01_eda.ipynb exploratory analysis
reports/               results table and plots
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py           # uses the committed processed data
```

To rebuild everything from raw data, download the dataset into `data/raw/`
(see [data/README.md](data/README.md)), then:

```bash
python src/clean.py
python src/features.py
python src/train.py
python src/analyze.py
```
