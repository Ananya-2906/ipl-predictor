"""Steps 4-5: time-based split, season-by-season CV, model comparison.

Reads  data/processed/features.csv
Writes models/model.joblib        (best model by CV log loss, refit on all training seasons)
       reports/results.csv        (CV and test metrics for every model)
       reports/calibration.png    (predicted vs actual win rate on the test seasons)

Run from the project root:  python src/train.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots to file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from features import FEATURE_COLUMNS, SEED

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "processed" / "features.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"

LAST_TRAIN_SEASON = 2021           # train: 2008-2021, test: 2022-2024
CV_SEASONS = range(2015, 2022)     # validate on each of these, training on all earlier seasons


class ChaseBaseline:
    """Rule, not ML: 'the team batting second wins', with the chase win rate
    learned from training data so it also gives a probability."""

    def fit(self, X, y):
        a_chases = (X["team_a_bats_first"] == 0).astype(int)
        self.p_chase = (y == a_chases).mean()  # share of matches won by the chasing side
        return self

    def predict_proba(self, X):
        p = np.where(X["team_a_bats_first"] == 0, self.p_chase, 1 - self.p_chase)
        return np.column_stack([1 - p, p])


def make_models() -> dict:
    # Settings are fixed up front (not tuned on the test set). Trees are kept
    # small because we have ~870 training rows and a weak signal.
    return {
        "Baseline (chaser wins)": ChaseBaseline(),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=20, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=SEED),
    }


def metrics(y_true, p) -> dict:
    return {
        "accuracy": accuracy_score(y_true, p >= 0.5),
        "log_loss": log_loss(y_true, p),
        "brier": brier_score_loss(y_true, p),
        "roc_auc": roc_auc_score(y_true, p),
    }


def season_cv(model, train: pd.DataFrame) -> dict:
    """Forward-chaining CV: for each season s, fit on seasons < s, predict season s.
    Every validation season is strictly in the 'future' of its training data."""
    y_all, p_all, fold_acc = [], [], []
    for s in CV_SEASONS:
        fit_part = train[train["season"] < s]
        val_part = train[train["season"] == s]
        model.fit(fit_part[FEATURE_COLUMNS], fit_part["target"])
        p = model.predict_proba(val_part[FEATURE_COLUMNS])[:, 1]
        y_all.append(val_part["target"].to_numpy())
        p_all.append(p)
        fold_acc.append(accuracy_score(val_part["target"], p >= 0.5))
    result = metrics(np.concatenate(y_all), np.concatenate(p_all))
    result["acc_std_across_seasons"] = np.std(fold_acc)
    return result


def main() -> None:
    df = pd.read_csv(FEATURES_PATH)
    train = df[df["season"] <= LAST_TRAIN_SEASON]
    test = df[df["season"] > LAST_TRAIN_SEASON]
    print(f"Train: {len(train)} matches (2008-{LAST_TRAIN_SEASON}) | "
          f"Test: {len(test)} matches ({LAST_TRAIN_SEASON + 1}-{df['season'].max()})\n")

    rows, test_probs = [], {}
    for name, model in make_models().items():
        cv = season_cv(model, train)
        # Refit on ALL training seasons, then score the untouched test seasons once.
        model.fit(train[FEATURE_COLUMNS], train["target"])
        p_test = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        test_probs[name] = p_test
        te = metrics(test["target"], p_test)
        rows.append({"model": name,
                     **{f"cv_{k}": v for k, v in cv.items()},
                     **{f"test_{k}": v for k, v in te.items()}})

    results = pd.DataFrame(rows).set_index("model")
    REPORTS.mkdir(exist_ok=True)
    results.round(4).to_csv(REPORTS / "results.csv")

    pd.set_option("display.width", 200)
    print("Cross-validation (seasons 2015-2021, each predicted from earlier seasons):")
    print(results[["cv_accuracy", "cv_acc_std_across_seasons", "cv_log_loss",
                   "cv_brier", "cv_roc_auc"]].round(3).to_string())
    print("\nTest (2022-2024, used once):")
    print(results[["test_accuracy", "test_log_loss", "test_brier", "test_roc_auc"]].round(3).to_string())

    # Uncertainty of a test accuracy: standard error of a proportion.
    se = np.sqrt(0.25 / len(test))
    print(f"\nWith {len(test)} test matches, accuracy has a standard error of about "
          f"{se:.3f}, so a 95% interval is roughly +/- {1.96 * se:.3f}.")

    # Choose the final model by CV log loss (NOT by test score).
    best = results.drop(index="Baseline (chaser wins)")["cv_log_loss"].idxmin()
    final = make_models()[best].fit(train[FEATURE_COLUMNS], train["target"])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"name": best, "model": final, "features": FEATURE_COLUMNS}, MODEL_PATH)
    print(f"\nBest model by CV log loss: {best} -> saved to {MODEL_PATH.relative_to(ROOT)}")

    lr = make_models()["Logistic Regression"].fit(train[FEATURE_COLUMNS], train["target"])
    coefs = pd.Series(lr[-1].coef_[0], index=FEATURE_COLUMNS).sort_values()
    print("\nLogistic Regression coefficients (per 1 std of each feature):")
    print(coefs.round(3).to_string())

    # Calibration plot: when a model says 60%, does team_a win ~60% of the time?
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    for name in ["Logistic Regression", "Random Forest", "XGBoost"]:
        frac, mean_p = calibration_curve(test["target"], test_probs[name], n_bins=5,
                                         strategy="quantile")
        ax.plot(mean_p, frac, "o-", label=name)
    ax.set(xlabel="Predicted P(team_a wins)", ylabel="Actual win rate",
           title="Calibration on test seasons 2022-2024", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration.png", dpi=120)
    print(f"Saved {(REPORTS / 'calibration.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
