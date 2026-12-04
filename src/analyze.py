"""Step 6: interpret the model and explain the weak test result.

1. Logistic Regression coefficients with 95% bootstrap intervals
2. Chase win rate per season (did the chasing edge vanish in 2022-2024?)
3. Where the final model's test predictions go wrong

Reads  data/processed/features.csv, models/model.joblib
Writes reports/coefficients.csv, reports/coefficients.png, reports/chase_by_season.png

Run from the project root:  python src/analyze.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from features import FEATURE_COLUMNS, SEED
from train import LAST_TRAIN_SEASON, make_models

ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "processed" / "features.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORTS = ROOT / "reports"
N_BOOT = 1000


def bootstrap_coefficients(train: pd.DataFrame) -> pd.DataFrame:
    """Refit the LR on N_BOOT resamples (matches drawn with replacement) and take
    the 2.5th / 97.5th percentile of each coefficient. If the interval contains 0,
    the data cannot tell us the direction of that feature's effect."""
    rng = np.random.default_rng(SEED)
    X, y = train[FEATURE_COLUMNS], train["target"]
    full = make_models()["Logistic Regression"].fit(X, y)[-1].coef_[0]
    boots = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(train), len(train))
        model = make_models()["Logistic Regression"].fit(X.iloc[idx], y.iloc[idx])
        boots.append(model[-1].coef_[0])
    boots = np.array(boots)
    out = pd.DataFrame({
        "coef": full,
        "ci_low": np.percentile(boots, 2.5, axis=0),
        "ci_high": np.percentile(boots, 97.5, axis=0),
    }, index=FEATURE_COLUMNS)
    out["odds_ratio"] = np.exp(out["coef"])          # per 1 std of the feature
    out["excludes_zero"] = (out["ci_low"] > 0) | (out["ci_high"] < 0)
    return out.sort_values("coef")


def plot_coefficients(coefs: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    y = np.arange(len(coefs))
    ax.errorbar(coefs["coef"], y,
                xerr=[coefs["coef"] - coefs["ci_low"], coefs["ci_high"] - coefs["coef"]],
                fmt="o", capsize=4)
    ax.axvline(0, color="grey", ls="--")
    ax.set(yticks=y, yticklabels=coefs.index,
           xlabel="Coefficient (log-odds per 1 std), 95% bootstrap CI",
           title=f"Logistic Regression, trained 2008-{LAST_TRAIN_SEASON}")
    fig.tight_layout()
    fig.savefig(REPORTS / "coefficients.png", dpi=120)


def chase_by_season(df: pd.DataFrame) -> pd.DataFrame:
    """Share of matches won by the side batting second, per season, with a
    normal-approximation 95% interval."""
    chaser_won = (df["target"] == (df["team_a_bats_first"] == 0)).astype(int)
    g = chaser_won.groupby(df["season"]).agg(["mean", "count"])
    se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"])
    g["ci_low"], g["ci_high"] = g["mean"] - 1.96 * se, g["mean"] + 1.96 * se
    return g


def two_proportion_test(df: pd.DataFrame) -> tuple:
    chaser_won = (df["target"] == (df["team_a_bats_first"] == 0)).astype(int)
    before = chaser_won[df["season"] <= LAST_TRAIN_SEASON]
    after = chaser_won[df["season"] > LAST_TRAIN_SEASON]
    p_pool = chaser_won.mean()
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / len(before) + 1 / len(after)))
    z = (before.mean() - after.mean()) / se
    return before.mean(), after.mean(), z, 2 * norm.sf(abs(z))


def plot_chase(g: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    test = g.index > LAST_TRAIN_SEASON
    for mask, colour, label in [(~test, "tab:blue", "train seasons"),
                                (test, "tab:red", "test seasons")]:
        ax.errorbar(g.index[mask], g["mean"][mask],
                    yerr=[g["mean"][mask] - g["ci_low"][mask], g["ci_high"][mask] - g["mean"][mask]],
                    fmt="o", capsize=3, color=colour, label=label)
    ax.axhline(0.5, color="grey", ls="--")
    ax.set(xlabel="Season", ylabel="Chasing side win rate",
           title="Did the chasing advantage disappear? (95% CI per season)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "chase_by_season.png", dpi=120)


def main() -> None:
    df = pd.read_csv(FEATURES_PATH)
    train = df[df["season"] <= LAST_TRAIN_SEASON]
    test = df[df["season"] > LAST_TRAIN_SEASON]
    REPORTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    # 1. What did the model learn?
    coefs = bootstrap_coefficients(train)
    coefs.round(3).to_csv(REPORTS / "coefficients.csv")
    plot_coefficients(coefs)
    print(f"1. LR coefficients with 95% bootstrap CI ({N_BOOT} resamples):")
    print(coefs.round(3).to_string(), "\n")

    # 2. Did the chasing edge disappear?
    g = chase_by_season(df)
    plot_chase(g)
    print("2. Chasing side win rate per season:")
    print(g.round(3).to_string())
    b, a, z, p = two_proportion_test(df)
    print(f"\n   2008-{LAST_TRAIN_SEASON}: {b:.3f} | {LAST_TRAIN_SEASON + 1}-{df['season'].max()}: "
          f"{a:.3f} | z = {z:.2f}, p = {p:.4f}")

    # The other significant feature: does the home side still win more often?
    h = df[df["home"] != 0]
    home_won = (h["target"] == (h["home"] == 1)).astype(int)
    period = np.where(h["season"] <= LAST_TRAIN_SEASON, "train seasons", "test seasons")
    print("   Home side win rate (matches with a home team):")
    print(home_won.groupby(period).agg(["mean", "count"]).round(3).to_string(), "\n")

    # 3. Where does the final model fail on the test seasons?
    saved = joblib.load(MODEL_PATH)
    p_test = saved["model"].predict_proba(test[saved["features"]])[:, 1]
    t = test.assign(pred=(p_test >= 0.5).astype(int))
    t["correct"] = t["pred"] == t["target"]
    t["picked_chaser"] = t["pred"] == (t["team_a_bats_first"] == 0)
    print("3. Final model on the test seasons:")
    print(f"   Picks the chasing side in {t['picked_chaser'].mean():.0%} of matches")
    print(t.groupby("season")["correct"].agg(accuracy="mean", matches="count").round(3).to_string())
    print(t.groupby("picked_chaser")["correct"].agg(accuracy="mean", matches="count").round(3).to_string())
    print(f"\n   Mean |p - 0.5| on test: {np.abs(p_test - 0.5).mean():.3f} "
          f"(how far from a coin flip the model is willing to go)")


if __name__ == "__main__":
    main()
