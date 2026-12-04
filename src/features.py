"""Steps 2-3: turn cleaned matches into one model-ready row per match.

Reads  data/processed/matches_clean.csv
Writes data/processed/features.csv

Prediction moment: AFTER the toss, BEFORE the first ball.
Every feature must be known at that moment.

Leakage guarantee: matches are processed in date order. For each match we
FIRST read features from the running history, and only THEN add this match's
result to the history. So a match can never see its own result or any later one.

Run from the project root:  python src/features.py
"""
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLEAN_PATH = ROOT / "data" / "processed" / "matches_clean.csv"
FEATURES_PATH = ROOT / "data" / "processed" / "features.csv"

SEED = 42
FORM_WINDOW = 10  # "form" = results of a team's last 10 matches

# Seasons with no real home matches: 2009 South Africa, 2020 UAE,
# 2021 and 2022 played at a few neutral Indian venues.
NEUTRAL_SEASONS = {2009, 2020, 2021, 2022}

# Home grounds are public before every season, so using them is not leakage.
# Primary grounds plus the best-known secondary ones; this is an approximation
# (a few one-off "home" games at other grounds are not listed).
HOME_GROUNDS = {
    "Chennai Super Kings": {"MA Chidambaram Stadium"},
    "Delhi Capitals": {"Arun Jaitley Stadium",
                       "Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium"},
    "Kolkata Knight Riders": {"Eden Gardens"},
    "Mumbai Indians": {"Wankhede Stadium"},
    "Punjab Kings": {"Punjab Cricket Association IS Bindra Stadium",
                     "Himachal Pradesh Cricket Association Stadium",
                     "Holkar Cricket Stadium",
                     "Maharaja Yadavindra Singh International Cricket Stadium"},
    "Rajasthan Royals": {"Sawai Mansingh Stadium", "Barsapara Cricket Stadium"},
    "Royal Challengers Bengaluru": {"M Chinnaswamy Stadium"},
    "Sunrisers Hyderabad": {"Rajiv Gandhi International Stadium"},
    "Deccan Chargers": {"Rajiv Gandhi International Stadium"},
    "Gujarat Titans": {"Narendra Modi Stadium"},
    "Gujarat Lions": {"Saurashtra Cricket Association Stadium", "Green Park"},
    "Lucknow Super Giants": {"Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium"},
    "Pune Warriors": {"Maharashtra Cricket Association Stadium"},
    "Rising Pune Supergiant": {"Maharashtra Cricket Association Stadium"},
    "Kochi Tuskers Kerala": {"Nehru Stadium"},
}

FEATURE_COLUMNS = [
    "form_diff",          # team_a recent win rate - team_b recent win rate
    "h2h_a",              # team_a's win rate in past meetings with team_b
    "venue_diff",         # team_a win rate at this venue - team_b's
    "home",               # +1 team_a at home, -1 team_b at home, 0 neither
    "team_a_won_toss",    # 1/0
    "team_a_bats_first",  # 1/0 (follows from toss winner + decision)
]


def orient(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Randomly pick which team is team_a, so column order carries no meaning."""
    df = df.copy()
    swap = np.random.default_rng(seed).random(len(df)) < 0.5
    df["team_a"] = np.where(swap, df["team2"], df["team1"])
    df["team_b"] = np.where(swap, df["team1"], df["team2"])
    df["target"] = (df["winner"] == df["team_a"]).astype(int)
    return df


def smoothed_rate(wins: int, games: int) -> float:
    """Win rate with +1/+2 smoothing: 0 games -> 0.5, and small samples are
    pulled towards 0.5 instead of jumping to 0 or 1."""
    return (wins + 1) / (games + 2)


def is_home(team: str, venue: str, season: int) -> int:
    if season in NEUTRAL_SEASONS:
        return 0
    return int(venue in HOME_GROUNDS.get(team, set()))


class History:
    """Running record of past results. Training and the app both use this class,
    so features are computed by exactly the same code in both places."""

    def __init__(self):
        self.recent = defaultdict(lambda: deque(maxlen=FORM_WINDOW))  # team -> last results (1/0)
        self.h2h = defaultdict(lambda: [0, 0])                        # (team, opp) -> [wins, games]
        self.at_venue = defaultdict(lambda: [0, 0])                   # (team, venue) -> [wins, games]

    def features(self, a: str, b: str, venue: str, season: int,
                 toss_winner: str, toss_decision: str) -> dict:
        """Features for a match between a and b, using only results added so far."""
        form_a = smoothed_rate(sum(self.recent[a]), len(self.recent[a]))
        form_b = smoothed_rate(sum(self.recent[b]), len(self.recent[b]))
        a_won_toss = int(toss_winner == a)
        return {
            "form_diff": form_a - form_b,
            "h2h_a": smoothed_rate(*self.h2h[(a, b)]),
            "venue_diff": smoothed_rate(*self.at_venue[(a, venue)])
                          - smoothed_rate(*self.at_venue[(b, venue)]),
            "home": is_home(a, venue, season) - is_home(b, venue, season),
            "team_a_won_toss": a_won_toss,
            # a bats first if (a won toss AND chose bat) or (a lost toss AND b chose field)
            "team_a_bats_first": int(a_won_toss == (toss_decision == "bat")),
        }

    def add_result(self, a: str, b: str, venue: str, a_won: int) -> None:
        self.recent[a].append(a_won)
        self.recent[b].append(1 - a_won)
        for team, opp, won in [(a, b, a_won), (b, a, 1 - a_won)]:
            self.h2h[(team, opp)][0] += won
            self.h2h[(team, opp)][1] += 1
            self.at_venue[(team, venue)][0] += won
            self.at_venue[(team, venue)][1] += 1


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df must be sorted by date and already oriented."""
    hist = History()
    rows = []
    for m in df.itertuples(index=False):
        # 1) Read features from history (matches strictly before this one).
        rows.append(hist.features(m.team_a, m.team_b, m.venue, m.season,
                                  m.toss_winner, m.toss_decision))
        # 2) Only now add this match's result to the history.
        hist.add_result(m.team_a, m.team_b, m.venue, m.target)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def check_no_lookahead(df: pd.DataFrame) -> None:
    """Leakage test: flip the result of every match from the first match of the
    last season (row k) onwards. Features of rows 0..k must not change.
    Rows before k catch features that peek at later matches; row k itself
    catches a feature that peeks at its OWN match's result."""
    df = df.reset_index(drop=True)
    last = df["season"].max()
    k = df.index[df["season"] == last][0]
    corrupted = df.copy()
    corrupted.loc[k:, "target"] = 1 - corrupted.loc[k:, "target"]

    before = build_features(df).loc[:k, FEATURE_COLUMNS]
    after = build_features(corrupted).loc[:k, FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(before, after)
    print(f"Leakage test passed: flipping results from {last} onwards leaves "
          f"every earlier feature (and the first {last} match) unchanged")


def main() -> None:
    df = pd.read_csv(CLEAN_PATH, parse_dates=["date"])
    df = orient(df)
    assert (df["target"] == (df["winner"] == df["team_a"])).all()
    print(f"{len(df)} matches, team_a win rate = {df['target'].mean():.3f}")

    check_no_lookahead(df)
    feats = build_features(df)

    keep = ["id", "season", "date", "match_type", "venue", "team_a", "team_b",
            "toss_winner", "toss_decision"] + FEATURE_COLUMNS + ["target"]
    feats[keep].to_csv(FEATURES_PATH, index=False)
    print(f"Saved {FEATURES_PATH.relative_to(ROOT)}")

    # Sanity check on early seasons only (we must not "peek" at the test seasons).
    early = feats[feats["season"] <= 2021]
    print("\nCorrelation with target (seasons <= 2021):")
    print(early[FEATURE_COLUMNS + ["target"]].corr()["target"].drop("target").round(3).to_string())


if __name__ == "__main__":
    main()
