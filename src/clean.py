"""Step 1: clean the raw IPL matches file.

Reads  data/raw/matches.csv
Writes data/processed/matches_clean.csv

Run from the project root:  python src/clean.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "matches.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "matches_clean.csv"

# Columns that contain team names. A rename must be applied to ALL of them,
# otherwise e.g. winner says "Delhi Capitals" while team1 says "Delhi Daredevils".
TEAM_COLUMNS = ["team1", "team2", "toss_winner", "winner"]


# Map every old/variant team name to its latest name.
# Deccan Chargers / Sunrisers Hyderabad and Gujarat Lions / Gujarat Titans
# are deliberately NOT merged: they are different franchises.
TEAM_RENAMES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


# Venue fix, step 1: keep the text before the first comma,
#   "Eden Gardens, Kolkata" -> "Eden Gardens".
# Venue fix, step 2: map grounds that were renamed or spelled differently.
VENUE_RENAMES = {
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Punjab Cricket Association Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Sheikh Zayed Stadium": "Zayed Cricket Stadium",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
}


def clean_venue(name: str) -> str:
    short = name.split(",")[0].strip()
    return VENUE_RENAMES.get(short, short)


def filter_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Drop no-result matches; keep ties (super-over winner), D/L and playoffs."""
    return df[df["winner"].notna()].copy()


def check(df: pd.DataFrame) -> None:
    """Sanity checks. If any of these fail, the cleaning has a bug."""
    teams = set(df["team1"]) | set(df["team2"])
    assert df["winner"].notna().all(), "some matches have no winner"
    assert ((df["winner"] == df["team1"]) | (df["winner"] == df["team2"])).all(), \
        "winner is not one of the two teams (a rename was missed in some column)"
    assert ((df["toss_winner"] == df["team1"]) | (df["toss_winner"] == df["team2"])).all(), \
        "toss winner is not one of the two teams"
    assert df["date"].is_monotonic_increasing, "matches are not in date order"
    print(f"{len(teams)} teams: {sorted(teams)}")
    print(f"{df['venue'].nunique()} venues")


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    print(f"Raw: {len(df)} matches")

    df["date"] = pd.to_datetime(df["date"])
    df["season"] = df["date"].dt.year  # raw labels like '2007/08' are inconsistent

    for col in TEAM_COLUMNS:
        df[col] = df[col].replace(TEAM_RENAMES)
    df["venue"] = df["venue"].apply(clean_venue)

    df = filter_matches(df)

    # Chronological order matters for every later step (features, split).
    # 'id' breaks ties when two matches are on the same day.
    df = df.sort_values(["date", "id"]).reset_index(drop=True)

    keep = ["id", "season", "date", "match_type", "venue", "team1", "team2",
            "toss_winner", "toss_decision", "winner", "result", "method"]
    df = df[keep]

    check(df)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Clean: {len(df)} matches -> {CLEAN_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
