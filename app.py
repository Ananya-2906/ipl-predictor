"""Streamlit demo: pre-match win probability for an IPL match.

Run from the project root:  streamlit run app.py
"""
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import (CLEAN_PATH, FEATURE_COLUMNS, FEATURES_PATH, HOME_GROUNDS,  # noqa: E402
                      History, orient)
from train import MODEL_PATH, make_models  # noqa: E402

FEATURE_LABELS = {
    "form_diff": "Recent form",
    "h2h_a": "Head-to-head",
    "venue_diff": "Venue record",
    "home": "Home",
    "team_a_won_toss": "Toss",
    "team_a_bats_first": "Batting first",
}


@st.cache_resource
def load():
    """Fit the CV-selected model type on ALL seasons, and replay every match
    into a History so features for a new match use all results to date."""
    name = joblib.load(MODEL_PATH)["name"]
    df = pd.read_csv(FEATURES_PATH)
    model = make_models()[name].fit(df[FEATURE_COLUMNS], df["target"])

    matches = orient(pd.read_csv(CLEAN_PATH, parse_dates=["date"]))
    hist = History()
    for m in matches.itertuples(index=False):
        hist.add_result(m.team_a, m.team_b, m.venue, m.target)

    last = matches["season"].max()
    teams = sorted(matches.loc[matches["season"] == last, ["team1", "team2"]].stack().unique())
    venues = sorted(matches["venue"].unique())
    return name, model, hist, teams, venues, last, matches["date"].max()


def scaled(model, feats: dict) -> np.ndarray:
    x = pd.DataFrame([feats])[FEATURE_COLUMNS]
    return model[:-1].transform(x)[0]


def predict(model, hist, a, b, venue, season, toss_winner, decision):
    """Symmetric prediction: average the log-odds from both team orderings.
    For a linear model the intercept cancels, and the log-odds split exactly
    into one contribution per feature."""
    coef = model[-1].coef_[0]
    z_ab = scaled(model, hist.features(a, b, venue, season, toss_winner, decision))
    z_ba = scaled(model, hist.features(b, a, venue, season, toss_winner, decision))
    contrib = coef * (z_ab - z_ba) / 2          # log-odds pushed towards team a
    p_a = 1 / (1 + np.exp(-contrib.sum()))
    raw = hist.features(a, b, venue, season, toss_winner, decision)
    return p_a, pd.DataFrame({"feature": [FEATURE_LABELS[f] for f in FEATURE_COLUMNS],
                              f"value ({a})": [raw[f] for f in FEATURE_COLUMNS],
                              "contribution": contrib})


st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏")
st.title("IPL pre-match win predictor")

name, model, hist, teams, venues, last_season, last_date = load()
if not hasattr(model[-1], "coef_"):
    st.error(f"This app explains linear models only; the saved model is {name}.")
    st.stop()

st.caption(f"{name} trained on every match from 2008 to {last_season} "
           f"(history up to {last_date:%d %b %Y}). Prediction moment: after the toss, "
           "before the first ball.")

c1, c2 = st.columns(2)
team_a = c1.selectbox("Team 1", teams, index=0)
team_b = c2.selectbox("Team 2", [t for t in teams if t != team_a], index=0)

# Default the venue to a home ground of team 1, if it has one in the data.
home_grounds = [v for v in venues if v in HOME_GROUNDS.get(team_a, set())]
venue = st.selectbox("Venue", venues,
                     index=venues.index(home_grounds[0]) if home_grounds else 0)

c3, c4 = st.columns(2)
toss_winner = c3.radio("Toss won by", [team_a, team_b])
decision = c4.radio("Toss decision", ["bat", "field"], horizontal=True)

season = last_season + 1   # a future match: a normal (non-neutral) season
p_a, table = predict(model, hist, team_a, team_b, venue, season, toss_winner, decision)

st.divider()
m1, m2 = st.columns(2)
m1.metric(team_a, f"{p_a:.0%}")
m2.metric(team_b, f"{1 - p_a:.0%}")
st.progress(float(p_a))

st.subheader("Why?")
st.caption(f"Each bar is a feature's push on the log-odds. Positive favours {team_a}, "
           f"negative favours {team_b}. The bars add up to the prediction.")
# Biggest push at the top; colour shows which team it favours.
chart_data = table.assign(size=table["contribution"].abs(),
                          favours=np.where(table["contribution"] >= 0, team_a, team_b))
chart = alt.Chart(chart_data).mark_bar().encode(
    x=alt.X("contribution:Q", title="Push on log-odds"),
    y=alt.Y("feature:N", title=None,
            sort=alt.EncodingSortField(field="size", order="descending")),
    color=alt.Color("favours:N", title="Favours",
                    scale=alt.Scale(domain=[team_a, team_b], range=["#1f77b4", "#ff7f0e"])),
    tooltip=["feature", alt.Tooltip("contribution:Q", format=".3f")],
)
st.altair_chart(chart)
with st.expander("Feature values"):
    st.dataframe(table.round(3), hide_index=True)

st.warning(
    "Read this as a weak signal, not a forecast. Cross-validated accuracy is about 55%, "
    "and on 2022-2024 the model was no better than a coin flip. Only home advantage and "
    "batting second had a clear effect in training. Pre-match data knows nothing about "
    "playing XIs, injuries or the pitch."
)
