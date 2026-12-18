import streamlit as st
import pandas as pd
import numpy as np
from footballedge.engine import prepare_matches, predict_match, expected_value, backtest_1x2

st.set_page_config(page_title="FootballEdge AI", page_icon="⚽", layout="wide")
st.title("⚽ FootballEdge AI")
st.caption("Version 0.1 · Transparent football probability research")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload historical results CSV", type=["csv"])
    st.markdown("Expected columns: `Date, HomeTeam, AwayTeam, FTHG, FTAG`.")
    st.markdown("[Download sample CSV](https://www.football-data.co.uk/)")
    st.divider()
    st.caption("Predictions are estimates, not guarantees. Start with paper tracking.")

if uploaded is None:
    st.info("Upload a historical results CSV to activate the prediction dashboard.")
    st.subheader("Getting started")
    st.markdown("""
    1. Visit [Football-Data.co.uk](https://www.football-data.co.uk/).
    2. Download a league/season CSV.
    3. Upload it in the sidebar.
    4. Select teams and generate probabilities.

    You can combine multiple compatible league/season files into one CSV.
    Keep competitions separate when possible: this baseline model estimates rates
    within the uploaded dataset.
    """)
    st.stop()

try:
    raw = pd.read_csv(uploaded)
    matches = prepare_matches(raw)
except Exception as exc:
    st.error(f"Could not read this file: {exc}")
    st.stop()

if len(matches) < 50:
    st.warning(f"Only {len(matches)} valid matches found. Predictions may be unstable; aim for at least 100–200 relevant historical matches.")
else:
    st.success(f"Loaded {len(matches):,} valid matches · {matches.Date.min().date()} to {matches.Date.max().date()}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Matches", f"{len(matches):,}")
c2.metric("Teams", f"{len(set(matches.HomeTeam) | set(matches.AwayTeam)):,}")
c3.metric("Avg home goals", f"{matches.FTHG.mean():.2f}")
c4.metric("Avg away goals", f"{matches.FTAG.mean():.2f}")

tab1, tab2, tab3 = st.tabs(["Match predictor", "Backtesting", "Data quality"])

with tab1:
    st.subheader("Analyse a fixture")
    teams = sorted(set(matches.HomeTeam) | set(matches.AwayTeam))
    left, right = st.columns(2)
    home = left.selectbox("Home team", teams, index=0)
    away_options = [t for t in teams if t != home]
    away = right.selectbox("Away team", away_options, index=0)
    odds_col1, odds_col2, odds_col3 = st.columns(3)
    odd_home = odds_col1.number_input("Home odds (optional)", min_value=0.0, value=0.0, step=0.05)
    odd_draw = odds_col2.number_input("Draw odds (optional)", min_value=0.0, value=0.0, step=0.05)
    odd_away = odds_col3.number_input("Away odds (optional)", min_value=0.0, value=0.0, step=0.05)

    if st.button("Generate match analysis", type="primary"):
        if home == away:
            st.error("Choose two different teams.")
        else:
            try:
                p = predict_match(matches, home, away)
                st.markdown(f"### {home} vs {away}")
                st.caption(f"Model scoreline estimate: {p['most_likely_score']} · Expected goals: {p['expected_home_goals']:.2f} – {p['expected_away_goals']:.2f}")
                st.markdown("#### Match result probabilities")
                cols = st.columns(3)
                for col, label, prob in zip(cols, ["Home win", "Draw", "Away win"], [p["home_win"], p["draw"], p["away_win"]]):
                    col.metric(label, f"{prob:.1%}")
                st.markdown("#### All supported markets")
                market_rows = [
                    ("Home win", p["home_win"]), ("Draw", p["draw"]), ("Away win", p["away_win"]),
                    ("Double chance 1X", p["double_chance_1x"]), ("Double chance X2", p["double_chance_x2"]),
                    ("Double chance 12", p["double_chance_12"]),
                    ("BTTS – Yes", p["btts_yes"]), ("BTTS – No", p["btts_no"]),
                ]
                market_rows += [(k, v) for k, v in p.items() if k.startswith(("Over ", "Under "))]
                market_df = pd.DataFrame(market_rows, columns=["Market", "Model probability"])
                market_df["Fair odds (no margin)"] = 1 / market_df["Model probability"].clip(lower=0.001)
                st.dataframe(market_df.style.format({"Model probability":"{:.1%}", "Fair odds (no margin)":"{:.2f}"}), use_container_width=True, hide_index=True)

                odds = {"Home win": odd_home, "Draw": odd_draw, "Away win": odd_away}
                if any(v > 1 for v in odds.values()):
                    st.markdown("#### Optional odds comparison")
                    ev_rows = []
                    for (name, prob), (_, odd) in zip(market_rows[:3], odds.items()):
                        if odd > 1:
                            ev_rows.append({"Market": name, "Odds": odd, "Model probability": prob,
                                            "Expected value": expected_value(prob, odd)})
                    if ev_rows:
                        ev_df = pd.DataFrame(ev_rows)
                        st.dataframe(ev_df.style.format({"Odds":"{:.2f}", "Model probability":"{:.1%}", "Expected value":"{:+.1%}"}), use_container_width=True, hide_index=True)
                st.caption(f"Historical home sample: {p['home_sample']} matches · away sample: {p['away_sample']} matches. Small samples increase uncertainty.")
            except Exception as exc:
                st.error(str(exc))

with tab2:
    st.subheader("Chronological 1X2 backtest")
    st.write("The engine trains on earlier matches and tests on later matches. It does not shuffle dates.")
    min_train = st.slider("Minimum historical training matches", 50, min(500, max(50, len(matches)-1)), min(100, max(50, len(matches)-1)), 10)
    if st.button("Run backtest"):
        with st.spinner("Evaluating matches in date order..."):
            results, warning = backtest_1x2(matches, min_train=min_train)
        if warning:
            st.warning(warning)
        else:
            a, b, c = st.columns(3)
            a.metric("Test matches", f"{len(results):,}")
            a.metric("Top-pick accuracy", f"{results.Correct.mean():.1%}")
            c.metric("Mean Brier score", f"{results.Brier.mean():.3f}")
            st.dataframe(results.tail(100), use_container_width=True, hide_index=True)
            st.download_button("Download backtest results", results.to_csv(index=False), "footballedge_backtest.csv", "text/csv")

with tab3:
    st.subheader("Dataset checks")
    st.write("Date range:", f"{matches.Date.min().date()} to {matches.Date.max().date()}")
    st.write("Duplicate match rows:", int(matches.duplicated(["Date", "HomeTeam", "AwayTeam"]).sum()))
    st.write("Teams with fewer than 5 home or away appearances may have less reliable estimates.")
    appearances = pd.concat([matches.HomeTeam.value_counts(), matches.AwayTeam.value_counts()], axis=1).fillna(0)
    appearances.columns = ["Home matches", "Away matches"]
    st.dataframe(appearances.sort_index(), use_container_width=True)
    st.caption("This baseline does not yet model injuries, lineups, travel, weather, red cards, or market movement.")
