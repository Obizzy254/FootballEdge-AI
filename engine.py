"""Baseline football match probability engine for FootballEdge AI v0.1."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]


def prepare_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize a Football-Data-style results table and remove invalid rows."""
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    df = raw.copy()
    # Handle common variations in source CSV headers.
    normalized = {str(c).strip().lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    aliases = {
        "date": "Date", "hometeam": "HomeTeam", "awayteam": "AwayTeam",
        "fthg": "FTHG", "ftag": "FTAG",
    }
    rename = {}
    for key, target in aliases.items():
        if key not in normalized:
            raise ValueError(
                "CSV is missing required columns. Required: Date, HomeTeam, AwayTeam, FTHG, FTAG."
            )
        rename[normalized[key]] = target
    df = df.rename(columns=rename)
    df = df[REQUIRED_COLUMNS].copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    for col in ("FTHG", "FTAG"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("HomeTeam", "AwayTeam"):
        df[col] = df[col].astype("string").str.strip()
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df[(df["HomeTeam"] != "") & (df["AwayTeam"] != "")]
    df = df[(df["FTHG"] >= 0) & (df["FTAG"] >= 0)]
    df = df[(df["FTHG"] % 1 == 0) & (df["FTAG"] % 1 == 0)]
    df["FTHG"] = df["FTHG"].astype(int)
    df["FTAG"] = df["FTAG"].astype(int)
    return df.sort_values("Date").reset_index(drop=True)


def _team_rates(matches: pd.DataFrame, team: str, league_home: float, league_away: float):
    home = matches[matches["HomeTeam"] == team]
    away = matches[matches["AwayTeam"] == team]
    # Shrink small team samples toward competition averages.
    strength = 5.0
    home_attack = (home["FTHG"].sum() + strength * league_home) / (len(home) + strength)
    home_defence = (home["FTAG"].sum() + strength * league_away) / (len(home) + strength)
    away_attack = (away["FTAG"].sum() + strength * league_away) / (len(away) + strength)
    away_defence = (away["FTHG"].sum() + strength * league_home) / (len(away) + strength)
    return home_attack, home_defence, away_attack, away_defence, len(home) + len(away)


def _poisson_probs(lam: float, max_goals: int = 10):
    probs = [math.exp(-lam)]
    for k in range(1, max_goals + 1):
        probs.append(probs[-1] * lam / k)
    arr = np.array(probs, dtype=float)
    # Fold the tiny tail probability into the final bucket.
    arr[-1] += max(0.0, 1.0 - arr.sum())
    return arr


def _predict_from_history(history: pd.DataFrame, home_team: str, away_team: str):
    if history.empty:
        raise ValueError("There are no historical matches available for this prediction.")
    league_home = max(float(history["FTHG"].mean()), 0.05)
    league_away = max(float(history["FTAG"].mean()), 0.05)
    ha, hd, _, _, hs = _team_rates(history, home_team, league_home, league_away)
    _, _, aa, ad, aws = _team_rates(history, away_team, league_home, league_away)

    # Relative attack/defence strengths, with a modest home advantage.
    home_lambda = league_home * (ha / league_home) * (ad / league_home)
    away_lambda = league_away * (aa / league_away) * (hd / league_away)
    home_lambda = float(np.clip(home_lambda, 0.10, 5.0))
    away_lambda = float(np.clip(away_lambda, 0.10, 5.0))

    hp = _poisson_probs(home_lambda)
    ap = _poisson_probs(away_lambda)
    matrix = np.outer(hp, ap)
    home_win = float(np.tril(matrix, -1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, 1).sum())

    result = {
        "home_win": home_win, "draw": draw, "away_win": away_win,
        "double_chance_1x": home_win + draw,
        "double_chance_x2": draw + away_win,
        "double_chance_12": home_win + away_win,
        "btts_yes": float(matrix[1:, 1:].sum()),
        "btts_no": float(1.0 - matrix[1:, 1:].sum()),
        "expected_home_goals": home_lambda,
        "expected_away_goals": away_lambda,
        "most_likely_score": f"{int(np.unravel_index(np.argmax(matrix), matrix.shape)[0])}-{int(np.unravel_index(np.argmax(matrix), matrix.shape)[1])}",
        "home_sample": int(len(history[history["HomeTeam"] == home_team])),
        "away_sample": int(len(history[history["AwayTeam"] == away_team])),
    }
    total = matrix.copy()
    # Goal-total markets from 0.5 through 5.5.
    for line in range(0, 6):
        over = float(sum(matrix[i, j] for i in range(matrix.shape[0]) for j in range(matrix.shape[1]) if i + j > line))
        result[f"Over {line}.5"] = over
        result[f"Under {line}.5"] = 1.0 - over
    return result


def predict_match(matches: pd.DataFrame, home_team: str, away_team: str) -> dict:
    if home_team == away_team:
        raise ValueError("Home and away teams must be different.")
    return _predict_from_history(matches, home_team, away_team)


def expected_value(probability: float, decimal_odds: float) -> float:
    """Expected net return per unit stake, expressed as a fraction."""
    if decimal_odds <= 1:
        raise ValueError("Decimal odds must be greater than 1.")
    return float(probability * decimal_odds - 1.0)


def backtest_1x2(matches: pd.DataFrame, min_train: int = 100):
    """Expanding-window chronological backtest; returns (results, warning)."""
    df = matches.sort_values("Date").reset_index(drop=True)
    if len(df) <= min_train:
        return pd.DataFrame(), (
            f"Not enough matches for this backtest: {len(df)} available, "
            f"but at least {min_train + 1} are required."
        )
    rows = []
    # Evaluate a manageable chronological sample while preserving order.
    for idx in range(min_train, len(df)):
        history = df.iloc[:idx]
        actual = df.iloc[idx]
        home, away = str(actual["HomeTeam"]), str(actual["AwayTeam"])
        try:
            pred = _predict_from_history(history, home, away)
        except Exception:
            continue
        probs = [pred["home_win"], pred["draw"], pred["away_win"]]
        outcome = 0 if actual["FTHG"] > actual["FTAG"] else (1 if actual["FTHG"] == actual["FTAG"] else 2)
        rows.append({
            "Date": actual["Date"], "HomeTeam": home, "AwayTeam": away,
            "Actual": ["Home", "Draw", "Away"][outcome],
            "Predicted": ["Home", "Draw", "Away"][int(np.argmax(probs))],
            "P(Home)": probs[0], "P(Draw)": probs[1], "P(Away)": probs[2],
            "Correct": int(int(np.argmax(probs)) == outcome),
            "Brier": float(sum((probs[k] - (1.0 if k == outcome else 0.0)) ** 2 for k in range(3))),
        })
    result = pd.DataFrame(rows)
    if result.empty:
        return result, "No matches could be evaluated."
    return result, None
