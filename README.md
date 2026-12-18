# FootballEdge AI — v0.1 (dual-deployment package)

A free, transparent football probability research dashboard designed to run locally on Windows and online through Streamlit Community Cloud.

## Features
- Upload Football-Data-style CSV files.
- Estimate 1X2, double chance, BTTS and goal totals probabilities.
- Convert probabilities to fair odds.
- Compare manually entered 1X2 odds with model probabilities.
- Run a chronological expanding-window 1X2 backtest.
- Inspect dataset coverage and team sample sizes.

## A. Run on Windows

1. Install Python 3.10 or newer from https://www.python.org/downloads/ (enable **Add Python to PATH** during installation).
2. Extract this project folder.
3. Double-click `run_windows.bat`.
4. The script creates a virtual environment, installs dependencies and starts the dashboard.
5. Open the local address printed in the terminal (normally http://localhost:8501).

You can also run manually:

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## B. Deploy online for browser access

The easiest free initial host is Streamlit Community Cloud. Deployment requires a GitHub account.

1. Create a new GitHub repository for this project.
2. Upload `app.py`, `requirements.txt`, the `footballedge/` folder, and `.streamlit/config.toml`.
3. Do not upload `.venv/`, `__pycache__/`, private datasets, or credentials.
4. Visit https://share.streamlit.io/ and sign in with GitHub.
5. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
6. Deploy. Streamlit will install packages from `requirements.txt`.
7. Open the generated app URL on your computer or phone.

The hosting provider's free-tier limits and availability can change. The app is public by default unless access controls are available on your selected plan. Do not upload private or sensitive data.

## Data format
CSV columns required:
`Date,HomeTeam,AwayTeam,FTHG,FTAG`

Football-Data.co.uk CSV files use compatible column names. The app accepts additional columns and ignores them.

## Important modelling notes
- This is a baseline independent Poisson model with simple shrinkage toward league scoring averages.
- It is not a trained machine-learning model and does not guarantee profitable betting.
- Upload one competition or a reasonably homogeneous group at a time. Do not mix leagues with very different scoring environments in v0.1.
- Backtesting is chronological, but it is a first diagnostic, not a complete betting simulation.
- No live fixture feed, automatic odds feed, injuries, lineups, market movement or persistent cloud database is included yet.
- Local and cloud deployments use the same code, but uploaded files and prediction history are not automatically synchronized between them in this version.
- Predictions are for research and paper tracking. Never stake money you cannot afford to lose.

## Roadmap
1. Competition-aware datasets and season filters.
2. Better team strength ratings and recency weighting.
3. Dixon-Coles low-score adjustment.
4. Calibration metrics and probability reliability plots.
5. Odds ingestion and bookmaker overround removal.
6. Paper-trading ledger with transparent settled outcomes.
7. Fixture and results data ingestion, with clear coverage reporting.
