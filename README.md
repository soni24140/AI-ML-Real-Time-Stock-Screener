# AI/ML Real-Time Stock Screener

A Python and Streamlit application for paper-only NSE stock screening. It uses
one-minute SMMA(20/120) crossovers with LTQ, ETQ, bid/ask depth, price movement,
and an ML filter to identify stronger trade candidates.

## Features

- SMMA 20/120 buy and sell crossover detection
- LTQ, ETQ, bid/ask quantity, imbalance, price, and volume analysis
- ML-powered `ACCEPT`, `AVOID`, and `DETERIORATING` decisions with reasons
- Basic SMMA versus ML-filtered paper-trading comparison
- Streamlit dashboard and Angel One market-data adapter
- No real-money order placement

## Run locally (Git Bash)

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Open the local address displayed in Git Bash, normally
`http://localhost:8501`.

The default configuration is simulated mode. To use live Angel One market data,
add your credentials and NSE tokens only to your local `.env` file. Never commit
credentials, API keys, passwords, PINs, TOTP secrets, or access tokens.

## Project structure

- `app.py` - Streamlit dashboard
- `main.py` - model training and performance reporting
- `src/` - screening, ML, indicators, broker feed, and paper-trading code
- `tests/` - automated tests
- `docs/` - screen-recording guide

## Test

```bash
python -m pytest -q
```

## Deployment

Deploy `app.py` from this repository using Streamlit Community Cloud. Use
simulated mode for a public demo and keep all broker credentials in the
deployment platform's secret manager.

## Disclaimer

This application is for educational paper trading only. It does not place real
orders and is not financial advice.
