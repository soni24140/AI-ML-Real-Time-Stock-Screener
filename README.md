# AI/ML Stock Screening and Paper Trading

This project was built for the AI/ML stock-screening assignment. It watches one-minute NSE market data, finds SMMA 20 and SMMA 120 crossovers, and then checks whether the order flow supports the signal before taking a paper trade.

The important part is the filter. A normal SMMA strategy will trade every crossover. This project records those trades as the baseline, but the ML-filtered strategy only takes a trade when the model and market-depth conditions support it. No real order is sent from this application.

## What the dashboard shows

For every stock update, the dashboard shows the latest price, SMMA 20 and 120, LTQ, ETQ, bid and ask price, bid and ask quantity, bid/ask imbalance, ML probability, decision, and reason.

When a crossover happens, the system checks more than the moving averages. It also looks at LTQ change and acceleration, volume change, price movement, visible market depth, bid support, ask pressure, spread, and the distance between the two SMMAs. The decision shown is either `ACCEPT`, `AVOID`, or `DETERIORATING` for an open paper trade whose conditions have weakened.

## Project files

- `app.py` starts the Streamlit dashboard.
- `main.py` trains the model and creates performance reports.
- `src/` contains the indicator, feature engineering, broker feed, model, engine, and paper-trading code.
- `docs/SCREEN_RECORDING_SCRIPT.md` contains the screen-recording narration.
- `.env.example` shows the environment variables needed for demo and live modes. It does not contain secrets.

## Running the project

Open **Git Bash** in the project folder and run:

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.

If Git Bash says `python: command not found`, install Python for Windows from
[python.org](https://www.python.org/downloads/) and select **Add Python to PATH**
during installation. Restart Git Bash afterwards.

The default mode is `SIMULATED`. It is useful for checking the dashboard and recording a safe demonstration without a broker account. Click **Warm up / run 150 demo minutes** first, then use **Advance one 1-minute tick** to continue the feed. The generated simulation files are only for testing the application; they are not a replacement for the assignment's live market-data evidence.

## Using Angel One market data

The application includes an Angel One market-data adapter. To use it, update your local `.env` file:

```env
MODE=ANGELONE
ANGELONE_API_KEY=your_api_key
ANGELONE_CLIENT_CODE=your_client_code
ANGELONE_PIN=your_pin
ANGELONE_TOTP=your_totp_secret
ANGELONE_NSE_TOKENS=token1,token2,token3
```

Use NSE cash-equity tokens from the current Angel One instrument master. Restart the dashboard and click **Start live collection**. The collector receives market updates, turns them into completed one-minute snapshots, and refreshes the dashboard while it runs.

Keep `.env` private. Do not commit it, attach it to the submission, or open it in the screen recording.

## Day-one training and day-two validation

On the first trading day, collect data for the complete market session. At the end of the day, click **Save collected data**. In `COLLECT` mode this writes to `data/day1/` and includes a `session_manifest.json` proving the broker mode and collection phase. This creates:

- `data/raw_ticks.csv`
- `data/screen_events.csv`
- `data/trades.csv`
- `data/crossover_audit.csv`

Once the holding window has passed for the recorded signals, train the model:

```bash
python main.py train --input data/day1/screen_events.csv --model models/crossover_filter.joblib --holding-minutes 15
```

The training command uses only features that were available when the crossover happened. The label is based on the price after the fixed holding period, which prevents future price information from leaking into the model input.

On the following trading day, keep `models/crossover_filter.joblib` in place, change `RUN_PHASE=VALIDATE` in `.env`, and start the dashboard again. Collection mode deliberately ignores any saved model; validation mode will refuse to start without the saved day-one model. Do not train the model again during this session. The application will use the saved model only to predict probability for new market data.

After the validation session, create the final report:

```bash
python main.py report --trades data/day2/trades.csv --events data/day2/screen_events.csv
```

The report files are written to `reports/`. They include the baseline and filtered P/L, trade counts, win/loss percentages, losing trades avoided, deterioration exits, a separate CSV showing the reason and baseline outcome for every avoided signal, and collection provenance. Synthetic exports are rejected by the training/report commands unless an explicit development-only override is used.

Before packaging the submission, run this final evidence check:

```bash
python main.py verify-submission --day1 data/day1 --day2 data/day2 --model models/crossover_filter.joblib --report reports/performance_summary.json
```

It verifies that both exported sessions have manifests, that they were collected in live Angel One mode, that the phases are `COLLECT` then `VALIDATE` on different dates, and that the model was trained from the supplied day-one export. It intentionally fails for the bundled synthetic demo files.

## Building the executable

After testing the dashboard on the target machine, build the Windows package with
this Git Bash command:

```bash
pyinstaller --noconfirm --onedir --name StockScreen --collect-all streamlit --add-data "app.py;." launcher.py
```

The package is created in `dist/StockScreen`. Before submitting it, launch `StockScreen.exe` once on a clean machine and confirm the dashboard opens correctly.

## Push source code to GitHub (Git Bash)

Create a new **empty** repository on GitHub first. Do not add a README or
`.gitignore` on GitHub, because this project already has them. Then run:

```bash
git init
git config user.name "Your Name"
git config user.email "your-email@example.com"

git add app.py main.py launcher.py build_exe.bat requirements.txt README.md .gitignore StockScreen.spec .env.example src tests scripts docs
git commit -m "Initial AI/ML stock screener submission"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Do not use `git add .` for the first push. The explicit command above prevents
local logs and assignment files from being added accidentally. `.env` and
`.streamlit/secrets.toml` must never be committed.

## Deploy the demo

Deploy the dashboard to [Streamlit Community Cloud](https://share.streamlit.io/)
from the GitHub repository. Select branch `main` and entry point `app.py`.

For a public demo, add these values in **Advanced settings > Secrets**:

```toml
BROKER_MODE = "SIMULATION"
RUN_PHASE = "COLLECT"
```

Use the local dashboard or the Windows executable for authenticated Angel One
collection. Do not put broker credentials in GitHub or in a public deployment.

## Submission checklist

- Complete source code
- `dist/StockScreen` executable folder
- Day-one and day-two collected CSV files
- Trained model file from day one
- Final report files from day-two validation
- Screen recording using `docs/SCREEN_RECORDING_SCRIPT.md`
- No API keys, passwords, PINs, TOTP secrets, access tokens, or account details

## Automated simulation acceptance demo

The following command creates **synthetic development data only**. It never claims
to be broker data and must not replace the required live evidence. It generates
separate day-one and day-two folders, trains a saved model from day one, validates
day two without retraining, and writes the required performance artifacts.

```bash
python scripts/run_simulation_demo.py
```

It produces `models/crossover_filter.joblib`, `models/model_metadata.json`,
`reports/model_metrics.json`, `reports/performance_report.csv`,
`reports/performance_summary.json`, `reports/day2_events.csv`, and
`reports/final_report.md`. Run the complete test suite with `python -m pytest -q`.

## Assignment Requirement Mapping

| Requirement | Implementation |
| --- | --- |
| Broker-normalized 1-minute data | `src/broker.py`, `src/types.py` |
| Eligibility and rejection reasons | `src/eligibility.py`, `src/engine.py` |
| SMMA/crossovers | `src/indicators.py`, `src/features.py` |
| LTQ, ETQ, depth, price and volume features | `src/features.py` |
| No-leakage day-one labels and chronological evaluation | `main.py` |
| Saved ML prediction and explainable decisions | `src/model.py`, `src/engine.py` |
| Basic vs ML paper trading and deterioration exits | `src/paper.py`, `src/engine.py` |
| Day-two model-only validation | `app.py`, `scripts/validate_day2.py` |
| Performance files | `main.py`, `scripts/generate_report.py` |
