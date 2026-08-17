# Screen Recording Script

Use this as a speaking guide. Do not read API keys, passwords, PINs, TOTP values, access tokens, account IDs, or the contents of `.env` on screen.

## Opening

"This is my AI and machine-learning based real-time stock screening and paper-trading system. It works only with paper trades. There is no live order placement in the application. The goal is not to take every SMMA crossover. The goal is to use LTQ, exchange traded quantity, bid/ask depth, price movement, and the SMMA relationship to avoid weak trades before entry."

Show the dashboard and the mode selector. For a live demonstration, show `MODE=ANGELONE` only after masking all credential values. For a safe rehearsal, show `SIMULATED` mode and clearly say that the final submission evidence will be from the authenticated live session.

## Data Collection and Screening

"The collector receives market-data updates and converts them into completed one-minute snapshots. I am screening NSE equity instruments in the configured universe. Before a stock can be considered, its last traded price must be between 30 and 500 rupees, and both bid quantity and ask quantity must be greater than 10 lakh."

Start the live collector. Show that the dashboard refreshes while collection is running. Point to the live row and say:

"For each one-minute snapshot, I store the stock, LTP, LTQ, ETQ, best bid and ask price, best bid and ask quantity, and the calculated order-book imbalance. The raw ticks and screening-event records can be exported at the end of the session."

## SMMA and Feature Analysis

"The strategy uses SMMA 20 and SMMA 120 on the one-minute price stream. A cross above is a buy candidate and a cross below is a sell candidate. A crossover is only a candidate. It is not automatically accepted by the ML-filtered strategy."

Show a crossover row. Point to the numbers and say:

"At this point the system calculates LTQ change and acceleration, ETQ change, one- and five-minute price return, volume-price flow, bid/ask imbalance, total visible depth, bid/ask spread, bid support, ask pressure, and SMMA spread and direction. These are the inputs used by the model in addition to the crossover direction."

## ML Decision

"The model returns a probability that the fixed holding-window crossover will be profitable. The application then shows ACCEPT or AVOID, together with the reasons. For example, a buy is stronger when LTQ is increasing, bid support is strong, and bid/ask imbalance supports buyers. A weak buy is avoided when the model confidence is below the threshold, the order book is unfavourable, or the required depth is missing."

Show one accepted and one avoided event, if available. If the live session has not produced both yet, use the saved dashboard history from the completed session rather than inventing outcomes. Point out the `reasons` column for each decision.

## Paper Trading and Deterioration Monitoring

"The baseline paper strategy opens a simulated position on every crossover. The ML-filtered strategy opens a simulated position only when the decision is ACCEPT. This lets me compare the unfiltered SMMA method against the filtered method on the same signals."

Show the paper-trade table. Then say:

"Every accepted paper trade remains under observation. If LTQ and bid/ask imbalance deteriorate against the trade, the trade is marked as CLOSED_DETERIORATING with the reason. Otherwise it is closed at the configured time exit. The table shows entry, exit, trade status, and paper P/L."

Show at least one open trade and one closed or deteriorating trade from the real collection, if available.

## Day-One Training and Day-Two Validation

"On the first complete trading day, I collect the data without training during the session. After the fixed holding periods mature, I train the model using only the outcome after each signal. This prevents future information from leaking into the features at the time of the decision."

Show the command, with no credentials visible:

```powershell
python main.py train --input data/screen_events.csv --model models/crossover_filter.joblib --holding-minutes 15
```

Then say:

"On the following trading day, I keep the saved model unchanged. The dashboard only predicts probabilities using new data; it does not fit or update the model. This is the next-day validation run."

## Final Results

"After the validation session, I generate the performance report. It contains total crossovers, signals accepted, signals avoided, profitable and losing trades, win and loss percentages, simulated P/L, deterioration exits, and the number and percentage of losing baseline trades that were avoided. It also exports every avoided signal with the ML probability, reason, baseline outcome, and P/L."

Show the command and resulting files:

```powershell
python main.py report --trades data/trades.csv --events data/screen_events.csv
```

End with:

"These final numbers come from the next-day live validation data. The source code, trained model, collected data, report files, and the paper-trading results are included in the submission."
