from argparse import Namespace
import json

import pandas as pd

from main import report


def test_report_keeps_ml_strategy_when_no_signal_is_accepted(tmp_path):
    trades = pd.DataFrame([
        {
            "signal_id": "s1", "strategy": "BASIC_SMMA", "status": "CLOSED_TIME_EXIT",
            "pnl": 25.0, "exit_price": 105.0,
        }
    ])
    events = pd.DataFrame([
        {
            "timestamp": "2026-01-01T10:00:00", "symbol": "NSE:TEST-EQ",
            "signal": "BUY", "ltp": 100.0, "probability": 0.4, "decision": "AVOID",
            "reasons": "low confidence",
        }
    ])
    trade_path, event_path = tmp_path / "trades.csv", tmp_path / "events.csv"
    output, json_output = tmp_path / "summary.csv", tmp_path / "summary.json"
    trades["signal_id"] = "2026-01-01T10:00:00|NSE:TEST-EQ|BUY"
    trades.to_csv(trade_path, index=False); events.to_csv(event_path, index=False)

    report(Namespace(trades=trade_path, events=event_path, output=output, json=json_output))

    summary = pd.read_csv(output, index_col=0)
    assert list(summary.index) == ["BASIC_SMMA", "ML_FILTERED"]
    assert summary.loc["ML_FILTERED", "total_trades"] == 0
    assert json.loads(json_output.read_text())["comparison"]["signals_avoided"] == 1
