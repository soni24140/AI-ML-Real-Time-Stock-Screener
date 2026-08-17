from datetime import datetime, timedelta

import pandas as pd

from src.eligibility import is_eligible_stock
from src.features import FEATURE_COLUMNS, FeatureEngine
from src.model import CrossoverFilter
from src.paper import PaperBroker
from src.types import MarketTick, Signal


def tick(price=100, bid=1_100_000, ask=1_200_000, at=None):
    return MarketTick(at or datetime(2026, 1, 1, 9, 15), "NSE:TEST-EQ", price, 100, 1_000,
                      price - .05, bid, price + .05, ask, volume=1_000)


def test_eligible_stock_passes_all_rules():
    assert is_eligible_stock(tick()).eligible


def test_eligibility_rejects_low_price():
    assert "PRICE_OUT_OF_RANGE" in is_eligible_stock(tick(price=29)).reasons


def test_eligibility_rejects_bid_at_exact_threshold():
    assert "LOW_BID_QUANTITY" in is_eligible_stock(tick(bid=1_000_000)).reasons


def test_eligibility_rejects_ask_at_exact_threshold():
    assert "LOW_ASK_QUANTITY" in is_eligible_stock(tick(ask=1_000_000)).reasons


def test_market_tick_row_preserves_explicit_volume():
    assert tick().row()["volume"] == 1_000


def test_features_wait_for_smma120_warmup():
    engine = FeatureEngine()
    assert engine.add(tick()) is None


def test_features_include_no_leakage_decision_fields():
    engine = FeatureEngine()
    for index in range(121):
        result = engine.add(tick(100 + index * .01, at=datetime(2026, 1, 1) + timedelta(minutes=index)))
    assert result is not None
    assert set(FEATURE_COLUMNS).difference({"signal_is_buy"}).issubset(result)
    assert "smma20_slope" in result and "ltq_acceleration" in result


def test_feature_imbalance_is_zero_safe():
    engine = FeatureEngine()
    for index in range(121):
        result = engine.add(tick(bid=0, ask=0, at=datetime(2026, 1, 1) + timedelta(minutes=index)))
    assert result["bid_ask_imbalance"] == 0


def test_untrained_model_marks_probability_as_neutral_and_avoids():
    decision = CrossoverFilter().decide({name: 0.0 for name in FEATURE_COLUMNS}, .60)
    assert decision.action == "AVOID" and decision.probability == .5


def test_model_training_predicts_probability():
    rows = []
    for index in range(8):
        row = {name: float(index) for name in FEATURE_COLUMNS}
        row["profitable"] = index % 2
        rows.append(row)
    model = CrossoverFilter().train(pd.DataFrame(rows))
    assert 0 <= model.decide(rows[0], .5).probability <= 1


def test_paper_long_trade_marks_profit():
    broker = PaperBroker(100_000, .02, 15)
    signal = Signal(datetime(2026, 1, 1), "NSE:TEST-EQ", "BUY", 100, {})
    trade = broker.open_from_signal("BASIC_SMMA", signal)
    trade.mark(105)
    assert trade.pnl > 0


def test_paper_trade_closes_on_deterioration():
    broker = PaperBroker(100_000, .02, 15)
    signal = Signal(datetime(2026, 1, 1), "NSE:TEST-EQ", "BUY", 100, {})
    broker.open_from_signal("ML_FILTERED", signal)
    changed = broker.monitor(tick(99, at=datetime(2026, 1, 1, 0, 1)), {"bid_ask_imbalance": -.2, "ltq_change": -1})
    assert changed[0].status == "CLOSED_DETERIORATING"
