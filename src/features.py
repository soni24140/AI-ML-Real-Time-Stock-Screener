from collections import deque
import numpy as np
from .types import MarketTick

FEATURE_COLUMNS = [
    "ltq_change", "ltq_change_pct", "ltq_acceleration", "ltq_momentum", "ltq_normalized",
    "etq_delta", "price_return_1", "price_return_5", "price_momentum", "volatility",
    "volume_price_flow", "bid_ask_imbalance", "bid_ask_imbalance_change", "depth_total", "spread_bps",
    "bid_support", "ask_pressure", "bid_qty_change", "ask_qty_change", "smma_spread_bps",
    "smma_spread_change_bps", "smma20_slope", "smma120_slope",
    "signal_is_buy"
]

class FeatureEngine:
    def __init__(self, maxlen: int = 180):
        self.rows: deque[MarketTick] = deque(maxlen=maxlen)
        self.smma20: float | None = None
        self.smma120: float | None = None

    def add(self, tick: MarketTick) -> dict | None:
        previous_20, previous_120 = self.smma20, self.smma120
        self.rows.append(tick)
        if len(self.rows) == 20: self.smma20 = sum(x.ltp for x in self.rows) / 20
        elif len(self.rows) > 20: self.smma20 = (self.smma20 * 19 + tick.ltp) / 20
        if len(self.rows) == 120: self.smma120 = sum(x.ltp for x in self.rows) / 120
        elif len(self.rows) > 120: self.smma120 = (self.smma120 * 119 + tick.ltp) / 120
        if len(self.rows) < 121:
            return None
        r, p, pp, p5 = self.rows[-1], self.rows[-2], self.rows[-3], self.rows[-6]
        recent = list(self.rows)[-10:]
        recent_ltq = np.array([x.ltq for x in recent], dtype=float)
        returns = np.diff(np.log(np.maximum([x.ltp for x in recent], .01)))
        imbalance = (r.bid_qty - r.ask_qty) / max(r.bid_qty + r.ask_qty, 1)
        spread_bps = (r.ask_price - r.bid_price) / max(r.ltp, 0.01) * 10000
        smma_spread = (self.smma20 - self.smma120) / max(r.ltp, 0.01) * 10000
        prev_spread = (previous_20 - previous_120) / max(p.ltp, 0.01) * 10000
        ltq_change = r.ltq - p.ltq
        previous_imbalance = (p.bid_qty - p.ask_qty) / max(p.bid_qty + p.ask_qty, 1)
        return {
            "smma20": self.smma20, "smma120": self.smma120,
            "previous_smma20": previous_20, "previous_smma120": previous_120,
            "ltq_change": ltq_change, "ltq_change_pct": ltq_change / max(abs(p.ltq), 1),
            "ltq_acceleration": ltq_change - (p.ltq - pp.ltq),
            "ltq_mean_10": float(recent_ltq.mean()), "ltq_std_10": float(recent_ltq.std()),
            "ltq_momentum": r.ltq - float(recent_ltq.mean()),
            "ltq_normalized": (r.ltq - float(recent_ltq.mean())) / max(float(recent_ltq.std()), 1),
            "etq_delta": r.etq - p.etq,
            "price_return_1": (r.ltp / p.ltp) - 1,
            "price_return_5": (r.ltp / p5.ltp) - 1, "price_change": r.ltp - p.ltp,
            "price_momentum": r.ltp - p5.ltp, "volatility": float(np.std(returns)),
            "volume_price_flow": (r.etq - p.etq) * ((r.ltp / p.ltp) - 1),
            "bid_ask_imbalance": imbalance, "depth_total": r.bid_qty + r.ask_qty,
            "spread_bps": spread_bps, "bid_ask_spread": r.ask_price - r.bid_price,
            "bid_ask_imbalance_change": imbalance - previous_imbalance,
            "bid_support": r.bid_qty / max(r.ask_qty, 1),
            "ask_pressure": r.ask_qty / max(r.bid_qty, 1),
            "bid_qty_change": r.bid_qty - p.bid_qty, "ask_qty_change": r.ask_qty - p.ask_qty,
            "smma_spread_bps": smma_spread,
            "smma_spread_change_bps": smma_spread - prev_spread,
            "smma_spread": self.smma20 - self.smma120,
            "smma_spread_pct": (self.smma20 - self.smma120) / max(r.ltp, .01) * 100,
            "smma20_slope": self.smma20 - previous_20,
            "smma120_slope": self.smma120 - previous_120,
            "spread_direction": int(np.sign(self.smma20 - self.smma120)),
        }
