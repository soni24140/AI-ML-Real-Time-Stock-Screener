from dataclasses import dataclass, asdict
from datetime import datetime
from .types import MarketTick, Signal, Decision

@dataclass
class PaperTrade:
    signal_id: str
    strategy: str
    symbol: str
    side: str
    entry_time: datetime
    entry_price: float
    quantity: int
    status: str = "OPEN"
    exit_time: datetime | None = None
    exit_price: float | None = None
    pnl: float = 0.0
    deterioration_reason: str = ""
    exit_reason: str = ""
    max_favorable_excursion: float = 0.0
    max_adverse_excursion: float = 0.0

    @property
    def trade_id(self) -> str:
        return f"{self.signal_id}|{self.strategy}"

    @property
    def realized_pnl(self) -> float:
        return self.pnl if self.status != "OPEN" else 0.0

    def mark(self, price: float) -> float:
        direction = 1 if self.side == "BUY" else -1
        self.pnl = (price - self.entry_price) * self.quantity * direction
        self.max_favorable_excursion = max(self.max_favorable_excursion, self.pnl)
        self.max_adverse_excursion = min(self.max_adverse_excursion, self.pnl)
        return self.pnl

class PaperBroker:
    """A paper-only position book; intentionally has no order-routing capability."""
    def __init__(self, capital: float, risk_per_trade: float, holding_minutes: int,
                 stop_loss_pct: float = .005, take_profit_pct: float = .005):
        self.capital, self.risk_per_trade, self.holding_minutes = capital, risk_per_trade, holding_minutes
        self.stop_loss_pct, self.take_profit_pct = stop_loss_pct, take_profit_pct
        self.trades: list[PaperTrade] = []

    def open_from_signal(self, strategy: str, signal: Signal) -> PaperTrade:
        """Record every eligible crossover; this is a paper-only book."""
        qty = max(1, int((self.capital * self.risk_per_trade) / signal.price))
        trade = PaperTrade(signal.signal_id, strategy, signal.symbol, signal.side, signal.timestamp, signal.price, qty)
        self.trades.append(trade)
        return trade

    def monitor(self, tick: MarketTick, features: dict) -> list[PaperTrade]:
        """Mark positions and close a trade when its original premise deteriorates."""
        changed: list[PaperTrade] = []
        for trade in self.trades:
            if trade.symbol != tick.symbol or trade.status != "OPEN": continue
            trade.mark(tick.ltp)
            adverse_imbalance = features["bid_ask_imbalance"] < -.15 if trade.side == "BUY" else features["bid_ask_imbalance"] > .15
            adverse_ltq = features["ltq_change"] < 0 if trade.side == "BUY" else features["ltq_change"] > 0
            expired = (tick.timestamp - trade.entry_time).total_seconds() >= self.holding_minutes * 60
            move = (tick.ltp / trade.entry_price - 1) * (1 if trade.side == "BUY" else -1)
            if adverse_imbalance and adverse_ltq:
                trade.status, trade.deterioration_reason = "CLOSED_DETERIORATING", "LTQ and bid/ask imbalance deteriorated"
                trade.exit_reason = trade.deterioration_reason
            elif move <= -self.stop_loss_pct:
                trade.status, trade.exit_reason = "CLOSED_STOP_LOSS", "configured stop loss reached"
            elif move >= self.take_profit_pct:
                trade.status, trade.exit_reason = "CLOSED_TAKE_PROFIT", "configured take profit reached"
            elif expired:
                trade.status, trade.exit_reason = "CLOSED_TIME_EXIT", "maximum holding period reached"
            if trade.status != "OPEN":
                trade.exit_time, trade.exit_price = tick.timestamp, tick.ltp
                changed.append(trade)
        return changed

    def frame(self):
        import pandas as pd
        rows = []
        for t in self.trades:
            r = asdict(t); r["entry_time"] = t.entry_time.isoformat(); r["exit_time"] = t.exit_time.isoformat() if t.exit_time else None; rows.append(r)
        return pd.DataFrame(rows)
