from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Literal

Side = Literal["BUY", "SELL"]

@dataclass
class MarketTick:
    timestamp: datetime
    symbol: str
    ltp: float
    ltq: float
    etq: float
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float
    # Broker-reported traded volume where available. ETQ remains the explicit
    # exchange traded quantity field and is never inferred from another value.
    volume: float = 0.0

    def row(self) -> dict:
        result = asdict(self)
        result["timestamp"] = self.timestamp.isoformat()
        return result

@dataclass
class Signal:
    timestamp: datetime
    symbol: str
    side: Side
    price: float
    features: dict

    @property
    def signal_id(self) -> str:
        """Stable ID used to compare the baseline and filtered trade outcomes."""
        return f"{self.timestamp.isoformat()}|{self.symbol}|{self.side}"

@dataclass
class Decision:
    probability: float
    action: Literal["ACCEPT", "AVOID"]
    reasons: list[str]
