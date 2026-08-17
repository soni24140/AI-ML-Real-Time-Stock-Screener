"""Deterministic NSE stock eligibility checks used before any signal logic."""
from dataclasses import dataclass
from .types import MarketTick


@dataclass(frozen=True)
class Eligibility:
    eligible: bool
    reasons: list[str]


def is_eligible_stock(tick: MarketTick, min_ltp: float = 30, max_ltp: float = 500,
                      min_bid_qty: int = 1_000_000, min_ask_qty: int = 1_000_000) -> Eligibility:
    """Return all rejection reasons; quantities must be strictly above 10 lakh."""
    reasons: list[str] = []
    if not min_ltp <= tick.ltp <= max_ltp:
        reasons.append("PRICE_OUT_OF_RANGE")
    if tick.bid_qty <= min_bid_qty:
        reasons.append("LOW_BID_QUANTITY")
    if tick.ask_qty <= min_ask_qty:
        reasons.append("LOW_ASK_QUANTITY")
    return Eligibility(not reasons, reasons)
