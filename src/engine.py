from dataclasses import asdict
from pathlib import Path
from datetime import datetime
import json
import pandas as pd
from .config import Settings
from .features import FeatureEngine
from .indicators import crossover
from .eligibility import is_eligible_stock
from .model import CrossoverFilter
from .paper import PaperBroker
from .types import MarketTick, Signal

class ScreeningEngine:
    def __init__(self, settings: Settings, model: CrossoverFilter | None = None):
        self.settings, self.model = settings, model or CrossoverFilter()
        self.features: dict[str, FeatureEngine] = {}
        self.paper = PaperBroker(settings.paper_capital, settings.risk_per_trade, settings.holding_minutes,
                                 settings.stop_loss_pct, settings.take_profit_pct)
        self.events: list[dict] = []
        self.raw_ticks: list[dict] = []
        self._last_tick_at: dict[str, object] = {}

    def on_tick(self, tick: MarketTick) -> dict | None:
        if self._last_tick_at.get(tick.symbol) == tick.timestamp:
            return None  # completed one-minute snapshot already processed
        self._last_tick_at[tick.symbol] = tick.timestamp
        self.raw_ticks.append(tick.row())
        eligibility = is_eligible_stock(tick, self.settings.min_ltp, self.settings.max_ltp,
                                        self.settings.min_bid_qty, self.settings.min_ask_qty)
        if not eligibility.eligible:
            self.events.append({"timestamp": tick.timestamp, "symbol": tick.symbol, "ltp": tick.ltp,
                                "eligible": False, "rejection_reasons": "; ".join(eligibility.reasons),
                                "signal": "", "decision": "REJECTED"})
            return None
        engine = self.features.setdefault(tick.symbol, FeatureEngine())
        f = engine.add(tick)
        if f is None: return None
        side = crossover(f["previous_smma20"], f["previous_smma120"], f["smma20"], f["smma120"])
        result = {"timestamp": tick.timestamp, "symbol": tick.symbol, "ltp": tick.ltp, "eligible": True,
                  "ltq": tick.ltq, "etq": tick.etq, "bid_price": tick.bid_price,
                  "bid_qty": tick.bid_qty, "ask_price": tick.ask_price, "ask_qty": tick.ask_qty, **f,
                  "signal_id": "", "signal_is_buy": 0, "signal": side or "", "decision": "", "probability": None, "reasons": ""}
        if side:
            f["signal_is_buy"] = int(side == "BUY")
            signal = Signal(tick.timestamp, tick.symbol, side, tick.ltp, dict(f))
            decision = self.model.decide(f, self.settings.accept_threshold)
            depth_ok = tick.bid_qty > self.settings.min_bid_qty and tick.ask_qty > self.settings.min_ask_qty
            if not depth_ok:
                decision.action = "AVOID"
                decision.reasons.insert(0, "bid and ask quantity must each exceed 10 lakh")
            result.update(signal_id=signal.signal_id, signal=side, signal_is_buy=f["signal_is_buy"], decision=decision.action, probability=decision.probability, reasons="; ".join(decision.reasons))
            # Baseline always enters; filtered book enters only accepted signals.
            self.paper.open_from_signal("BASIC_SMMA", signal)
            if decision.action == "ACCEPT": self.paper.open_from_signal("ML_FILTERED", signal)
        changed = self.paper.monitor(tick, f)
        deteriorating = [t for t in changed if t.status == "CLOSED_DETERIORATING"]
        if deteriorating and not side:
            result["decision"] = "DETERIORATING"
            result["reasons"] = "; ".join(f"{t.strategy}: {t.deterioration_reason}" for t in deteriorating)
        self.events.append(result)
        return result

    def save_csv(self, folder="data"):
        Path(folder).mkdir(exist_ok=True)
        pd.DataFrame(self.raw_ticks).to_csv(Path(folder) / "raw_ticks.csv", index=False)
        events = pd.DataFrame(self.events)
        trades = self.paper.frame()
        events.to_csv(Path(folder) / "screen_events.csv", index=False)
        trades.to_csv(Path(folder) / "trades.csv", index=False)

        # One auditable record per crossover: decision plus each strategy's final outcome.
        signals = events[events["signal"].isin(["BUY", "SELL"])].copy()
        if not signals.empty and not trades.empty:
            outcome_columns = ["signal_id", "strategy", "status", "exit_time", "exit_price", "pnl"]
            outcomes = trades[outcome_columns].pivot(index="signal_id", columns="strategy", values=["status", "exit_time", "exit_price", "pnl"])
            outcomes.columns = [f"{metric.lower()}_{strategy.lower()}" for metric, strategy in outcomes.columns]
            signals = signals.merge(outcomes.reset_index(), on="signal_id", how="left")
        signals.to_csv(Path(folder) / "crossover_audit.csv", index=False)
        timestamps = pd.to_datetime(pd.Series([row["timestamp"] for row in self.raw_ticks]), errors="coerce")
        manifest = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "run_phase": self.settings.run_phase,
            "data_source": "synthetic" if self.settings.mode == "SIMULATED" else "Angel One live market-data WebSocket",
            "broker_mode": self.settings.mode,
            "raw_tick_count": len(self.raw_ticks),
            "screen_event_count": len(self.events),
            "start_timestamp": None if timestamps.empty else str(timestamps.min()),
            "end_timestamp": None if timestamps.empty else str(timestamps.max()),
            "paper_trading_only": True,
        }
        (Path(folder) / "session_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
