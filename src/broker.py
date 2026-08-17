from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from queue import Empty, Queue
from typing import Any
import numpy as np
from .types import MarketTick

class MarketDataFeed(ABC):
    """Broker-neutral, market-data-only contract. It has no order methods."""
    def connect(self) -> None: pass
    def disconnect(self) -> None: pass
    def subscribe(self, symbols: list[str]) -> None: pass
    def health_check(self) -> dict[str, str]: return {"status": "unknown"}

    @abstractmethod
    def next_tick(self) -> MarketTick: ...

class SimulatedFeed(MarketDataFeed):
    """Demo feed with realistic depth/quantity fields, useful for recording the screen video."""
    def __init__(self, symbol="NSE:DEMO-EQ", starting_price=145.0):
        self.symbol, self.price, self.etq = symbol, starting_price, 0
        self.starting_price, self.step = starting_price, 0
        self.now = datetime.now().replace(second=0, microsecond=0)
        self.rng = np.random.default_rng(42)
    def next_tick(self):
        self.now += timedelta(minutes=1)
        self.step += 1
        # A repeatable intraday-like cycle guarantees post-warm-up crossovers for the demo.
        base = self.starting_price + 18 * np.sin(self.step * (2 * np.pi / 90))
        self.price = float(np.clip(base + self.rng.normal(0, .35), 30, 500))
        ltq = int(self.rng.integers(15_000, 200_000)); self.etq += ltq
        bidq, askq = int(self.rng.integers(700_000, 2_500_000)), int(self.rng.integers(700_000, 2_500_000))
        return MarketTick(self.now, self.symbol, round(self.price,2), ltq, self.etq,
                          round(self.price-.05,2), bidq, round(self.price+.05,2), askq,
                          volume=ltq)

    def health_check(self) -> dict[str, str]:
        return {"status": "healthy", "source": "synthetic"}

class FyersFeed(MarketDataFeed):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("Map your authenticated Fyers v3 websocket callbacks to MarketTick. See README.")
    def next_tick(self): raise RuntimeError("Fyers websocket feed has not been configured")

class AngelOneFeed(FyersFeed):
    """Angel One SmartAPI market-data adapter; it only subscribes to market data.

    The feed normalises live WebSocket updates into a single snapshot per symbol per
    completed minute. Its public API deliberately has no order-placement methods.
    """
    def __init__(self, api_key: str, client_code: str, pin: str, totp: str, nse_tokens: str):
        if not all((api_key, client_code, pin, totp, nse_tokens)):
            raise ValueError("ANGELONE_API_KEY, CLIENT_CODE, PIN, TOTP and NSE_TOKENS are required for ANGELONE mode")
        try:
            import pyotp
            from SmartApi import SmartConnect
            from SmartApi.smartWebSocketV2 import SmartWebSocketV2
        except ImportError as exc:
            raise RuntimeError("Install smartapi-python and pyotp to use ANGELONE mode") from exc

        session = SmartConnect(api_key=api_key).generateSession(client_code, pin, pyotp.TOTP(totp).now())
        if not session.get("status"):
            raise RuntimeError(f"Angel One login failed: {session.get('message', 'unknown error')}")
        data = session["data"]
        self._out: Queue[MarketTick] = Queue()
        self._minute_rows: dict[str, MarketTick] = {}
        self._stream = SmartWebSocketV2(data["jwtToken"], api_key, client_code, data["feedToken"])
        self._tokens = [token.strip() for token in nse_tokens.split(",") if token.strip()]
        self._stream.on_data = self._on_data
        self._stream.on_open = self._on_open
        self._stream.on_error = self._on_error
        self._stream.connect()

    def disconnect(self) -> None:
        close = getattr(self._stream, "close_connection", None)
        if close:
            close()

    def subscribe(self, symbols: list[str]) -> None:
        # Tokens are established from the authenticated NSE instrument map;
        # callers must not pass broker-specific payloads to the engine.
        self._tokens = list(symbols)

    def health_check(self) -> dict[str, str]:
        return {"status": "healthy" if self._stream else "disconnected", "source": "Angel One"}

    def _on_open(self, _ws: Any) -> None:
        # SNAP_QUOTE (3) includes exchange volume and best-five bid/ask depth.
        self._stream.subscribe("ml-screener", 3, [{"exchangeType": 1, "tokens": self._tokens}])

    def _on_error(self, _ws: Any, error: Any) -> None:
        raise RuntimeError(f"Angel One WebSocket error: {error}")

    @staticmethod
    def _first_depth(message: dict, side: str) -> dict:
        candidates = (
            message.get(f"best_5_{side}_data"),
            message.get("depth", {}).get("buy" if side == "buy" else "sell"),
        )
        rows = next((value for value in candidates if value), [])
        if not rows:
            return {"price": 0, "quantity": 0}
        return rows[0]

    def _on_data(self, _ws: Any, message: dict) -> None:
        if not isinstance(message, dict) or "last_traded_price" not in message:
            return
        buy, sell = self._first_depth(message, "buy"), self._first_depth(message, "sell")
        price = float(message["last_traded_price"]) / 100
        now = datetime.now().replace(second=0, microsecond=0)
        symbol = f"NSE:{message.get('token', 'UNKNOWN')}-EQ"
        ltq = float(message.get("last_traded_quantity", 0))
        etq = float(message.get("volume_trade_for_the_day", 0))
        tick = MarketTick(now, symbol, price, ltq, etq,
                          float(buy.get("price", 0)) / 100, float(buy.get("quantity", 0)),
                          float(sell.get("price", 0)) / 100, float(sell.get("quantity", 0)))
        previous = self._minute_rows.get(symbol)
        if previous and previous.timestamp != now:
            self._out.put(previous)
            self._minute_rows[symbol] = tick
        elif previous:
            tick.ltq += previous.ltq
            self._minute_rows[symbol] = tick
        else:
            self._minute_rows[symbol] = tick

    def next_tick(self) -> MarketTick:
        try:
            return self._out.get(timeout=70)
        except Empty as exc:
            raise TimeoutError("No completed one-minute Angel One snapshot received") from exc
