"""Background market-data collection for the Streamlit dashboard."""
from threading import Event, Thread

from .broker import MarketDataFeed
from .engine import ScreeningEngine


class LiveCollector:
    """Continuously forwards completed one-minute feed snapshots to the screener."""
    def __init__(self, engine: ScreeningEngine, feed: MarketDataFeed):
        self.engine = engine
        self.feed = feed
        self.stop_requested = Event()
        self.thread: Thread | None = None
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def start(self) -> None:
        if self.is_running:
            return
        self.stop_requested.clear()
        self.last_error = None
        self.thread = Thread(target=self._run, name="market-data-collector", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_requested.set()

    def _run(self) -> None:
        while not self.stop_requested.is_set():
            try:
                self.engine.on_tick(self.feed.next_tick())
            except TimeoutError:
                continue
            except Exception as exc:  # Exposed in the dashboard; never hides live-feed failures.
                self.last_error = f"{type(exc).__name__}: {exc}"
                return
