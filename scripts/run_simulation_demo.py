"""End-to-end, deterministic development demo; it never represents broker data."""
from argparse import Namespace
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import train, report
from src.broker import SimulatedFeed
from src.config import Settings
from src.engine import ScreeningEngine
from src.model import CrossoverFilter


def collect(folder: str, model: CrossoverFilter | None, seed: int, phase: str) -> None:
    engine = ScreeningEngine(Settings(run_phase=phase), model)
    feed = SimulatedFeed()
    feed.rng = __import__("numpy").random.default_rng(seed)
    feed.now = datetime(2026, 1, 5 if seed == 42 else 1, 9, 15)
    for _ in range(2_000):
        engine.on_tick(feed.next_tick())
    engine.save_csv(folder)


if __name__ == "__main__":
    Path("data/day1").mkdir(parents=True, exist_ok=True)
    Path("data/day2").mkdir(parents=True, exist_ok=True)
    collect("data/day1", None, 42, "COLLECT")
    train(Namespace(input="data/day1/screen_events.csv", model="models/crossover_filter.joblib",
                    holding_minutes=15, profit_target_pct=.005, stop_loss_pct=.005, allow_synthetic=True))
    trained = CrossoverFilter.load("models/crossover_filter.joblib")
    assert trained.is_trained, "Day-two validation requires the saved day-one model"
    collect("data/day2", trained, 7, "VALIDATE")
    report(Namespace(trades="data/day2/trades.csv", events="data/day2/screen_events.csv",
                     output="reports/performance_report.csv", json="reports/performance_summary.json", allow_synthetic=True))
    print("Simulation completed. Data is synthetic and must not be submitted as live broker evidence.")
