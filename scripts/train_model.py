"""Train only from the isolated day-one event export."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import main

if __name__ == "__main__":
    sys.argv = ["train_model", "train", "--input", "data/day1/screen_events.csv", "--model", "models/crossover_filter.joblib"]
    main()
