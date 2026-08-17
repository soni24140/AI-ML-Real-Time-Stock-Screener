"""Generate the required day-two performance artifacts."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from main import main

if __name__ == "__main__":
    sys.argv = ["generate_report", "report", "--trades", "data/day2/trades.csv", "--events", "data/day2/screen_events.csv", "--output", "reports/performance_report.csv", "--json", "reports/performance_summary.json"]
    main()
