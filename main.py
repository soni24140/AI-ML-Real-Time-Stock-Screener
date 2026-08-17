import argparse
from datetime import datetime
from pathlib import Path
import json
import pandas as pd
from src.features import FEATURE_COLUMNS
from src.model import CrossoverFilter
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix


def session_manifest(input_path: str | Path) -> dict:
    """Read collection provenance stored alongside an exported event file."""
    path = Path(input_path).parent / "session_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def require_live_collection(input_path: str | Path, allow_synthetic: bool) -> dict:
    manifest = session_manifest(input_path)
    if manifest.get("data_source") == "synthetic" and not allow_synthetic:
        raise ValueError("Synthetic demo data cannot train a submission model. Collect day-one live broker data first.")
    # Older exports did not have a manifest.  The bundled demonstration feed
    # is still identifiable and must never silently become assignment evidence.
    if not manifest and not allow_synthetic:
        symbols = pd.read_csv(input_path, usecols=["symbol"])["symbol"].dropna().astype(str)
        if symbols.str.contains("DEMO", case=False, regex=False).any():
            raise ValueError("Demo-symbol data cannot train a submission model. Collect live broker data first.")
    return manifest

def label_signals(ticks: pd.DataFrame, holding_minutes: int = 15,
                  profit_target_pct: float = .005, stop_loss_pct: float = .005) -> pd.DataFrame:
    """Create labels from only the price available after each signal's timestamp."""
    ticks = ticks.sort_values("timestamp").copy()
    if "signal" not in ticks: raise ValueError("Input must contain captured screen_events.csv with signal rows")
    events = ticks[ticks.signal.isin(["BUY", "SELL"])].copy()
    labels=[]
    for _, e in events.iterrows():
        future = ticks[(ticks.symbol == e.symbol) & (ticks.timestamp > e.timestamp)].head(holding_minutes)
        if len(future) < holding_minutes: labels.append(None); continue
        direction = 1 if e.signal == "BUY" else -1
        returns = (future.ltp / e.ltp - 1) * direction
        target_hits = returns >= profit_target_pct
        stop_hits = returns <= -stop_loss_pct
        # A one-minute snapshot cannot order simultaneous target/stop touches;
        # the conservative assignment treats that ambiguous bar as a loss.
        first_target = target_hits.idxmax() if target_hits.any() else None
        first_stop = stop_hits.idxmax() if stop_hits.any() else None
        labels.append(int(first_target is not None and (first_stop is None or first_target < first_stop)))
    events["profitable"] = labels
    return events.dropna(subset=["profitable"])

def train(args):
    manifest = require_live_collection(args.input, getattr(args, "allow_synthetic", False))
    if manifest and manifest.get("run_phase") != "COLLECT":
        raise ValueError("Training input must be exported from a day-one COLLECT session.")
    raw=pd.read_csv(args.input); labelled=label_signals(raw, args.holding_minutes, args.profit_target_pct, args.stop_loss_pct)
    if len(labelled) < 20: raise ValueError("Need at least 20 fully matured crossover signals; collect more data.")
    labelled = labelled.sort_values("timestamp")
    split = max(1, int(len(labelled) * .8))
    train_rows, validation_rows = labelled.iloc[:split], labelled.iloc[split:]
    model = CrossoverFilter().train(train_rows)
    metrics: dict = {"validation_rows": int(len(validation_rows))}
    if len(validation_rows) and validation_rows.profitable.nunique() > 1:
        probabilities = model.pipeline.predict_proba(validation_rows[FEATURE_COLUMNS])[:, 1]
        predictions = (probabilities >= .5).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(validation_rows.profitable, predictions, average="binary", zero_division=0)
        metrics.update({"accuracy": float(accuracy_score(validation_rows.profitable, predictions)),
                        "precision": float(precision), "recall": float(recall), "f1": float(f1),
                        "roc_auc": float(roc_auc_score(validation_rows.profitable, probabilities)),
                        "confusion_matrix": confusion_matrix(validation_rows.profitable, predictions).tolist()})
    # Refit only on day-one rows after the chronological evaluation is complete.
    model.train(labelled)
    model.training_metadata.update({
        "source_file": str(Path(args.input).resolve()),
        "collection_provenance": manifest,
        "holding_minutes": args.holding_minutes,
        "source_start": str(raw["timestamp"].min()),
        "source_end": str(raw["timestamp"].max()), "metrics": metrics,
        "class_distribution": labelled.profitable.value_counts().to_dict(),
        "threshold": 0.60, "profit_target_pct": args.profit_target_pct, "stop_loss_pct": args.stop_loss_pct, "version": 1,
    })
    model.save(args.model)
    metadata_path = Path(args.model).with_name("model_metadata.json")
    metadata_path.write_text(json.dumps({**model.training_metadata, "feature_importance": model.feature_importance()}, indent=2), encoding="utf-8")
    Path("reports").mkdir(exist_ok=True)
    Path("reports/model_metrics.json").write_text(json.dumps(model.training_metadata["metrics"], indent=2), encoding="utf-8")
    print(f"Saved model to {args.model}; trained on {len(labelled)} non-leaking, matured signals.")

def report(args):
    manifest = require_live_collection(args.events, getattr(args, "allow_synthetic", False)) if args.events else {}
    if manifest and manifest.get("run_phase") != "VALIDATE":
        raise ValueError("Final report events must be exported from a day-two VALIDATE session.")
    d=pd.read_csv(args.trades)
    closed=d[d.status != "OPEN"].copy()
    if closed.empty:
        raise ValueError("No closed paper trades found. Allow trades to reach a time or deterioration exit first.")
    summary = closed.groupby("strategy").agg(
        total_trades=("pnl", "size"),
        profitable_trades=("pnl", lambda x: int((x > 0).sum())),
        losing_trades=("pnl", lambda x: int((x <= 0).sum())),
        total_simulated_pnl=("pnl", "sum"),
    )
    summary["win_percentage"] = (summary["profitable_trades"] / summary["total_trades"] * 100).round(2)
    summary["loss_percentage"] = (summary["losing_trades"] / summary["total_trades"] * 100).round(2)
    # Always show both strategies. A zero-row filtered book is itself a result,
    # rather than a reason to hide the required comparison.
    summary = summary.reindex(["BASIC_SMMA", "ML_FILTERED"], fill_value=0)

    basic = closed[closed.strategy == "BASIC_SMMA"].set_index("signal_id")
    filtered = closed[closed.strategy == "ML_FILTERED"].set_index("signal_id")
    avoided = basic.loc[~basic.index.isin(filtered.index)]
    avoided_losses = int((avoided.pnl <= 0).sum())
    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total_crossover_signals": int(len(basic)),
        "signals_accepted": int(len(filtered)),
        "signals_avoided": int(len(avoided)),
        "losing_trades_avoided": avoided_losses,
        "losing_trades_avoided_percentage": round(avoided_losses / max(int((basic.pnl <= 0).sum()), 1) * 100, 2),
        "deterioration_exits": int((closed.status == "CLOSED_DETERIORATING").sum()),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=True)
    report_dir = Path(args.output).parent
    basic.reset_index().to_csv(report_dir / "basic_trades.csv", index=False)
    filtered.reset_index().to_csv(report_dir / "filtered_trades.csv", index=False)
    payload = {"summary": summary.reset_index().to_dict("records"), "comparison": metrics, "collection_provenance": manifest}
    Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if args.events:
        events = pd.read_csv(args.events)
        # Files exported by earlier application versions predate the signal_id
        # column. Rebuild the same stable key used by PaperBroker so those
        # collected sessions remain reportable.
        if "signal_id" not in events.columns:
            event_times = pd.to_datetime(events["timestamp"], errors="coerce")
            events["signal_id"] = (
                event_times.dt.strftime("%Y-%m-%dT%H:%M:%S")
                + "|" + events["symbol"].fillna("")
                + "|" + events["signal"].fillna("")
            )
        avoided_events = events[(events.signal.isin(["BUY", "SELL"])) & (events.decision == "AVOID")].copy()
        avoided_events = avoided_events[avoided_events.signal_id.isin(avoided.index)]
        outcome = avoided.reset_index()[["signal_id", "status", "exit_price", "pnl"]]
        avoided_events = avoided_events.merge(outcome, on="signal_id", how="left")
        columns = ["timestamp", "symbol", "signal", "ltp", "probability", "decision", "reasons", "status", "exit_price", "pnl"]
        avoided_events[columns].to_csv(Path(args.output).parent / "avoided_signals_with_reasons.csv", index=False)
        events.to_csv(report_dir / "day2_events.csv", index=False)
    (report_dir / "final_report.md").write_text(
        "# Paper-trading performance report\n\n"
        "This report compares every eligible SMMA crossover with the ML-filtered paper strategy. "
        "Features are captured at the crossover; future prices are used only for post-trade outcomes.\n\n"
        + "## Comparison\n\n```json\n" + json.dumps(metrics, indent=2) + "\n```\n\n"
        + "## Collection provenance\n\n```json\n" + json.dumps(manifest, indent=2) + "\n```\n",
        encoding="utf-8")
    print(summary.to_string())
    print("\nComparison:")
    for key, value in metrics.items(): print(f"{key}: {value}")
    print(f"\nWrote {args.output} and {args.json}")


def verify_submission(args):
    """Fail fast when the deliverables are not genuine, ordered live evidence."""
    day1 = session_manifest(Path(args.day1) / "screen_events.csv")
    day2 = session_manifest(Path(args.day2) / "screen_events.csv")
    errors: list[str] = []
    for name, manifest, phase in (("day one", day1, "COLLECT"), ("day two", day2, "VALIDATE")):
        if not manifest:
            errors.append(f"{name}: session_manifest.json is missing")
            continue
        if manifest.get("broker_mode") != "ANGELONE": errors.append(f"{name}: not collected in ANGELONE live mode")
        if manifest.get("run_phase") != phase: errors.append(f"{name}: expected {phase}, got {manifest.get('run_phase')}")
        if manifest.get("raw_tick_count", 0) < 120: errors.append(f"{name}: fewer than 120 raw one-minute ticks")
    try:
        day1_date = pd.Timestamp(day1["start_timestamp"]).date()
        day2_date = pd.Timestamp(day2["start_timestamp"]).date()
        if day2_date <= day1_date: errors.append("day two: validation date must be after the day-one collection date")
    except (KeyError, TypeError, ValueError):
        errors.append("collection dates are missing or invalid")
    metadata_path = Path(args.model).with_name("model_metadata.json")
    if not Path(args.model).exists() or not metadata_path.exists():
        errors.append("trained model or model_metadata.json is missing")
    else:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = str((Path(args.day1) / "screen_events.csv").resolve())
        if metadata.get("source_file") != expected: errors.append("model was not trained from the supplied day-one events")
    if not Path(args.report).exists(): errors.append("final performance summary is missing")
    if errors:
        raise ValueError("Submission evidence is incomplete:\n- " + "\n- ".join(errors))
    print("Submission evidence verified: live day-one collection, next-day validation, model, and report are present.")

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(required=True)
    t=s.add_parser("train"); t.add_argument("--input",required=True); t.add_argument("--model",default="models/crossover_filter.joblib"); t.add_argument("--holding-minutes",type=int,default=15); t.add_argument("--profit-target-pct",type=float,default=.005); t.add_argument("--stop-loss-pct",type=float,default=.005); t.add_argument("--allow-synthetic",action="store_true",help="Development-only override; never use for assignment evidence."); t.set_defaults(func=train)
    r=s.add_parser("report"); r.add_argument("--trades",required=True); r.add_argument("--events", help="screen_events.csv; exports avoided signals with reasons and baseline outcomes"); r.add_argument("--output",default="reports/performance_summary.csv"); r.add_argument("--json",default="reports/performance_summary.json"); r.add_argument("--allow-synthetic",action="store_true",help="Development-only override; never use for assignment evidence."); r.set_defaults(func=report)
    v=s.add_parser("verify-submission"); v.add_argument("--day1",default="data/day1"); v.add_argument("--day2",default="data/day2"); v.add_argument("--model",default="models/crossover_filter.joblib"); v.add_argument("--report",default="reports/performance_summary.json"); v.set_defaults(func=verify_submission)
    args=p.parse_args(); args.func(args)


if __name__ == "__main__":
    main()
