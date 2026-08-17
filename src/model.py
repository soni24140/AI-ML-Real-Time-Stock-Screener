from pathlib import Path
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .features import FEATURE_COLUMNS
from .types import Decision

class CrossoverFilter:
    def __init__(self, pipeline=None):
        self.pipeline = pipeline
        self.training_metadata: dict = {}

    @property
    def is_trained(self) -> bool:
        """Whether this instance contains a fitted day-one model."""
        return self.pipeline is not None

    def train(self, signals: pd.DataFrame):
        required = set(FEATURE_COLUMNS + ["profitable"])
        missing = required - set(signals.columns)
        if missing: raise ValueError(f"Training data missing: {sorted(missing)}")
        if signals.profitable.nunique() < 2: raise ValueError("Need both profitable and losing labelled signals.")
        self.pipeline = Pipeline([("impute", SimpleImputer(strategy="median")),
                                  ("model", RandomForestClassifier(
                                      n_estimators=300, min_samples_leaf=2,
                                      class_weight="balanced", random_state=42, n_jobs=-1))])
        self.pipeline.fit(signals[FEATURE_COLUMNS], signals["profitable"].astype(int))
        self.training_metadata = {
            "trained_at": datetime.now().isoformat(timespec="seconds"),
            "training_rows": int(len(signals)),
            "positive_rows": int(signals["profitable"].sum()),
            "negative_rows": int((signals["profitable"] == 0).sum()),
            "feature_columns": FEATURE_COLUMNS,
            "model_type": "RandomForestClassifier",
        }
        return self

    def feature_importance(self) -> dict[str, float]:
        """Return fitted forest importances, or an empty mapping before training."""
        if not self.pipeline:
            return {}
        estimator = self.pipeline.named_steps["model"]
        values = getattr(estimator, "feature_importances_", None)
        if values is None:
            return {}
        return dict(sorted(zip(FEATURE_COLUMNS, map(float, values)), key=lambda item: item[1], reverse=True))

    def decide(self, features: dict, threshold: float) -> Decision:
        buy = int(features.get("signal_is_buy", 0))
        prob = 0.50 if self.pipeline is None else float(self.pipeline.predict_proba(pd.DataFrame([features])[FEATURE_COLUMNS])[0, 1])
        reasons = explain(features, buy)
        directional_checks = (
            [features.get("ltq_change", 0) > 0, features.get("bid_ask_imbalance", 0) > 0,
             features.get("price_return_1", 0) >= 0, features.get("smma20_slope", 0) > 0]
            if buy else
            [features.get("ltq_change", 0) < 0, features.get("bid_ask_imbalance", 0) < 0,
             features.get("price_return_1", 0) <= 0, features.get("smma20_slope", 0) < 0]
        )
        support_count = sum(directional_checks)
        action = "ACCEPT" if prob >= threshold and support_count >= 3 else "AVOID"
        if prob < threshold:
            reasons.insert(0, f"ML confidence {prob:.0%} is below acceptance threshold")
        elif support_count < 3:
            reasons.insert(0, "insufficient LTQ, depth, price, and SMMA confirmation")
        elif action == "ACCEPT":
            reasons.insert(0, f"ML confidence {prob:.0%} and {support_count}/4 directional checks support signal")
        return Decision(prob, action, reasons[:4])

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True); joblib.dump(self, path)

    @classmethod
    def load(cls, path: str): return joblib.load(path)

def explain(f: dict, buy: int) -> list[str]:
    reasons = []
    imb = f["bid_ask_imbalance"]
    if (buy and imb > .10) or (not buy and imb < -.10): reasons.append("favourable bid/ask imbalance")
    if (buy and f["ltq_change"] > 0) or (not buy and f["ltq_change"] < 0): reasons.append("LTQ direction supports signal")
    if f["ltq_acceleration"] > 0: reasons.append("LTQ is accelerating")
    if f["spread_bps"] > 20: reasons.append("wide bid-ask spread raises execution risk")
    if f["depth_total"] < 2_000_000: reasons.append("insufficient visible depth")
    if not reasons: reasons.append("mixed order-flow and momentum evidence")
    return reasons
