from pathlib import Path

import pandas as pd
import streamlit as st

from src.broker import AngelOneFeed, SimulatedFeed
from src.config import Settings
from src.engine import ScreeningEngine
from src.live import LiveCollector
from src.model import CrossoverFilter

st.set_page_config(page_title="AI/ML Stock Screener", layout="wide")
st.title("AI/ML Real-Time Stock Screener - Paper Trading Only")
st.caption("SMMA(20/120) + LTQ/ETQ + bid/ask depth. No live orders are sent.")


@st.cache_resource
def make_engine():
    cfg = Settings()
    model_path = "models/crossover_filter.joblib"
    if cfg.run_phase == "VALIDATE" and not Path(model_path).exists():
        raise FileNotFoundError("VALIDATE mode requires the day-one trained model at models/crossover_filter.joblib")
    # Day-one collection must remain independent of any earlier fitted model.
    # Only the next-day VALIDATE phase is allowed to load and use it.
    model = CrossoverFilter.load(model_path) if cfg.run_phase == "VALIDATE" else CrossoverFilter()
    if cfg.mode == "SIMULATED":
        feed = SimulatedFeed()
    elif cfg.mode == "ANGELONE":
        feed = AngelOneFeed(cfg.angelone_api_key, cfg.angelone_client_code, cfg.angelone_pin, cfg.angelone_totp, cfg.angelone_tokens)
    else:
        raise ValueError("MODE must be SIMULATED or ANGELONE")
    engine = ScreeningEngine(cfg, model)
    return engine, feed, LiveCollector(engine, feed)


engine, feed, collector = make_engine()
left, right = st.columns([1, 3])
with left:
    st.subheader("Control")
    st.write(f"Mode: `{Settings().mode}`")
    st.write(f"Run phase: `{Settings().run_phase}`")
    st.write("Evidence source:", "synthetic demo — not submittable" if Settings().mode == "SIMULATED" else "Angel One live market data")
    if Settings().run_phase == "VALIDATE":
        st.success("DAY 2 VALIDATION — TRAINING DISABLED")
    st.write("Model:", "day-one model loaded" if engine.model.is_trained else "not used during collection")
    st.write("Broker connection:", collector.feed.health_check().get("status", "unknown"))
    st.write("Current time:", pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"))
    if engine.model.is_trained:
        st.write("Model version:", engine.model.training_metadata.get("version", "saved day-one model"))
        importance = engine.model.feature_importance()
        if importance:
            st.caption("Top model features")
            st.dataframe(pd.DataFrame(list(importance.items())[:5], columns=["feature", "importance"]), hide_index=True)
    if Settings().mode == "ANGELONE":
        if st.button("Start live collection", type="primary", disabled=collector.is_running):
            collector.start()
        if st.button("Stop live collection", disabled=not collector.is_running):
            collector.stop()
        st.write("Live collector:", "running" if collector.is_running else "stopped")
        if collector.last_error:
            st.error(collector.last_error)
    if st.button("Advance one 1-minute tick", type="primary"):
        engine.on_tick(feed.next_tick())
    if st.button("Warm up / run 150 demo minutes", disabled=Settings().mode != "SIMULATED"):
        for _ in range(150):
            engine.on_tick(feed.next_tick())
    if st.button("Save collected data"):
        target = "data/day1" if Settings().run_phase == "COLLECT" else "data/day2"
        engine.save_csv(target)
        st.success(f"Saved raw ticks, screening events, paper trades, and session manifest in {target}/.")
    st.warning("Day 2 validation must use a saved model only. Do not retrain while validating.")


@st.fragment(run_every="5s")
def dashboard():
    events = pd.DataFrame(engine.events)
    trades = engine.paper.frame()
    with right:
        if events.empty:
            st.info("Run at least 121 ticks to initialise SMMA(120).")
        else:
            # Rejected stocks are deliberately recorded before indicators are
            # calculated, therefore they do not have SMMA/feature columns.
            analysed = events.dropna(subset=["smma20", "smma120"], how="any") if {"smma20", "smma120"}.issubset(events.columns) else pd.DataFrame()
            if analysed.empty:
                rejected_count = int((events.get("decision", pd.Series(dtype=str)) == "REJECTED").sum())
                st.info(f"Collecting warm-up data. {rejected_count} stocks were rejected by eligibility rules; indicators appear after 121 eligible one-minute ticks.")
                return
            latest = analysed.iloc[-1]
            a, b, c, d = st.columns(4)
            a.metric("Stock / LTP", f"{latest.symbol} / INR {latest.ltp:.2f}")
            b.metric("SMMA 20 / 120", f"{latest.smma20:.2f} / {latest.smma120:.2f}")
            c.metric("Bid / Ask imbalance", f"{latest.bid_ask_imbalance:.1%}")
            d.metric("ML probability", "N/A" if pd.isna(latest.probability) else f"{latest.probability:.0%}")
            st.subheader("Live market depth")
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("LTQ / ETQ", f"{latest.ltq:,.0f} / {latest.etq:,.0f}")
            q2.metric("Bid price / quantity", f"{latest.bid_price:.2f} / {latest.bid_qty:,.0f}")
            q3.metric("Ask price / quantity", f"{latest.ask_price:.2f} / {latest.ask_qty:,.0f}")
            q4.metric("Spread", f"{latest.spread_bps:.1f} bps")
            st.subheader("Latest screening events")
            cols = ["timestamp", "symbol", "ltp", "smma20", "smma120", "ltq", "etq", "bid_price", "bid_qty", "ask_price", "ask_qty", "bid_ask_imbalance", "signal", "probability", "decision", "reasons"]
            st.dataframe(events.reindex(columns=cols).tail(30), use_container_width=True, hide_index=True)
            st.caption(f"Latest decision: {latest.decision or 'UNKNOWN'} — {latest.reasons or 'No crossover on this minute'}")

        st.subheader("Paper trades and live P/L")
        if trades.empty:
            st.info("No crossovers yet.")
        else:
            closed = trades[trades.status != "OPEN"]
            basic = closed[closed.strategy == "BASIC_SMMA"]
            filtered = closed[closed.strategy == "ML_FILTERED"]
            all_basic = trades[trades.strategy == "BASIC_SMMA"]
            all_filtered = trades[trades.strategy == "ML_FILTERED"]
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Total crossover signals", int(len(all_basic)))
            p2.metric("Accepted signals", int(len(all_filtered)))
            p3.metric("Basic simulated P/L", f"INR {basic.pnl.sum():,.0f}")
            p4.metric("Filtered simulated P/L", f"INR {filtered.pnl.sum():,.0f}")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Signals avoided", int(len(all_basic) - len(all_filtered)))
            c2.metric("Basic win rate", "N/A" if basic.empty else f"{(basic.pnl > 0).mean():.0%}")
            c3.metric("Filtered win rate", "N/A" if filtered.empty else f"{(filtered.pnl > 0).mean():.0%}")
            c4.metric("Deterioration exits", int((trades.status == "CLOSED_DETERIORATING").sum()))
            st.dataframe(trades, use_container_width=True, hide_index=True)


dashboard()
