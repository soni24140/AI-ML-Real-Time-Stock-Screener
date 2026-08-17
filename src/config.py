from dataclasses import dataclass
import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # Allows core modules/tests to run before optional UI dependencies are installed.
    pass

@dataclass(frozen=True)
class Settings:
    # BROKER_MODE is the public configuration name; MODE is retained for
    # backward compatibility with earlier local .env files.
    mode: str = os.getenv("BROKER_MODE", os.getenv("MODE", "SIMULATION")).upper().replace("SIMULATION", "SIMULATED").replace("ANGEL_ONE", "ANGELONE")
    run_phase: str = os.getenv("RUN_PHASE", "COLLECT").upper()
    min_ltp: float = float(os.getenv("MIN_LTP", "30"))
    max_ltp: float = float(os.getenv("MAX_LTP", "500"))
    min_bid_qty: int = int(os.getenv("MIN_BID_QTY", "1000000"))
    min_ask_qty: int = int(os.getenv("MIN_ASK_QTY", "1000000"))
    accept_threshold: float = float(os.getenv("ACCEPT_THRESHOLD", "0.60"))
    paper_capital: float = float(os.getenv("PAPER_CAPITAL", "1000000"))
    risk_per_trade: float = float(os.getenv("RISK_PER_TRADE", "0.02"))
    holding_minutes: int = int(os.getenv("HOLDING_MINUTES", "15"))
    stop_loss_pct: float = float(os.getenv("STOP_LOSS_PCT", "0.005"))
    take_profit_pct: float = float(os.getenv("TAKE_PROFIT_PCT", "0.005"))
    angelone_api_key: str = os.getenv("ANGEL_API_KEY", os.getenv("ANGELONE_API_KEY", ""))
    angelone_client_code: str = os.getenv("ANGEL_CLIENT_ID", os.getenv("ANGELONE_CLIENT_CODE", ""))
    angelone_pin: str = os.getenv("ANGEL_PASSWORD", os.getenv("ANGELONE_PIN", ""))
    angelone_totp: str = os.getenv("ANGEL_TOTP_SECRET", os.getenv("ANGELONE_TOTP", ""))
    # NSE cash tokens from Angel One's current instrument master, comma-separated.
    angelone_tokens: str = os.getenv("ANGELONE_NSE_TOKENS", "")
