import pandas as pd

def smma(values: pd.Series, period: int) -> pd.Series:
    """Smoothed moving average: seed with SMA, then (prior*(n-1)+x)/n."""
    values = values.astype(float)
    out = pd.Series(index=values.index, dtype=float)
    if len(values) < period:
        return out
    out.iloc[period - 1] = values.iloc[:period].mean()
    for i in range(period, len(values)):
        out.iloc[i] = (out.iloc[i - 1] * (period - 1) + values.iloc[i]) / period
    return out

def crossover(previous_fast: float, previous_slow: float, fast: float, slow: float) -> str | None:
    if any(pd.isna(x) for x in (previous_fast, previous_slow, fast, slow)):
        return None
    if previous_fast <= previous_slow and fast > slow:
        return "BUY"
    if previous_fast >= previous_slow and fast < slow:
        return "SELL"
    return None
