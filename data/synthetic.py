"""
Generates realistic synthetic OHLCV data using Geometric Brownian Motion (GBM).

GBM is the same model underpinning Black-Scholes option pricing.
It produces log-normally distributed returns — a reasonable first-order
approximation of real stock price behavior.

Useful for:
  - Testing the bot when Yahoo Finance is blocked / offline
  - Unit testing indicators and ML pipeline
  - Experimenting with different volatility regimes
"""

import numpy as np
import pandas as pd


def generate_ohlcv(
    ticker: str = "FAKE",
    n_bars: int = 504,           # ~2 trading years
    start_price: float = 100.0,
    annual_drift: float = 0.08,  # 8% expected annual return
    annual_vol: float = 0.20,    # 20% annual volatility (typical large-cap)
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Simulate daily OHLCV bars via GBM.

    Each day's close follows: S(t+1) = S(t) * exp((μ - σ²/2)dt + σ√dt * ε)
    where ε ~ N(0,1), dt = 1/252 (one trading day as fraction of year).
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    mu = annual_drift
    sigma = annual_vol

    closes = [start_price]
    for _ in range(n_bars - 1):
        eps = rng.standard_normal()
        next_price = closes[-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * eps)
        closes.append(next_price)
    closes = np.array(closes)

    # Simulate intraday range: open/high/low as perturbations of close
    daily_sigma = sigma * np.sqrt(dt)
    opens = closes * np.exp(rng.normal(0, daily_sigma * 0.5, n_bars))
    highs = np.maximum(opens, closes) * np.exp(np.abs(rng.normal(0, daily_sigma * 0.3, n_bars)))
    lows = np.minimum(opens, closes) * np.exp(-np.abs(rng.normal(0, daily_sigma * 0.3, n_bars)))

    # Volume: log-normal with occasional spikes
    base_vol = 1_000_000
    volumes = rng.lognormal(mean=np.log(base_vol), sigma=0.5, size=n_bars).astype(int)

    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_bars)   # business days

    df = pd.DataFrame({
        "Open": opens,
        "High": highs,
        "Low": lows,
        "Close": closes,
        "Volume": volumes,
    }, index=dates)

    return df


def generate_all(tickers: list[str], n_bars: int = 504) -> dict[str, pd.DataFrame]:
    """Generate synthetic data for a list of tickers, each with a unique seed."""
    return {
        ticker: generate_ohlcv(ticker=ticker, n_bars=n_bars, seed=hash(ticker) % (2**31))
        for ticker in tickers
    }
