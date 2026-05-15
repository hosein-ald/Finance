import pandas as pd
import numpy as np
import talib
from config import FeatureConfig, MLConfig


def add_indicators(df: pd.DataFrame, fcfg: FeatureConfig) -> pd.DataFrame:
    """Compute technical indicators and append them as new columns."""
    out = df.copy()
    close = out["Close"].values.astype(float)
    high = out["High"].values.astype(float)
    low = out["Low"].values.astype(float)
    volume = out["Volume"].values.astype(float)

    # --- Trend: Simple Moving Averages ---
    # Each SMA smooths price over N periods; price above SMA → uptrend
    for period in fcfg.sma_periods:
        sma = talib.SMA(close, timeperiod=period)
        out[f"sma_{period}"] = sma
        out[f"price_to_sma_{period}"] = close / sma - 1   # % distance from SMA

    # --- Momentum: RSI (Relative Strength Index) ---
    # Oscillates 0-100. >70 = overbought, <30 = oversold.
    out["rsi"] = talib.RSI(close, timeperiod=fcfg.rsi_period)

    # --- Trend + Momentum: MACD ---
    # Difference between two EMAs. Signal line crossovers indicate momentum shifts.
    macd, macd_signal, macd_hist = talib.MACD(
        close,
        fastperiod=fcfg.macd_fast,
        slowperiod=fcfg.macd_slow,
        signalperiod=fcfg.macd_signal,
    )
    out["macd"] = macd
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist   # histogram = macd - signal

    # --- Volatility: Bollinger Bands ---
    # Upper/lower bands are N std-devs from a moving average.
    # Price touching lower band = potential bounce; upper = potential reversal.
    bb_upper, bb_mid, bb_lower = talib.BBANDS(
        close,
        timeperiod=fcfg.bb_period,
        nbdevup=fcfg.bb_std,
        nbdevdn=fcfg.bb_std,
    )
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["bb_width"] = (bb_upper - bb_lower) / bb_mid
    # Where price sits within the band: 0 = at lower, 1 = at upper
    out["bb_pct"] = np.where(
        (bb_upper - bb_lower) > 0,
        (close - bb_lower) / (bb_upper - bb_lower),
        0.5,
    )

    # --- Volume ---
    vol_ma = talib.SMA(volume, timeperiod=fcfg.volume_ma_period)
    out["volume_ratio"] = np.where(vol_ma > 0, volume / vol_ma, 1.0)

    # --- Returns ---
    out["return_1d"] = out["Close"].pct_change(1)
    out["return_5d"] = out["Close"].pct_change(5)

    # --- Realized Volatility ---
    out["volatility_20d"] = out["return_1d"].rolling(20).std()

    return out


def build_features_and_target(df: pd.DataFrame, fcfg: FeatureConfig, mcfg: MLConfig):
    """
    Return (X, y, full_df) ready for scikit-learn.

    Target: 1 if Close[t + horizon] > Close[t], else 0.
    We shift the target backward so each row's label reflects the *future* outcome.
    Feature columns exclude raw OHLCV and the target itself to avoid leakage.
    """
    df = add_indicators(df, fcfg)

    # Binary classification target
    future_return = df["Close"].shift(-mcfg.target_horizon) / df["Close"] - 1
    df["target"] = (future_return > 0).astype(int)

    feature_cols = [c for c in df.columns if c not in (
        "Open", "High", "Low", "Close", "Volume",
        "bb_upper", "bb_lower",          # raw band values leak scale; use ratios instead
        "target",
    ) and not c.startswith("sma_")]      # raw SMA values also scale-leak; use price_to_sma_*

    df.dropna(inplace=True)

    X = df[feature_cols]
    y = df["target"]
    return X, y, df
