import pandas as pd
import numpy as np
from enum import IntEnum
from config import MLConfig


class Signal(IntEnum):
    SELL = 0
    HOLD = -1
    BUY = 1


def generate_signals(df: pd.DataFrame, predictions: np.ndarray, mcfg: MLConfig) -> pd.Series:
    """
    Map model predictions onto the dataframe index as Signal values.

    predictions: array of 1 (UP), 0 (DOWN), -1 (UNCERTAIN) aligned to df rows.
    """
    mapping = {1: Signal.BUY, 0: Signal.SELL, -1: Signal.HOLD}
    raw = pd.Series(predictions, index=df.index).map(mapping)

    # Apply a simple regime filter: suppress signals when 50d SMA is downtrending.
    # This avoids buying into a persistent bear trend even if RSI looks cheap.
    if "price_to_sma_50" in df.columns:
        downtrend = df["price_to_sma_50"] < -0.05   # price >5% below 50d SMA
        raw[downtrend & (raw == Signal.BUY)] = Signal.HOLD

    return raw


def signals_from_full_df(full_df: pd.DataFrame, model, feature_cols: list[str], mcfg: MLConfig) -> pd.Series:
    """Convenience: run prediction + signal generation on a labelled dataframe."""
    X = full_df[feature_cols]
    preds = model.predict(X, threshold=mcfg.prediction_threshold)
    return generate_signals(full_df, preds, mcfg)
