import yfinance as yf
import pandas as pd
from typing import Dict
from config import DataConfig
from data.synthetic import generate_ohlcv


def fetch_ticker(ticker: str, cfg: DataConfig) -> pd.DataFrame:
    """Download OHLCV bars for a single ticker."""
    raw = yf.download(
        ticker,
        period=cfg.period,
        interval=cfg.interval,
        auto_adjust=True,   # adjusts for splits/dividends — prices are comparable over time
        progress=False,
    )

    if raw.empty:
        raise ValueError(f"No data returned for {ticker!r}. Check the ticker symbol.")

    # Flatten multi-level columns that yfinance sometimes produces
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    return df


def fetch_all(cfg: DataConfig, use_synthetic: bool = False) -> Dict[str, pd.DataFrame]:
    """
    Download data for every ticker in the config.
    Falls back to synthetic GBM data automatically if the live fetch fails
    (e.g. network blocked, bad ticker). Pass use_synthetic=True to force it.
    """
    result: Dict[str, pd.DataFrame] = {}
    for ticker in cfg.tickers:
        if use_synthetic:
            result[ticker] = generate_ohlcv(ticker=ticker, seed=hash(ticker) % (2**31))
            print(f"  [data] {ticker}: synthetic data ({len(result[ticker])} bars)")
            continue
        try:
            result[ticker] = fetch_ticker(ticker, cfg)
            print(f"  [data] {ticker}: {len(result[ticker])} bars loaded (live)")
        except Exception as exc:
            print(f"  [data] {ticker}: live fetch failed ({exc}) — using synthetic data")
            result[ticker] = generate_ohlcv(ticker=ticker, seed=hash(ticker) % (2**31))
            print(f"  [data] {ticker}: synthetic data ({len(result[ticker])} bars)")
    return result
