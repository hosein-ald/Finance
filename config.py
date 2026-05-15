from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    tickers: List[str] = field(default_factory=lambda: ["AAPL", "MSFT", "GOOGL"])
    period: str = "2y"          # yfinance period: 1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max
    interval: str = "1d"        # bar size: 1m,2m,5m,15m,30m,60m,90m,1h,1d,5d,1wk,1mo,3mo


@dataclass
class FeatureConfig:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    sma_periods: List[int] = field(default_factory=lambda: [5, 20, 50])
    volume_ma_period: int = 20


@dataclass
class MLConfig:
    target_horizon: int = 5     # predict price direction N bars ahead
    train_ratio: float = 0.7    # fraction of data used for training
    n_estimators: int = 200
    max_depth: int = 6
    min_samples_leaf: int = 20
    random_state: int = 42
    prediction_threshold: float = 0.55   # confidence required to act (>0.5 = bias toward high-conviction trades)


@dataclass
class RiskConfig:
    initial_capital: float = 10_000.0
    position_size_pct: float = 0.10     # max % of portfolio per trade
    max_open_positions: int = 3
    stop_loss_pct: float = 0.05         # 5% stop loss per position
    take_profit_pct: float = 0.15       # 15% take profit per position


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)


# Default config — import and override fields as needed
cfg = Config()
