"""
Trader Bot — entry point.

Usage:
    python main.py                         # default config (AAPL, MSFT, GOOGL)
    python main.py --tickers TSLA NVDA     # custom tickers
    python main.py --period 5y --horizon 10
    python main.py --no-plot               # skip chart
"""

import argparse
import sys

from config import Config, DataConfig, FeatureConfig, MLConfig, RiskConfig
from data.fetcher import fetch_all
from features.indicators import build_features_and_target
from ml.model import PriceDirectionModel
from strategy.signals import signals_from_full_df
from backtest.engine import run_backtest, print_results, plot_equity_curve


def parse_args():
    p = argparse.ArgumentParser(description="ML Trader Bot")
    p.add_argument("--tickers", nargs="+", default=None, help="Stock tickers to trade")
    p.add_argument("--period", default=None, help="Data period (e.g. 2y, 5y)")
    p.add_argument("--horizon", type=int, default=None, help="Prediction horizon in bars")
    p.add_argument("--capital", type=float, default=None, help="Starting capital in USD")
    p.add_argument("--threshold", type=float, default=None, help="ML confidence threshold (0.5–1.0)")
    p.add_argument("--no-plot", action="store_true", help="Skip equity chart")
    return p.parse_args()


def build_config(args) -> Config:
    cfg = Config()
    if args.tickers:
        cfg.data.tickers = args.tickers
    if args.period:
        cfg.data.period = args.period
    if args.horizon:
        cfg.ml.target_horizon = args.horizon
    if args.capital:
        cfg.risk.initial_capital = args.capital
    if args.threshold:
        cfg.ml.prediction_threshold = args.threshold
    return cfg


def main():
    args = parse_args()
    cfg = build_config(args)

    print("\n=== Trader Bot Starting ===")
    print(f"  Tickers:    {cfg.data.tickers}")
    print(f"  Period:     {cfg.data.period}")
    print(f"  ML horizon: {cfg.ml.target_horizon} bars")
    print(f"  Capital:    ${cfg.risk.initial_capital:,.0f}")
    print(f"  Threshold:  {cfg.ml.prediction_threshold}")

    # ── 1. Fetch data ────────────────────────────────────────────────
    print("\n[1/5] Fetching market data...")
    data = fetch_all(cfg.data)
    if not data:
        print("ERROR: No data loaded. Check tickers and network.")
        sys.exit(1)

    # ── 2. Feature engineering + ML ─────────────────────────────────
    print("\n[2/5] Building features and training models...")
    models = {}
    full_dfs = {}
    feature_cols_by_ticker = {}

    for ticker, df in data.items():
        X, y, full_df = build_features_and_target(df, cfg.features, cfg.ml)
        model = PriceDirectionModel(cfg.ml)
        metrics = model.train(X, y)

        print(f"\n  [{ticker}] Accuracy: {metrics['accuracy']:.2%} "
              f"(train={metrics['n_train']}, test={metrics['n_test']})")
        print(f"  [{ticker}] Top features:")
        for feat, imp in model.feature_importance(5).items():
            print(f"           {feat:<30} {imp:.4f}")

        models[ticker] = model
        full_dfs[ticker] = full_df
        feature_cols_by_ticker[ticker] = list(X.columns)

    # ── 3. Generate signals ──────────────────────────────────────────
    print("\n[3/5] Generating trading signals...")
    signals_by_ticker = {}
    for ticker in data:
        signals_by_ticker[ticker] = signals_from_full_df(
            full_dfs[ticker], models[ticker], feature_cols_by_ticker[ticker], cfg.ml
        )
        buys = (signals_by_ticker[ticker] == 1).sum()
        sells = (signals_by_ticker[ticker] == 0).sum()
        print(f"  [{ticker}] BUY={buys}  SELL={sells}")

    # ── 4. Backtest ──────────────────────────────────────────────────
    print("\n[4/5] Running backtest...")
    price_by_ticker = {t: full_dfs[t]["Close"] for t in full_dfs}
    results = run_backtest(signals_by_ticker, price_by_ticker, cfg)

    # ── 5. Results ───────────────────────────────────────────────────
    print("\n[5/5] Results")
    print_results(results)

    if not args.no_plot:
        # Use first ticker's price as benchmark proxy
        first_ticker = list(price_by_ticker.keys())[0]
        plot_equity_curve(results, benchmark_prices=price_by_ticker[first_ticker])


if __name__ == "__main__":
    main()
