import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict
from config import Config
from broker.paper import PaperBroker
from strategy.signals import Signal


def run_backtest(
    signals_by_ticker: Dict[str, pd.Series],
    price_by_ticker: Dict[str, pd.Series],
    cfg: Config,
) -> dict:
    """
    Step through time bar-by-bar, applying signals and tracking portfolio equity.

    signals_by_ticker: {ticker: pd.Series of Signal values indexed by date}
    price_by_ticker:   {ticker: pd.Series of Close prices indexed by date}
    """
    broker = PaperBroker(cfg.risk)

    # Union of all dates across tickers, sorted
    all_dates = sorted(set().union(*[s.index for s in signals_by_ticker.values()]))

    for date in all_dates:
        current_prices = {
            t: price_by_ticker[t].get(date, np.nan)
            for t in price_by_ticker
            if not np.isnan(price_by_ticker[t].get(date, np.nan))
        }

        # 1. Check stops before acting on new signals (realistic execution order)
        broker.check_stops(current_prices, date)

        # 2. Process today's signals for each ticker
        for ticker, sig_series in signals_by_ticker.items():
            if date not in sig_series.index:
                continue
            signal = sig_series[date]
            price = current_prices.get(ticker)
            if price and not np.isnan(price):
                broker.process_signal(ticker, signal, price, date)

        # 3. Record portfolio snapshot
        broker.snapshot(date, current_prices)

    return _compute_metrics(broker, cfg.risk.initial_capital)


def _compute_metrics(broker: PaperBroker, initial_capital: float) -> dict:
    equity_df = pd.DataFrame(broker.equity_curve).set_index("date")
    equity = equity_df["portfolio_value"]

    daily_returns = equity.pct_change().dropna()
    total_return = (equity.iloc[-1] / initial_capital) - 1
    annualized_return = (1 + total_return) ** (252 / len(equity)) - 1

    # Sharpe ratio: annualized return above risk-free rate per unit of volatility.
    # Risk-free rate assumed 0 for simplicity (or subtract 0.05/252 per day for 5% rate).
    sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0

    # Max drawdown: largest peak-to-trough decline — measures worst-case loss
    rolling_max = equity.cummax()
    drawdowns = (equity - rolling_max) / rolling_max
    max_drawdown = drawdowns.min()

    summary = broker.summary()

    return {
        "equity_curve": equity_df,
        "total_return_pct": total_return * 100,
        "annualized_return_pct": annualized_return * 100,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": max_drawdown * 100,
        "total_trades": summary["total_trades"],
        "win_rate_pct": summary["win_rate"] * 100,
        "total_pnl": summary["total_pnl"],
        "trades": broker.trades,
    }


def print_results(results: dict) -> None:
    print("\n" + "=" * 50)
    print("  BACKTEST RESULTS")
    print("=" * 50)
    print(f"  Total Return:       {results['total_return_pct']:+.2f}%")
    print(f"  Annualized Return:  {results['annualized_return_pct']:+.2f}%")
    print(f"  Sharpe Ratio:       {results['sharpe_ratio']:.3f}")
    print(f"  Max Drawdown:       {results['max_drawdown_pct']:.2f}%")
    print(f"  Total Trades:       {results['total_trades']}")
    print(f"  Win Rate:           {results['win_rate_pct']:.1f}%")
    print(f"  Total P&L:          ${results['total_pnl']:,.2f}")
    print("=" * 50)


def plot_equity_curve(results: dict, benchmark_prices: pd.Series | None = None) -> None:
    equity = results["equity_curve"]["portfolio_value"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [3, 1]})

    # --- Equity curve ---
    ax1 = axes[0]
    ax1.plot(equity.index, equity.values, label="Bot Portfolio", linewidth=1.5, color="steelblue")
    if benchmark_prices is not None:
        # Normalize benchmark to same starting capital
        bench = benchmark_prices.reindex(equity.index, method="ffill")
        bench_equity = bench / bench.iloc[0] * equity.iloc[0]
        ax1.plot(bench_equity.index, bench_equity.values, label="Benchmark (Buy & Hold)", linewidth=1.2,
                 color="gray", linestyle="--")
    ax1.set_title("Portfolio Equity Curve")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # --- Drawdown ---
    ax2 = axes[1]
    rolling_max = equity.cummax()
    drawdown = (equity - rolling_max) / rolling_max * 100
    ax2.fill_between(drawdown.index, drawdown.values, 0, color="crimson", alpha=0.4)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_xlabel("Date")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("backtest_results.png", dpi=150)
    print("\n  Chart saved → backtest_results.png")
    plt.close()
