from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd
from config import RiskConfig
from strategy.signals import Signal


@dataclass
class Position:
    ticker: str
    shares: float
    entry_price: float
    stop_loss: float
    take_profit: float

    @property
    def cost_basis(self) -> float:
        return self.shares * self.entry_price


@dataclass
class Trade:
    ticker: str
    action: str          # "BUY" | "SELL"
    shares: float
    price: float
    date: pd.Timestamp
    pnl: float = 0.0     # only set on close


class PaperBroker:
    """
    Simulates a brokerage account with no real money.

    Rules enforced:
    - Position sizing: fixed % of current portfolio value
    - Max concurrent positions: configurable
    - Per-position stop-loss and take-profit
    - No fractional shares (floor to whole shares)
    """

    def __init__(self, rcfg: RiskConfig):
        self.rcfg = rcfg
        self.cash: float = rcfg.initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[dict] = []

    # ------------------------------------------------------------------
    # Core actions
    # ------------------------------------------------------------------

    def buy(self, ticker: str, price: float, date: pd.Timestamp) -> Optional[Trade]:
        if ticker in self.positions:
            return None   # already holding
        if len(self.positions) >= self.rcfg.max_open_positions:
            return None   # at capacity

        portfolio_value = self.portfolio_value({ticker: price})
        spend = portfolio_value * self.rcfg.position_size_pct
        shares = int(spend // price)    # whole shares only
        cost = shares * price

        if shares == 0 or cost > self.cash:
            return None

        self.cash -= cost
        self.positions[ticker] = Position(
            ticker=ticker,
            shares=shares,
            entry_price=price,
            stop_loss=price * (1 - self.rcfg.stop_loss_pct),
            take_profit=price * (1 + self.rcfg.take_profit_pct),
        )
        trade = Trade(ticker=ticker, action="BUY", shares=shares, price=price, date=date)
        self.trades.append(trade)
        return trade

    def sell(self, ticker: str, price: float, date: pd.Timestamp, reason: str = "SIGNAL") -> Optional[Trade]:
        pos = self.positions.pop(ticker, None)
        if pos is None:
            return None

        proceeds = pos.shares * price
        self.cash += proceeds
        pnl = proceeds - pos.cost_basis

        trade = Trade(ticker=ticker, action=f"SELL({reason})", shares=pos.shares, price=price, date=date, pnl=pnl)
        self.trades.append(trade)
        return trade

    def check_stops(self, prices: Dict[str, float], date: pd.Timestamp) -> List[Trade]:
        """Evaluate stop-loss and take-profit for all open positions."""
        closed: List[Trade] = []
        for ticker, pos in list(self.positions.items()):
            price = prices.get(ticker)
            if price is None:
                continue
            if price <= pos.stop_loss:
                closed.append(self.sell(ticker, price, date, reason="STOP_LOSS"))
            elif price >= pos.take_profit:
                closed.append(self.sell(ticker, price, date, reason="TAKE_PROFIT"))
        return [t for t in closed if t]

    def process_signal(self, ticker: str, signal: Signal, price: float, date: pd.Timestamp) -> Optional[Trade]:
        if signal == Signal.BUY:
            return self.buy(ticker, price, date)
        if signal == Signal.SELL and ticker in self.positions:
            return self.sell(ticker, price, date, reason="SIGNAL")
        return None

    # ------------------------------------------------------------------
    # Portfolio state
    # ------------------------------------------------------------------

    def portfolio_value(self, current_prices: Dict[str, float]) -> float:
        holdings = sum(
            pos.shares * current_prices.get(pos.ticker, pos.entry_price)
            for pos in self.positions.values()
        )
        return self.cash + holdings

    def snapshot(self, date: pd.Timestamp, current_prices: Dict[str, float]) -> dict:
        value = self.portfolio_value(current_prices)
        snap = {"date": date, "portfolio_value": value, "cash": self.cash, "n_positions": len(self.positions)}
        self.equity_curve.append(snap)
        return snap

    def summary(self) -> dict:
        sells = [t for t in self.trades if t.action.startswith("SELL")]
        total_pnl = sum(t.pnl for t in sells)
        wins = [t for t in sells if t.pnl > 0]
        return {
            "total_trades": len(sells),
            "win_rate": len(wins) / len(sells) if sells else 0,
            "total_pnl": total_pnl,
            "final_cash": self.cash,
        }
