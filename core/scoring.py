"""Weekly, point-in-time open-reference scoring, independent of factor search.

The market index must contain actual exchange sessions, including the session
following every weekly close used by the scorer. Missing valuations invalidate
an interval; they never remove a stock retrospectively from the liquidity pool.
"""

from __future__ import annotations

import re
from typing import Protocol

import numpy as np
import pandas as pd


_MAIN_BOARD = re.compile(r"(?:60[0135]\d{3}\.SH|00[0123]\d{3}\.SZ)\Z")
_BASE_FIELDS = ("open", "close", "volume", "amount")
_RAW_FIELDS = ("raw_open", "raw_high", "raw_low", "raw_volume")


class _Factor(Protocol):
    def evaluate(self, history: dict[str, pd.DataFrame]) -> pd.DataFrame: ...


def _rebalance(
    current: dict[str, float], target: dict[str, float], rate: float
) -> tuple[float, float]:
    """Return post-fee equity and gross traded notional / pre-trade equity.

    Targets refer to *post-fee* equity. Solve e + rate*|e*target-current| = 1
    piecewise-linearly, rather than financing fees with unreported borrowing.
    Starting at one, Newton steps cross at most one breakpoint per asset; the
    convex equation is monotone for 0 <= rate < 1.
    """
    symbols = sorted(current.keys() | target.keys())
    old = np.array([current.get(symbol, 0.0) for symbol in symbols])
    new = np.array([target.get(symbol, 0.0) for symbol in symbols])
    equity = 1.0
    for _ in range(len(symbols) + 2):
        signs = np.where(equity * new >= old, 1.0, -1.0)
        updated = float((1.0 + rate * np.dot(signs, old)) / (1.0 + rate * np.dot(signs, new)))
        if abs(updated - equity) <= 1e-14:
            equity = updated
            break
        equity = updated
    turnover = float(np.abs(equity * new - old).sum())
    return equity, turnover


class Scorer:
    """Score one inclusive feedback or judge interval, never both together.

    Each actual weekly close signals an equal-weight Top-K position at the next
    actual session's adjusted open, held until the next weekly entry. Pools are
    deterministic, factor-independent, trailing-20-session liquid main-board
    stocks. The equally weighted full pool is the benchmark. Both portfolios
    pay the same proportional costs on buys AND sells, with drift-aware
    rebalancing and explicit initial purchase / final liquidation.

    This is an adjusted-open reference calculation, NOT a fill simulation.
    Raw one-price/zero-volume observations are reported, not called executable.
    """

    def __init__(
        self,
        market: dict[str, pd.DataFrame],
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        *,
        pool_size: int = 30,
        top_k: int = 5,
        cost_bps: float = 10,
    ) -> None:
        if not isinstance(pool_size, int) or isinstance(pool_size, bool) or pool_size < 1:
            raise ValueError("pool_size must be a positive integer")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= pool_size:
            raise ValueError("top_k must be between one and pool_size")
        if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
            raise ValueError("cost_bps must be finite and in [0, 10000)")
        if any(field not in market for field in _BASE_FIELDS):
            raise ValueError("market requires open, close, volume and amount")
        reference = market["open"]
        if not isinstance(reference, pd.DataFrame) or not isinstance(reference.index, pd.DatetimeIndex):
            raise ValueError("market panels require a DatetimeIndex")
        index = reference.index
        columns = reference.columns
        if index.tz is not None or not index.is_unique or not index.is_monotonic_increasing:
            raise ValueError("sessions must be unique, sorted and timezone-naive")
        if index.hasnans or not index.equals(index.normalize()):
            raise ValueError("sessions must be nonmissing calendar dates")
        if not columns.is_unique or any(not isinstance(symbol, str) for symbol in columns):
            raise ValueError("symbols must be unique strings")
        if list(columns) != sorted(columns):
            raise ValueError("symbols must be sorted")
        for panel in market.values():
            if not isinstance(panel, pd.DataFrame) or not panel.index.equals(index) or not panel.columns.equals(columns):
                raise ValueError("market panels must have identical sessions and symbols")
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        if pd.isna(self.start) or pd.isna(self.end) or self.start.tz is not None or self.end.tz is not None:
            raise ValueError("interval requires timezone-naive dates")
        if self.start != self.start.normalize() or self.end != self.end.normalize() or self.start > self.end:
            raise ValueError("interval requires ordered inclusive calendar dates")
        self.market = market
        self.pool_size, self.top_k = pool_size, top_k
        self.cost_bps = float(cost_bps)
        self._eligible = [symbol for symbol in columns if _MAIN_BOARD.fullmatch(symbol)]
        # An observed following session, not the requested end or last loaded
        # row, establishes that a weekly close really occurred.
        weeks = index.to_period("W-SUN")
        signals = [position for position in range(len(index) - 1) if weeks[position] != weeks[position + 1]]
        self._periods = [
            (signal, signal + 1, following + 1)
            for signal, following in zip(signals, signals[1:])
            if index[signal] >= self.start and index[following + 1] <= self.end
        ]

    def _pool(self, signal: int) -> list[str]:
        if signal < 19:
            return []
        history = slice(signal - 19, signal + 1)
        amount = self.market["amount"].iloc[history].loc[:, self._eligible]
        volume = self.market["volume"].iloc[history].loc[:, self._eligible]
        complete = (np.isfinite(amount) & (amount > 0) & np.isfinite(volume) & (volume > 0)).all()
        liquidity = amount.loc[:, complete].mean()
        # Alphabetical input + stable sorting makes ties deterministic.
        return sorted(liquidity.sort_values(ascending=False, kind="stable").index[: self.pool_size])

    def _raw_diagnostics(self, pool: list[str], entry: int, exit_: int) -> dict[str, int]:
        rows = [entry, exit_]
        raw = {}
        for field in _RAW_FIELDS:
            raw[field] = (
                self.market[field].iloc[rows].loc[:, pool].to_numpy(dtype=float)
                if field in self.market
                else np.full((2, len(pool)), np.nan)
            )
        complete = np.logical_and.reduce([np.isfinite(raw[field]) for field in _RAW_FIELDS])
        complete &= (raw["raw_open"] > 0) & (raw["raw_low"] > 0) & (raw["raw_high"] >= raw["raw_low"]) & (raw["raw_volume"] >= 0)
        complete &= (raw["raw_open"] >= raw["raw_low"]) & (raw["raw_open"] <= raw["raw_high"])
        return {
            "raw_observations": 2 * len(pool),
            "missing_or_invalid_raw": int((~complete).sum()),
            "one_price": int((complete & (raw["raw_high"] == raw["raw_low"])).sum()),
            "zero_volume": int((np.isfinite(raw["raw_volume"]) & (raw["raw_volume"] == 0)).sum()),
        }

    def score(self, compiled_factor: _Factor) -> dict:
        """Return JSON-safe, date/path-free metrics; invalid windows score None."""
        result = {
            "valid": False,
            "net_active": None,
            "strategy_net": None,
            "benchmark_net": None,
            "coverage": 0.0,
            "turnover": None,
            "benchmark_turnover": None,
            "cost": None,
            "benchmark_cost": None,
            "cost_bps": self.cost_bps,
            "periods": [],
            "errors": [],
            "diagnostics": {"raw_observations": 0, "missing_or_invalid_raw": 0, "one_price": 0, "zero_volume": 0},
            "method": {
                "execution": "adjusted_open_reference_only_not_fill_simulation",
                "schedule": "weekly_close_next_session_open_to_next_weekly_entry",
                "pool": "main_board_complete_positive_20_session_amount_and_volume_top_liquidity",
                "ranking": "descending_finite_factor_with_symbol_tie_break_across_current_pool",
                "benchmark": "same_pool_equal_weight",
                "cost": "self_financing_buys_and_sells_with_drift_and_boundary_liquidation",
                "turnover": "sum_gross_traded_notional_divided_by_pretrade_equity",
                "missing_valuation": "invalidate_entire_interval_without_reselection",
                "raw_diagnostics": "pool_entry_and_exit_observations_no_fill_claim",
            },
        }
        if not self._periods:
            result["errors"] = ["no_complete_periods"]
            return result
        plans = []
        for ordinal, (signal, entry, exit_) in enumerate(self._periods, 1):
            period = {"ordinal": ordinal, "coverage": 0.0, "pool_count": 0, "errors": []}
            result["periods"].append(period)
            pool = self._pool(signal)
            period["pool_count"] = len(pool)
            if len(pool) != self.pool_size:
                period["errors"].append("insufficient_complete_liquidity_history")
                continue
            diagnostics = self._raw_diagnostics(pool, entry, exit_)
            period["diagnostics"] = diagnostics
            for key, value in diagnostics.items():
                result["diagnostics"][key] += value
            quotes = self.market["open"].iloc[[entry, exit_]].loc[:, pool].to_numpy(dtype=float)
            missing = ~np.isfinite(quotes) | (quotes <= 0)
            period["missing_valuations"] = int(missing.sum())
            if missing.any():
                period["errors"].append("missing_or_invalid_open_valuation")
            # Neither future rows nor out-of-pool columns reach factor rank().
            history = {field: self.market[field].iloc[: signal + 1].loc[:, pool].copy() for field in _BASE_FIELDS}
            try:
                values = compiled_factor.evaluate(history)
                if not isinstance(values, pd.DataFrame) or not values.index.equals(history["close"].index) or not values.columns.equals(history["close"].columns):
                    period["errors"].append("factor_result_not_aligned")
                    continue
                scores = values.iloc[-1].to_numpy(dtype=float)
            except Exception:
                # Never reflect exception text: it can contain source paths or
                # hidden market timestamps. Search/session policy lives outside.
                period["errors"].append("factor_evaluation_failed")
                continue
            finite = np.isfinite(scores)
            period["coverage"] = float(finite.mean())
            if int(finite.sum()) < self.top_k:
                period["errors"].append("insufficient_finite_factor_values")
                continue
            ranked = sorted((position for position in range(len(pool)) if finite[position]), key=lambda position: (-scores[position], pool[position]))
            selected = [pool[position] for position in ranked[: self.top_k]]
            plans.append((pool, selected, quotes))
        result["coverage"] = float(np.mean([period["coverage"] for period in result["periods"]]))
        result["errors"] = sorted({error for period in result["periods"] for error in period["errors"]})
        if result["errors"]:
            return result
        rate = self.cost_bps / 10000.0
        for label in ("strategy", "benchmark"):
            holdings: dict[str, float] = {}
            wealth, turnover, costs = 1.0, 0.0, 0.0
            for position, ((pool, selected, quotes), period) in enumerate(zip(plans, result["periods"])):
                symbols = selected if label == "strategy" else pool
                target = {symbol: 1.0 / len(symbols) for symbol in symbols}
                entry_equity, traded = _rebalance(holdings, target, rate)
                turnover += traded
                fee_fraction = 1.0 - entry_equity
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    ratios = dict(zip(pool, quotes[1] / quotes[0]))
                    gross = float(sum(target[symbol] * ratios[symbol] for symbol in symbols))
                if not np.isfinite(gross) or gross <= 0:
                    result["errors"] = ["nonfinite_portfolio_return"]
                    return result
                holdings = {symbol: target[symbol] * ratios[symbol] / gross for symbol in symbols}
                net_multiplier = entry_equity * gross
                period_turnover = traded
                if position == len(plans) - 1:
                    exit_equity, exit_traded = _rebalance(holdings, {}, rate)
                    fee_fraction += net_multiplier * (1.0 - exit_equity)
                    net_multiplier *= exit_equity
                    turnover += exit_traded
                    period_turnover += exit_traded
                next_wealth = wealth * net_multiplier
                fees = wealth * fee_fraction
                if not np.isfinite(next_wealth) or next_wealth <= 0 or not np.isfinite(fees) or not np.isfinite(costs + fees):
                    result["errors"] = ["nonfinite_portfolio_return"]
                    return result
                period[f"{label}_net"] = float(net_multiplier - 1.0)
                period[f"{label}_turnover"] = float(period_turnover)
                period[f"{label}_cost"] = float(fee_fraction)
                wealth = next_wealth
                costs += fees
            result[f"{label}_net"] = float(wealth - 1.0)
            result["turnover" if label == "strategy" else "benchmark_turnover"] = float(turnover)
            result["cost" if label == "strategy" else "benchmark_cost"] = float(costs)
        result["net_active"] = float(result["strategy_net"] - result["benchmark_net"])
        result["valid"] = True
        return result
