# interpreter.py
"""
StockFetcher-ish strategy interpreter -> produces a Python buy logic function.

Designed to plug into main.py's:
    from interpreter import build_buy_logic
    buy_logic = build_buy_logic(strategy_text)

The strategy_text is expected to look like StockFetcher filter text, e.g.

    show stocks where close is above open
    and RSI(14) crossed above 30 within the last 5 days
    and average volume(10) is above 50000

This interpreter supports a practical subset of the StockFetcher 2.0 guide:
- Base measures: open, high, low, close, price, volume
- Indicators: MA(n)/SMA(n), EMA(n), RSI(n), CRSI(n1,n2,n3), QStick(n), Average Volume(n)
- Bollinger Bands(20) upper/lower/middle (aliases: upper/lower/median)
- Actions:
    - is above / is below
    - is between A and B
    - is more than / is less than X% above/below <measure|value>
    - crossed above / crossed below (with optional "within the last N <unit>")
    - has been above/below ... for the last N <unit>
    - has been increasing/decreasing for N <unit>
    - gained/dropped more than X%/points over the last N <unit>
    - near (<=2% distance)  [StockFetcher default]
    - approaching <value|measure> from above/below
    - reached a new <period> <unit> high/low (record)
    - <measure> <period> <unit> high/low as a derived measure (e.g. close 6 month high)
- Modifiers:
    - "<k> day(s)/week(s)/month(s)/year(s) ago" offset on any measure
    - set{var, expression} where expression can use + - * / parentheses, numbers, measures, and prior vars
- Non-filter lines like draw/chart-length/add column/sort column are ignored (do not affect buy decision)

Assumptions:
- "day/week/month/year" are interpreted as trading-bar counts:
    day=1, week=5, month=21, year=252
  This is a pragmatic approximation because your bot's bars can be any timeframe.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Dict, List, Tuple, Optional, Union

import numpy as np
import talib


# -------------------------
# Utilities
# -------------------------

_UNIT_TO_BARS = {
    "day": 1, "days": 1,
    "week": 5, "weeks": 5,
    "month": 21, "months": 21,
    "year": 252, "years": 252,
    "bar": 1, "bars": 1,
}

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()

def _bars_for(n: int, unit: str) -> int:
    unit = unit.lower()
    if unit not in _UNIT_TO_BARS:
        raise ValueError(f"Unsupported time unit '{unit}'. Supported: {sorted(_UNIT_TO_BARS)}")
    return n * _UNIT_TO_BARS[unit]

def _ensure_len(arr: np.ndarray, n: int) -> np.ndarray:
    if len(arr) != n:
        raise ValueError(f"Internal error: series length mismatch {len(arr)} != {n}")
    return arr

def _rolling_max(a: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    for i in range(len(a)):
        j0 = max(0, i - window + 1)
        out[i] = np.nanmax(a[j0:i+1])
    return out

def _rolling_min(a: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    for i in range(len(a)):
        j0 = max(0, i - window + 1)
        out[i] = np.nanmin(a[j0:i+1])
    return out

def _rolling_sum(a: np.ndarray, window: int) -> np.ndarray:
    out = np.full_like(a, np.nan, dtype=float)
    for i in range(len(a)):
        j0 = max(0, i - window + 1)
        out[i] = np.nansum(a[j0:i+1])
    return out

def _shift_series(a: np.ndarray, bars: int) -> np.ndarray:
    shifted = np.full_like(a, np.nan, dtype=float)
    if bars == 0:
        return a.copy()
    if bars > 0:
        if bars < len(a):
            shifted[bars:] = a[:-bars]
        return shifted
    bars = abs(bars)
    if bars < len(a):
        shifted[:-bars] = a[bars:]
    return shifted

def _pct_dist(a: float, b: float) -> float:
    if b == 0:
        return np.inf
    return abs(a - b) / abs(b) * 100.0

def _indposition(arr: np.ndarray, lookback: int) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    n = len(arr)
    lb = max(1, int(lookback))
    for i in range(n):
        start = max(0, i - lb + 1)
        window = arr[start:i+1]
        if np.isnan(window).all() or np.isnan(arr[i]):
            continue
        valid = window[~np.isnan(window)]
        if len(valid) == 0:
            continue
        rank = np.sum(valid <= arr[i])
        out[i] = (rank / len(valid)) * 100.0
    return out

def _streaks(close: np.ndarray) -> np.ndarray:
    streak = np.zeros_like(close, dtype=float)
    for i in range(1, len(close)):
        if close[i] > close[i - 1]:
            streak[i] = streak[i - 1] + 1 if streak[i - 1] > 0 else 1
        elif close[i] < close[i - 1]:
            streak[i] = streak[i - 1] - 1 if streak[i - 1] < 0 else -1
        else:
            streak[i] = 0
    return streak


# -------------------------
# Measure parsing & evaluation
# -------------------------

@dataclass(frozen=True)
class MeasureSpec:
    raw: str
    kind: str
    params: Tuple[Union[int, float, str], ...] = ()
    offset: int = 0
    hl_lookback: Optional[int] = None
    hl_kind: Optional[str] = None  # "high" or "low"

class MeasureContext:
    def __init__(self, data: List[dict]):
        self.data = data
        self.n = len(data)
        self._cache: Dict[MeasureSpec, np.ndarray] = {}
        self.vars: Dict[str, np.ndarray] = {}

        self.open = np.array([float(b["o"]) for b in data], dtype=float)
        self.high = np.array([float(b["h"]) for b in data], dtype=float)
        self.low = np.array([float(b["l"]) for b in data], dtype=float)
        self.close = np.array([float(b["c"]) for b in data], dtype=float)
        self.volume = np.array([float(b["v"]) for b in data], dtype=float)

    def series(self, spec: MeasureSpec) -> np.ndarray:
        if spec in self._cache:
            return self._cache[spec]

        if spec.kind == "var":
            name = str(spec.params[0])
            if name not in self.vars:
                raise ValueError(f"Unknown variable '{name}'. Did you define it with set{{...}}?")
            s = self.vars[name]
            s = _ensure_len(np.asarray(s, dtype=float), self.n)
        else:
            s = self._compute_base(spec)

        if spec.hl_lookback is not None and spec.hl_kind is not None:
            if spec.hl_kind == "high":
                s = _rolling_max(s, spec.hl_lookback)
            else:
                s = _rolling_min(s, spec.hl_lookback)

        if spec.offset:
            off = spec.offset
            shifted = np.full_like(s, np.nan, dtype=float)
            if off < self.n:
                shifted[off:] = s[:-off]
            s = shifted

        s = _ensure_len(np.asarray(s, dtype=float), self.n)
        self._cache[spec] = s
        return s

    def _count_condition(self, cond_str: str, lookback: int) -> np.ndarray:
        cond_norm = _norm(cond_str)
        m = re.match(rf"(.+?)\s*(>=|<=|>|<|==|=|above|below|equal)\s*(.+)", cond_norm, flags=re.I)
        if not m:
            raise ValueError(f"Unsupported count() condition: {cond_str}")
        left_spec = parse_measure(m.group(1))
        op = m.group(2).lower()
        right_spec = parse_measure(m.group(3), allow_plain_number=True)
        left = CompareCondition._val(left_spec, self)
        right = CompareCondition._val(right_spec, self)
        mask = ~np.isnan(left) & ~np.isnan(right)
        if op in ("above", ">"):
            cond = (left >= right) & mask
        elif op in ("below", "<"):
            cond = (left <= right) & mask
        elif op in (">=",):
            cond = (left >= right) & mask
        elif op in ("<=",):
            cond = (left <= right) & mask
        else:
            cond = (left == right) & mask
        out = np.zeros(self.n, dtype=float)
        for i in range(self.n):
            start = max(0, i - lookback + 1)
            window = cond[start:i+1]
            out[i] = float(np.sum(window))
        return out

    def _compute_base(self, spec: MeasureSpec) -> np.ndarray:
        k = spec.kind
        if k in ("close", "price"):
            return self.close.copy()
        if k == "open":
            return self.open.copy()
        if k == "high":
            return self.high.copy()
        if k == "low":
            return self.low.copy()
        if k == "volume":
            return self.volume.copy()

        if k in ("ma", "sma"):
            (period,) = spec.params
            return talib.SMA(self.close, timeperiod=int(period))
        if k == "ema":
            (period,) = spec.params
            return talib.EMA(self.close, timeperiod=int(period))
        if k == "round":
            expr_str, decimals = spec.params
            val = eval_expr_to_series(expr_str, self)
            return np.round(val, int(decimals))
        if k == "indposition":
            expr_str, lookback = spec.params
            val = eval_expr_to_series(expr_str, self)
            return _indposition(val, int(lookback))
        if k == "sar":
            accel, maximum = spec.params
            return talib.SAR(self.high, self.low, acceleration=float(accel), maximum=float(maximum))
        if k in ("macd_fast", "macd_signal", "macd_hist"):
            fast, slow, signal = spec.params
            macd_line, macd_signal, macd_hist = talib.MACD(self.close, fastperiod=int(fast), slowperiod=int(slow), signalperiod=int(signal))
            if k == "macd_signal":
                return macd_signal
            if k == "macd_hist":
                return macd_hist
            return macd_line
        if k in ("aroon_up", "aroon_down"):
            (period,) = spec.params
            down, up = talib.AROON(self.high, self.low, timeperiod=int(period))
            return up if k == "aroon_up" else down
        if k == "aroon_osc":
            (period,) = spec.params
            return talib.AROONOSC(self.high, self.low, timeperiod=int(period))
        if k == "slope_close":
            (period,) = spec.params
            return talib.LINEARREG_SLOPE(self.close, timeperiod=int(period))
        if k == "fast_stoch_k":
            (period,) = spec.params
            kf, _ = talib.STOCHF(self.high, self.low, self.close, fastk_period=int(period), fastd_period=3, fastd_matype=0)
            return kf
        if k == "slow_stoch_k":
            (period,) = spec.params
            kslow, _ = talib.STOCH(self.high, self.low, self.close, fastk_period=int(period), slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0)
            return kslow
        if k == "slow_stoch_d":
            (period,) = spec.params
            _, dslow = talib.STOCH(self.high, self.low, self.close, fastk_period=int(period), slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0)
            return dslow
        if k == "atr":
            (period,) = spec.params
            return talib.ATR(self.high, self.low, self.close, timeperiod=int(period))
        if k == "momentum":
            (period,) = spec.params
            return talib.MOM(self.close, timeperiod=int(period))
        if k == "williams_r":
            (period,) = spec.params
            return talib.WILLR(self.high, self.low, self.close, timeperiod=int(period))
        if k == "accdist":
            return talib.AD(self.high, self.low, self.close, self.volume)
        if k == "count":
            cond_str, lookback = spec.params
            return self._count_condition(cond_str, int(lookback))
        if k == "days":
            cond_str, lookback = spec.params
            return self._count_condition(cond_str, int(lookback))
        if k == "rsi":
            (period,) = spec.params
            return talib.RSI(self.close, timeperiod=int(period))
        if k == "crsi":
            rsi_period, streak_period, pr_period = spec.params
            rsi_price = talib.RSI(self.close, timeperiod=int(rsi_period))
            streak = _streaks(self.close)
            rsi_streak = talib.RSI(streak, timeperiod=int(streak_period))
            roc1 = np.full(self.n, np.nan, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                roc1[1:] = ((self.close[1:] - self.close[:-1]) / self.close[:-1]) * 100.0
            pr = _indposition(roc1, int(pr_period))
            return (rsi_price + rsi_streak + pr) / 3.0
        if k == "avg_volume":
            (period,) = spec.params
            return talib.SMA(self.volume, timeperiod=int(period))
        if k == "avg_volume_alias":
            return talib.SMA(self.volume, timeperiod=5)
        if k == "qstick":
            (period,) = spec.params
            diff = self.close - self.open
            return talib.SMA(diff, timeperiod=int(period))
        if k == "shares_outstanding":
            return np.full(self.n, np.nan, dtype=float)
        if k == "vwap":
            typical = (self.high + self.low + self.close) / 3.0
            vol_cum = np.cumsum(self.volume)
            pv_cum = np.cumsum(typical * self.volume)
            with np.errstate(divide="ignore", invalid="ignore"):
                return pv_cum / vol_cum
        if k == "expr":
            (expr,) = spec.params
            return eval_expr_to_series(str(expr), self)

        if k.startswith("bb_"):
            (period,) = spec.params
            upper, middle, lower = talib.BBANDS(
                self.close,
                timeperiod=int(period),
                nbdevup=2,
                nbdevdn=2,
                matype=0
            )
            if k == "bb_upper":
                return upper
            if k in ("bb_middle", "bb_median"):
                return middle
            if k == "bb_lower":
                return lower
        if k == "adx":
            (period,) = spec.params
            return talib.ADX(self.high, self.low, self.close, timeperiod=int(period))
        if k.startswith("accel_"):
            (period,) = spec.params
            upper, middle, lower = talib.ACCBANDS(self.high, self.low, self.close, timeperiod=int(period))
            if k == "accel_upper":
                return upper
            if k == "accel_middle":
                return middle
            if k == "accel_lower":
                return lower
        if k == "plus_di":
            (period,) = spec.params
            return talib.PLUS_DI(self.high, self.low, self.close, timeperiod=int(period))
        if k == "minus_di":
            (period,) = spec.params
            return talib.MINUS_DI(self.high, self.low, self.close, timeperiod=int(period))
        if k == "cdl_shooting_star":
            return talib.CDLSHOOTINGSTAR(self.open, self.high, self.low, self.close)
        if k == "cdl_engulfing":
            return talib.CDLENGULFING(self.open, self.high, self.low, self.close)
        if k == "apo":
            fast, slow = spec.params
            return talib.APO(self.close, fastperiod=int(fast), slowperiod=int(slow), matype=0)
        if k == "avo":
            fast, slow = spec.params
            return talib.APO(self.volume, fastperiod=int(fast), slowperiod=int(slow), matype=0)
        if k == "cci":
            (period,) = spec.params
            return talib.CCI(self.high, self.low, self.close, timeperiod=int(period))
        if k == "day_change":
            out = np.full(self.n, np.nan, dtype=float)
            out[1:] = self.close[1:] - self.close[:-1]
            return out
        if k == "abs_day_change":
            out = np.full(self.n, np.nan, dtype=float)
            out[1:] = np.abs(self.close[1:] - self.close[:-1])
            return out
        if k == "day_range":
            return self.high - self.low
        if k == "avg_day_range":
            (period,) = spec.params
            return talib.SMA(self.high - self.low, timeperiod=int(period))
        if k == "day_position":
            rng = self.high - self.low
            out = np.full(self.n, np.nan, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = ((self.close - self.low) / rng) * 100.0
            out[np.isinf(out)] = np.nan
            return out
        if k == "stddev":
            (period,) = spec.params
            return talib.STDDEV(self.close, timeperiod=int(period), nbdev=1)
        if k == "dpo":
            (period,) = spec.params
            p = int(period)
            sma = talib.SMA(self.close, timeperiod=p)
            shift = int(p / 2 + 1)
            return self.close - _shift_series(sma, shift)
        if k == "ersi":
            (period,) = spec.params
            r = talib.RSI(self.close, timeperiod=int(period))
            return talib.EMA(r, timeperiod=max(2, int(period // 2)))
        if k == "eco":
            (period,) = spec.params
            body = self.close - self.open
            return talib.EMA(body, timeperiod=int(period))
        if k == "inertia":
            (period,) = spec.params
            return talib.LINEARREG(self.close, timeperiod=int(period))
        if k == "kst":
            p1, p2, p3, p4 = spec.params
            r1 = talib.ROC(self.close, timeperiod=int(p1))
            r2 = talib.ROC(self.close, timeperiod=int(p2))
            r3 = talib.ROC(self.close, timeperiod=int(p3))
            r4 = talib.ROC(self.close, timeperiod=int(p4))
            return (r1 * 1.0) + (r2 * 2.0) + (r3 * 3.0) + (r4 * 4.0)
        if k in ("donchian_upper", "donchian_lower", "donchian_middle"):
            (period,) = spec.params
            up = _rolling_max(self.high, int(period))
            lo = _rolling_min(self.low, int(period))
            if k == "donchian_upper":
                return up
            if k == "donchian_lower":
                return lo
            return (up + lo) / 2.0
        if k == "emv":
            (period,) = spec.params
            mid_move = ((self.high + self.low) / 2.0) - ((np.roll(self.high, 1) + np.roll(self.low, 1)) / 2.0)
            box_ratio = np.full(self.n, np.nan, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                box_ratio = (self.volume / 1_000_000.0) / np.maximum(self.high - self.low, 1e-12)
            emv_raw = np.full(self.n, np.nan, dtype=float)
            emv_raw[1:] = mid_move[1:] / box_ratio[1:]
            return talib.SMA(emv_raw, timeperiod=int(period))
        if k == "force_index":
            (period,) = spec.params
            diff = np.full(self.n, np.nan, dtype=float)
            diff[1:] = self.close[1:] - self.close[:-1]
            raw = diff * self.volume
            return talib.EMA(raw, timeperiod=int(period))
        if k == "historical_volatility":
            (period,) = spec.params
            lr = np.full(self.n, np.nan, dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                lr[1:] = np.log(self.close[1:] / self.close[:-1])
            st = talib.STDDEV(lr, timeperiod=int(period), nbdev=1)
            return st * np.sqrt(252.0) * 100.0
        if k in ("keltner_upper", "keltner_middle", "keltner_lower"):
            period, mult = spec.params
            mid = talib.EMA(self.close, timeperiod=int(period))
            atr = talib.ATR(self.high, self.low, self.close, timeperiod=int(period))
            if k == "keltner_middle":
                return mid
            if k == "keltner_upper":
                return mid + float(mult) * atr
            return mid - float(mult) * atr
        if k == "mass_index":
            ema_period, sum_period = spec.params
            hl = self.high - self.low
            e1 = talib.EMA(hl, timeperiod=int(ema_period))
            e2 = talib.EMA(e1, timeperiod=int(ema_period))
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = e1 / e2
            return _rolling_sum(ratio, int(sum_period))
        if k == "mfi":
            (period,) = spec.params
            return talib.MFI(self.high, self.low, self.close, self.volume, timeperiod=int(period))
        if k == "vwma":
            (period,) = spec.params
            p = int(period)
            num = _rolling_sum(self.close * self.volume, p)
            den = _rolling_sum(self.volume, p)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = num / den
            out[np.isinf(out)] = np.nan
            return out
        if k in ("envelope_upper", "envelope_lower"):
            period, pct = spec.params
            base = talib.SMA(self.close, timeperiod=int(period))
            mul = float(pct) / 100.0
            return base * (1.0 + mul) if k == "envelope_upper" else base * (1.0 - mul)
        if k == "nvi":
            out = np.full(self.n, np.nan, dtype=float)
            out[0] = 1000.0
            for i in range(1, self.n):
                prev = out[i - 1]
                if np.isnan(prev):
                    prev = 1000.0
                if self.volume[i] < self.volume[i - 1] and self.close[i - 1] != 0:
                    out[i] = prev * (1.0 + ((self.close[i] - self.close[i - 1]) / self.close[i - 1]))
                else:
                    out[i] = prev
            return out
        if k == "pvi":
            out = np.full(self.n, np.nan, dtype=float)
            out[0] = 1000.0
            for i in range(1, self.n):
                prev = out[i - 1]
                if np.isnan(prev):
                    prev = 1000.0
                if self.volume[i] > self.volume[i - 1] and self.close[i - 1] != 0:
                    out[i] = prev * (1.0 + ((self.close[i] - self.close[i - 1]) / self.close[i - 1]))
                else:
                    out[i] = prev
            return out
        if k == "obv":
            return talib.OBV(self.close, self.volume)
        if k == "pvt":
            out = np.full(self.n, np.nan, dtype=float)
            out[0] = 0.0
            for i in range(1, self.n):
                prev = out[i - 1]
                if np.isnan(prev):
                    prev = 0.0
                if self.close[i - 1] == 0:
                    out[i] = prev
                else:
                    out[i] = prev + self.volume[i] * ((self.close[i] - self.close[i - 1]) / self.close[i - 1])
            return out
        if k in ("projection_upper", "projection_lower", "projection_osc"):
            (period,) = spec.params
            p = int(period)
            reg = talib.LINEARREG(self.close, timeperiod=p)
            std = talib.STDDEV(self.close, timeperiod=p, nbdev=1)
            up = reg + 2.0 * std
            lo = reg - 2.0 * std
            if k == "projection_upper":
                return up
            if k == "projection_lower":
                return lo
            with np.errstate(divide="ignore", invalid="ignore"):
                out = ((self.close - lo) / (up - lo)) * 100.0
            out[np.isinf(out)] = np.nan
            return out
        if k == "linreg":
            (period,) = spec.params
            return talib.LINEARREG(self.close, timeperiod=int(period))
        if k in ("linreg_channel_upper", "linreg_channel_lower"):
            (period,) = spec.params
            reg = talib.LINEARREG(self.close, timeperiod=int(period))
            std = talib.STDDEV(self.close, timeperiod=int(period), nbdev=1)
            if k == "linreg_channel_upper":
                return reg + 2.0 * std
            return reg - 2.0 * std
        if k == "pivot":
            return (self.high + self.low + self.close) / 3.0
        if k == "rvi":
            (period,) = spec.params
            chg = np.full(self.n, np.nan, dtype=float)
            chg[1:] = self.close[1:] - self.close[:-1]
            up = np.where(chg > 0, chg, 0.0)
            dn = np.where(chg < 0, -chg, 0.0)
            up_std = talib.STDDEV(up, timeperiod=int(period), nbdev=1)
            dn_std = talib.STDDEV(dn, timeperiod=int(period), nbdev=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = 100.0 * up_std / (up_std + dn_std)
            out[np.isinf(out)] = np.nan
            return out
        if k == "stochrsi":
            (period,) = spec.params
            kf, _ = talib.STOCHRSI(self.close, timeperiod=int(period), fastk_period=5, fastd_period=3, fastd_matype=0)
            return kf
        if k == "smi":
            period, smooth = spec.params
            hh = _rolling_max(self.high, int(period))
            ll = _rolling_min(self.low, int(period))
            m = (hh + ll) / 2.0
            d = self.close - m
            hlr = (hh - ll) / 2.0
            ds = talib.EMA(talib.EMA(d, timeperiod=int(smooth)), timeperiod=int(smooth))
            hs = talib.EMA(talib.EMA(hlr, timeperiod=int(smooth)), timeperiod=int(smooth))
            with np.errstate(divide="ignore", invalid="ignore"):
                out = 100.0 * (ds / hs)
            out[np.isinf(out)] = np.nan
            return out
        if k == "t3":
            (period,) = spec.params
            return talib.T3(self.close, timeperiod=int(period), vfactor=0.7)
        if k == "trix":
            (period,) = spec.params
            return talib.TRIX(self.close, timeperiod=int(period))
        if k == "tsi":
            long_p, short_p = spec.params
            mom = np.full(self.n, np.nan, dtype=float)
            mom[1:] = self.close[1:] - self.close[:-1]
            ema1 = talib.EMA(mom, timeperiod=int(short_p))
            ema2 = talib.EMA(ema1, timeperiod=int(long_p))
            aema1 = talib.EMA(np.abs(mom), timeperiod=int(short_p))
            aema2 = talib.EMA(aema1, timeperiod=int(long_p))
            with np.errstate(divide="ignore", invalid="ignore"):
                out = 100.0 * (ema2 / aema2)
            out[np.isinf(out)] = np.nan
            return out
        if k == "ultosc":
            return talib.ULTOSC(self.high, self.low, self.close, timeperiod1=7, timeperiod2=14, timeperiod3=28)
        if k == "vol_roc":
            (period,) = spec.params
            return talib.ROC(self.volume, timeperiod=int(period))
        if k == "smoothed_roc":
            period, smooth = spec.params
            roc = talib.ROC(self.close, timeperiod=int(period))
            return talib.EMA(roc, timeperiod=int(smooth))
        if k == "tdrei":
            (period,) = spec.params
            # Practical approximation: TDREI is momentum-like; use CMO core as proxy.
            return talib.CMO(self.close, timeperiod=int(period))
        if k == "double_stoch":
            (period,) = spec.params
            k1, _ = talib.STOCH(self.high, self.low, self.close, fastk_period=int(period), slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0)
            hh = _rolling_max(k1, int(period))
            ll = _rolling_min(k1, int(period))
            with np.errstate(divide="ignore", invalid="ignore"):
                out = 100.0 * ((k1 - ll) / (hh - ll))
            out[np.isinf(out)] = np.nan
            return out
        if k in ("tri_upper_asc", "tri_lower_asc", "tri_upper_desc", "tri_lower_desc", "tri_upper_sym", "tri_lower_sym"):
            (period,) = spec.params
            p = max(10, int(period))
            x = np.arange(p, dtype=float)
            up = np.full(self.n, np.nan, dtype=float)
            lo = np.full(self.n, np.nan, dtype=float)
            for i in range(p - 1, self.n):
                hs = self.high[i - p + 1 : i + 1]
                ls = self.low[i - p + 1 : i + 1]
                if np.isnan(hs).any() or np.isnan(ls).any():
                    continue
                if k in ("tri_upper_asc", "tri_lower_asc"):
                    top = np.nanpercentile(hs, 90)
                    slope_l = np.polyfit(x, ls, 1)[0]
                    base_l = np.nanmean(ls) - slope_l * (p / 2.0)
                    up[i] = top
                    lo[i] = base_l + slope_l * (p - 1)
                elif k in ("tri_upper_desc", "tri_lower_desc"):
                    bot = np.nanpercentile(ls, 10)
                    slope_h = np.polyfit(x, hs, 1)[0]
                    base_h = np.nanmean(hs) - slope_h * (p / 2.0)
                    up[i] = base_h + slope_h * (p - 1)
                    lo[i] = bot
                else:
                    slope_h = np.polyfit(x, hs, 1)[0]
                    slope_l = np.polyfit(x, ls, 1)[0]
                    base_h = np.nanmean(hs) - slope_h * (p / 2.0)
                    base_l = np.nanmean(ls) - slope_l * (p / 2.0)
                    up[i] = base_h + slope_h * (p - 1)
                    lo[i] = base_l + slope_l * (p - 1)
            if k in ("tri_upper_asc", "tri_upper_desc", "tri_upper_sym"):
                return up
            return lo
        if k == "boll_osc":
            (period,) = spec.params
            upper, middle, lower = talib.BBANDS(self.close, timeperiod=int(period), nbdevup=2, nbdevdn=2, matype=0)
            return self.close - middle
        if k == "boll_pctb":
            (period,) = spec.params
            upper, _, lower = talib.BBANDS(self.close, timeperiod=int(period), nbdevup=2, nbdevdn=2, matype=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = 100.0 * ((self.close - lower) / (upper - lower))
            out[np.isinf(out)] = np.nan
            return out
        if k == "boll_width":
            (period,) = spec.params
            upper, middle, lower = talib.BBANDS(self.close, timeperiod=int(period), nbdevup=2, nbdevdn=2, matype=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = 100.0 * ((upper - lower) / middle)
            out[np.isinf(out)] = np.nan
            return out
        if k == "cmo":
            (period,) = spec.params
            return talib.CMO(self.close, timeperiod=int(period))
        if k == "cog":
            (period,) = spec.params
            p = int(period)
            out = np.full(self.n, np.nan, dtype=float)
            for i in range(p - 1, self.n):
                window = self.close[i - p + 1 : i + 1]
                den = np.nansum(window)
                if den == 0 or np.isnan(den):
                    continue
                num = 0.0
                for j in range(p):
                    num += (j + 1) * window[p - 1 - j]
                out[i] = -num / den
            return out
        if k == "intraday_intensity":
            num = (2.0 * self.close) - self.high - self.low
            den = np.maximum(self.high - self.low, 1e-12)
            return (num / den) * self.volume
        if k == "imi":
            (period,) = spec.params
            up = np.where(self.close > self.open, self.close - self.open, 0.0)
            dn = np.where(self.close < self.open, self.open - self.close, 0.0)
            up_s = _rolling_sum(up, int(period))
            dn_s = _rolling_sum(dn, int(period))
            with np.errstate(divide="ignore", invalid="ignore"):
                out = 100.0 * up_s / (up_s + dn_s)
            out[np.isinf(out)] = np.nan
            return out
        if k == "ift":
            (period,) = spec.params
            rsi = talib.RSI(self.close, timeperiod=int(period))
            x = 0.1 * (rsi - 50.0)
            with np.errstate(over="ignore", invalid="ignore"):
                e2x = np.exp(2.0 * x)
                out = (e2x - 1.0) / (e2x + 1.0)
            return out
        if k == "close_open_gap":
            out = np.full(self.n, np.nan, dtype=float)
            out[1:] = self.open[1:] - self.close[:-1]
            return out
        if k == "ind":
            expr, _symbol = spec.params
            # StockFetcher IND compares a measure against another symbol.
            # In single-symbol bot mode, evaluate the same expression locally.
            return eval_expr_to_series(str(expr), self)
        if k == "comp_rel_strength":
            (period,) = spec.params
            base = talib.SMA(self.close, timeperiod=int(period))
            with np.errstate(divide="ignore", invalid="ignore"):
                out = self.close / base
            out[np.isinf(out)] = np.nan
            return out
        if k == "fibo_retrace":
            level, lookback = spec.params
            hh = _rolling_max(self.high, int(lookback))
            ll = _rolling_min(self.low, int(lookback))
            return hh - (float(level) * (hh - ll))
        if k == "slope_expr":
            expr, period = spec.params
            ser = eval_expr_to_series(str(expr), self)
            return talib.LINEARREG_SLOPE(ser, timeperiod=int(period))
        if k == "cma":
            expr, period = spec.params
            ser = eval_expr_to_series(str(expr), self)
            return talib.SMA(ser, timeperiod=int(period))
        if k == "cema":
            expr, period = spec.params
            ser = eval_expr_to_series(str(expr), self)
            return talib.EMA(ser, timeperiod=int(period))
        if k == "sum":
            expr, period = spec.params
            ser = eval_expr_to_series(str(expr), self)
            return _rolling_sum(ser, int(period))
        if k == "abs":
            (expr,) = spec.params
            ser = eval_expr_to_series(str(expr), self)
            return np.abs(ser)
        if k == "log":
            (expr,) = spec.params
            ser = eval_expr_to_series(str(expr), self)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.log(ser)
            out[np.isinf(out)] = np.nan
            return out
        if k == "sign":
            (expr,) = spec.params
            ser = eval_expr_to_series(str(expr), self)
            return np.sign(ser)
        if k == "min_expr":
            left_expr, right_expr = spec.params
            return np.minimum(eval_expr_to_series(str(left_expr), self), eval_expr_to_series(str(right_expr), self))
        if k == "max_expr":
            left_expr, right_expr = spec.params
            return np.maximum(eval_expr_to_series(str(left_expr), self), eval_expr_to_series(str(right_expr), self))
        if k == "chandelier_exit":
            period, mult = spec.params
            hh = _rolling_max(self.high, int(period))
            atr = talib.ATR(self.high, self.low, self.close, timeperiod=int(period))
            return hh - (float(mult) * atr)
        if k == "chaikin_money_flow":
            (period,) = spec.params
            mfm = np.full(self.n, np.nan, dtype=float)
            den = np.maximum(self.high - self.low, 1e-12)
            mfm = ((self.close - self.low) - (self.high - self.close)) / den
            mfv = mfm * self.volume
            num = _rolling_sum(mfv, int(period))
            vol = _rolling_sum(self.volume, int(period))
            with np.errstate(divide="ignore", invalid="ignore"):
                out = num / vol
            out[np.isinf(out)] = np.nan
            return out
        if k == "chaikin_volatility":
            period, roc_period = spec.params
            hl_ema = talib.EMA(self.high - self.low, timeperiod=int(period))
            out = np.full(self.n, np.nan, dtype=float)
            rp = int(roc_period)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[rp:] = ((hl_ema[rp:] - hl_ema[:-rp]) / hl_ema[:-rp]) * 100.0
            return out
        if k == "ppo":
            fast, slow = spec.params
            return talib.PPO(self.close, fastperiod=int(fast), slowperiod=int(slow), matype=0)
        if k == "pvo":
            fast, slow = spec.params
            return talib.PPO(self.volume, fastperiod=int(fast), slowperiod=int(slow), matype=0)
        if k in ("vwmacd_fast", "vwmacd_signal", "vwmacd_hist"):
            fast, slow, signal = spec.params
            macd_line, macd_signal, macd_hist = talib.MACD(self.volume, fastperiod=int(fast), slowperiod=int(slow), signalperiod=int(signal))
            if k == "vwmacd_signal":
                return macd_signal
            if k == "vwmacd_hist":
                return macd_hist
            return macd_line

        raise ValueError(f"Unsupported measure kind: {k} (from '{spec.raw}')")

_RE_INT = r"(?:\d+)"
_RE_NUM = r"[+-]?(?:(?:\d+\.\d+)|(?:\d+)|(?:\.\d+))"

def parse_measure(text: str, allow_plain_number: bool = False) -> Union[MeasureSpec, float]:
    t = _norm(text)
    if t.startswith("the "):
        t = t[4:].strip()

    index_offset = 0
    m_idx = re.fullmatch(rf"(.+?)\s*\[\s*({_RE_INT})\s*\]", t)
    if m_idx:
        t = _norm(m_idx.group(1))
        index_offset = int(m_idx.group(2))

    if allow_plain_number and re.fullmatch(_RE_NUM, t):
        return float(t)

    offset = 0
    m = re.search(rf"\b({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)\s+ago\b", t)
    if m:
        offset = _bars_for(int(m.group(1)), m.group(2))
        t = _norm(re.sub(rf"\b{m.group(1)}\s+{m.group(2)}\s+ago\b", "", t))
    offset += index_offset

    hl_lookback = None
    hl_kind = None
    m2 = re.search(rf"\b({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)\s+(high|low)\b", t)
    if m2:
        hl_lookback = _bars_for(int(m2.group(1)), m2.group(2))
        hl_kind = m2.group(3)
        t = _norm(re.sub(rf"\b{m2.group(1)}\s+{m2.group(2)}\s+{m2.group(3)}\b", "", t))

    base_map = {
        "close": "close",
        "price": "price",
        "open": "open",
        "high": "high",
        "low": "low",
        "volume": "volume",
        "vwap": "vwap",
        "shares outstanding": "shares_outstanding",
        "avg vol": "avg_volume_alias",
    }
    if t in base_map:
        return MeasureSpec(raw=text, kind=base_map[t], offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:ma|moving average|sma)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="ma", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:ema|exponential moving average)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="ema", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"round\s*\(\s*(.+?)\s*,\s*({_RE_INT})\s*\)",
        t,
        flags=re.I,
    )
    if m:
        expr_str = m.group(1)
        decimals = int(m.group(2))
        return MeasureSpec(raw=text, kind="round", params=(expr_str, decimals), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"indposition\s*\(\s*(.+?)\s*,\s*({_RE_INT})\s*\)",
        t,
        flags=re.I,
    )
    if m:
        expr_str = m.group(1)
        lookback = int(m.group(2))
        return MeasureSpec(raw=text, kind="indposition", params=(expr_str, lookback), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"(?:parabolic\s+sar|sar)\s*\(\s*({_RE_NUM})\s*,\s*({_RE_NUM})\s*\)",
        t,
        flags=re.I,
    )
    if m:
        accel = float(m.group(1))
        maximum = float(m.group(2))
        return MeasureSpec(raw=text, kind="sar", params=(accel, maximum), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"count\s*\(\s*(.+?)\s*,\s*({_RE_INT})\s*\)",
        t,
        flags=re.I,
    )
    if m:
        cond_str = m.group(1).strip()
        lookback = int(m.group(2))
        return MeasureSpec(raw=text, kind="count", params=(cond_str, lookback), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"days\s*\(\s*(.+?)\s*,\s*({_RE_INT})\s*\)",
        t,
        flags=re.I,
    )
    if m:
        cond_str = m.group(1).strip()
        lookback = int(m.group(2))
        return MeasureSpec(raw=text, kind="days", params=(cond_str, lookback), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"macd\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)\s*(fast\s+line|slow\s+line|signal\s+line|histogram|hist)?",
        t,
        flags=re.I,
    )
    if m:
        fast = int(m.group(1))
        slow = int(m.group(2))
        signal = int(m.group(3)) if m.group(3) else 9
        suffix = (m.group(4) or "").lower()
        if suffix.startswith("slow") or suffix.startswith("signal"):
            kind = "macd_signal"
        elif suffix.startswith("hist"):
            kind = "macd_hist"
        else:
            kind = "macd_fast"
        return MeasureSpec(raw=text, kind=kind, params=(fast, slow, signal), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"macd\s+diff\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)",
        t,
        flags=re.I,
    )
    if m:
        fast = int(m.group(1))
        slow = int(m.group(2))
        signal = int(m.group(3)) if m.group(3) else 9
        return MeasureSpec(raw=text, kind="macd_hist", params=(fast, slow, signal), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:rsi|relative strength indicator)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="rsi", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:crsi|connors\s+rsi)\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        rsi_period = int(m.group(1))
        streak_period = int(m.group(2))
        pr_period = int(m.group(3))
        return MeasureSpec(raw=text, kind="crsi", params=(rsi_period, streak_period, pr_period), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"adx\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="adx", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:apo|absolute\s+price\s+oscillator)\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="apo", params=(int(m.group(1)), int(m.group(2))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:avo|absolute\s+volume\s+oscillator)\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="avo", params=(int(m.group(1)), int(m.group(2))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:cci|commodity\s+channel\s+index)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="cci", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if t in ("day change", "daily change"):
        return MeasureSpec(raw=text, kind="day_change", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    if t in ("absolute day change", "abs day change"):
        return MeasureSpec(raw=text, kind="abs_day_change", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    if t in ("day range", "day point range"):
        return MeasureSpec(raw=text, kind="day_range", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    if t in ("day position",):
        return MeasureSpec(raw=text, kind="day_position", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:average\s+day\s+range|avg\s+day\s+range)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="avg_day_range", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:standard\s+deviation|stddev)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="stddev", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:dpo|detrended\s+price\s+oscillator)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="dpo", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:ersi)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="ersi", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:ergodic\s+candlestick\s+oscillator|eco)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="eco", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:inertia)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="inertia", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:comparative\s+relative\s+strength)\s*(?:\(\s*({_RE_INT})\s*\))?", t)
    if m:
        period = int(m.group(1)) if m.group(1) else 55
        return MeasureSpec(raw=text, kind="comp_rel_strength", params=(period,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:fibonacci\s+retracement\s+lines?)\s*(?:\(\s*({_RE_NUM})\s*(?:,\s*({_RE_INT}))?\s*\))?", t)
    if m:
        level = float(m.group(1)) if m.group(1) else 0.618
        lookback = int(m.group(2)) if m.group(2) else 55
        return MeasureSpec(raw=text, kind="fibo_retrace", params=(level, lookback), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:kst)\s*(?:\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*,\s*({_RE_INT})\s*,\s*({_RE_INT})\s*\))?", t)
    if m:
        p1 = int(m.group(1)) if m.group(1) else 10
        p2 = int(m.group(2)) if m.group(2) else 15
        p3 = int(m.group(3)) if m.group(3) else 20
        p4 = int(m.group(4)) if m.group(4) else 30
        return MeasureSpec(raw=text, kind="kst", params=(p1, p2, p3, p4), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower|middle)\s+donchian\s+channel(?:s)?\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        kind = {"upper": "donchian_upper", "lower": "donchian_lower", "middle": "donchian_middle"}[m.group(1)]
        return MeasureSpec(raw=text, kind=kind, params=(int(m.group(2)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:emv|ease\s+of\s+movement)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="emv", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:force\s+index)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="force_index", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    if t == "force index":
        return MeasureSpec(raw=text, kind="force_index", params=(1,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:historical\s+volatility)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="historical_volatility", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower|middle)\s+keltner\s+channel(?:s)?\s*\(\s*({_RE_INT})\s*(?:,\s*({_RE_NUM}))?\s*\)", t)
    if m:
        kind = {"upper": "keltner_upper", "lower": "keltner_lower", "middle": "keltner_middle"}[m.group(1)]
        period = int(m.group(2))
        mult = float(m.group(3)) if m.group(3) else 2.0
        return MeasureSpec(raw=text, kind=kind, params=(period, mult), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:mass\s+index)\s*(?:\(\s*({_RE_INT})(?:\s*,\s*({_RE_INT}))?\s*\))?", t)
    if m:
        ema_p = int(m.group(1)) if m.group(1) else 9
        sum_p = int(m.group(2)) if m.group(2) else 25
        return MeasureSpec(raw=text, kind="mass_index", params=(ema_p, sum_p), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:money\s+flow\s+index|mfi)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="mfi", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:moving\s+average|ma)\s*\(\s*({_RE_INT})\s*\)\s+displaced\s+by\s+({_RE_INT})\s+(?:day|days|bar|bars)", t)
    if m:
        period = int(m.group(1))
        disp = int(m.group(2))
        return MeasureSpec(raw=text, kind="ma", params=(period,), offset=offset + disp, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:vwma|volume\s+weighted\s+moving\s+average)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="vwma", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower)\s+moving\s+average\s+envelope(?:s)?\s*\(\s*({_RE_INT})\s*,\s*({_RE_NUM})\s*%?\s*\)", t)
    if m:
        kind = "envelope_upper" if m.group(1) == "upper" else "envelope_lower"
        return MeasureSpec(raw=text, kind=kind, params=(int(m.group(2)), float(m.group(3))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if t in ("negative volume index", "nvi"):
        return MeasureSpec(raw=text, kind="nvi", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    if t in ("positive volume index", "pvi"):
        return MeasureSpec(raw=text, kind="pvi", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    if t in ("on balance volume", "obv"):
        return MeasureSpec(raw=text, kind="obv", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    m = re.fullmatch(rf"(?:on\s+balance\s+volume|obv)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        # StockFetcher users often write OBV(n); OBV itself is cumulative, so the
        # parameter is accepted for compatibility and ignored in evaluation.
        return MeasureSpec(raw=text, kind="obv", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    if t in ("price and volume trend", "pvt"):
        return MeasureSpec(raw=text, kind="pvt", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower)\s+projection\s+band(?:s)?\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        kind = "projection_upper" if m.group(1) == "upper" else "projection_lower"
        return MeasureSpec(raw=text, kind=kind, params=(int(m.group(2)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
    m = re.fullmatch(rf"(?:projection\s+oscillator)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="projection_osc", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:linear\s+regression\s+indicator|linear\s+regression)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="linreg", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:linear\s+regression\s+slope)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="slope_close", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower)\s+linear\s+regression\s+channel(?:s)?\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        kind = "linreg_channel_upper" if m.group(1) == "upper" else "linreg_channel_lower"
        return MeasureSpec(raw=text, kind=kind, params=(int(m.group(2)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if t in ("pivot points", "pivot point", "pivot"):
        return MeasureSpec(raw=text, kind="pivot", params=(), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:rvi|relative\s+volatility\s+index)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="rvi", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:stochrsi)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="stochrsi", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:smi|stochastic\s+momentum\s+index)\s*\(\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        period = int(m.group(1))
        smooth = int(m.group(2)) if m.group(2) else 3
        return MeasureSpec(raw=text, kind="smi", params=(period, smooth), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:t3|t3\s+moving\s+average)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="t3", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:trix|trix\s+oscillator)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="trix", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:tsi|true\s+strength\s+index)\s*\(\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        long_p = int(m.group(1))
        short_p = int(m.group(2)) if m.group(2) else 13
        return MeasureSpec(raw=text, kind="tsi", params=(long_p, short_p), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if t in ("ultimate oscillator", "ultosc"):
        return MeasureSpec(raw=text, kind="ultosc", offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:volume\s+rate\s+of\s+change|vol(?:ume)?\s+roc)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="vol_roc", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:smoothed\s+rate\s+of\s+change)\s*\(\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        period = int(m.group(1))
        smooth = int(m.group(2)) if m.group(2) else 3
        return MeasureSpec(raw=text, kind="smoothed_roc", params=(period, smooth), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:tdrei|td\s+range\s+expansion\s+index)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="tdrei", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:stochastics,\s*double|double\s+stochastics?)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="double_stoch", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower)\s+(ascending|descending|symmetric)\s+triangle\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        side = m.group(1).lower()
        typ = m.group(2).lower()
        kind_map = {
            ("upper", "ascending"): "tri_upper_asc",
            ("lower", "ascending"): "tri_lower_asc",
            ("upper", "descending"): "tri_upper_desc",
            ("lower", "descending"): "tri_lower_desc",
            ("upper", "symmetric"): "tri_upper_sym",
            ("lower", "symmetric"): "tri_lower_sym",
        }
        return MeasureSpec(raw=text, kind=kind_map[(side, typ)], params=(int(m.group(3)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:bollinger\s+oscillator)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="boll_osc", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:bollinger\s*%b)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="boll_pctb", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:bollinger\s+width)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="boll_width", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:cmo|chande\s+momentum\s+oscillator)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="cmo", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:center\s+of\s+gravity|cog)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="cog", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:intraday\s+intensity)\b", t)
    if m:
        return MeasureSpec(raw=text, kind="intraday_intensity", params=(), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:imi|intraday\s+momentum\s+index)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="imi", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:inverse\s+fisher\s+transform|ift)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="ift", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if t in ("close-to-open gap", "close to open gap"):
        return MeasureSpec(raw=text, kind="close_open_gap", params=(), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:ind|single\s+symbol\s+indicator\s+comparison)\s*\(\s*(.+?)\s*,\s*([A-Za-z][\w./-]*)\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="ind", params=(m.group(1).strip(), m.group(2).strip()), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:slope\s+of)\s+(.+?)\s*(?:\(\s*({_RE_INT})\s*\)|over\s+({_RE_INT})\s+(?:day|days|bar|bars))?$", t)
    if m:
        expr = m.group(1).strip()
        period = int(m.group(2) or m.group(3) or 5)
        return MeasureSpec(raw=text, kind="slope_expr", params=(expr, period), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:cma|custom\s+moving\s+average)\s*\(\s*(.+?)\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="cma", params=(m.group(1).strip(), int(m.group(2))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:cema|custom\s+exponential\s+moving\s+average)\s*\(\s*(.+?)\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="cema", params=(m.group(1).strip(), int(m.group(2))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:sum)\s*\(\s*(.+?)\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="sum", params=(m.group(1).strip(), int(m.group(2))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:abs|absolute\s+value)\s*\(\s*(.+?)\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="abs", params=(m.group(1).strip(),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:log|logarithm)\s*\(\s*(.+?)\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="log", params=(m.group(1).strip(),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:sign)\s*\(\s*(.+?)\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="sign", params=(m.group(1).strip(),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:min|minimum)\s*\(\s*(.+?)\s*,\s*(.+?)\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="min_expr", params=(m.group(1).strip(), m.group(2).strip()), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:max|maximum)\s*\(\s*(.+?)\s*,\s*(.+?)\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="max_expr", params=(m.group(1).strip(), m.group(2).strip()), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:chandelier\s+exit)\s*\(\s*({_RE_INT})\s*(?:,\s*({_RE_NUM}))?\s*\)", t)
    if m:
        period = int(m.group(1))
        mult = float(m.group(2)) if m.group(2) else 3.0
        return MeasureSpec(raw=text, kind="chandelier_exit", params=(period, mult), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:chaikin(?:'s)?\s+money\s+flow|cmf)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="chaikin_money_flow", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:chaikin(?:'s)?\s+volatility)\s*\(\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        period = int(m.group(1))
        roc_period = int(m.group(2)) if m.group(2) else 10
        return MeasureSpec(raw=text, kind="chaikin_volatility", params=(period, roc_period), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if t in ("optionable", "p/e ratio", "pe ratio"):
        return MeasureSpec(raw=text, kind="shares_outstanding", params=(), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:avg\s+vol|avg\s+volume)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="avg_volume", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"aroon\s+up\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="aroon_up", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"aroon\s+down\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="aroon_down", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:aroon\s+oscillator|aroon\s+osc)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="aroon_osc", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:average volume|avg volume)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="avg_volume", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:qstick)\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="qstick", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"({_RE_INT})\s+day\s+slope\s+of\s+the\s+close", t)
    if m:
        return MeasureSpec(raw=text, kind="slope_close", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"fast\s+stochastic\s+fast\s*%k\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="fast_stoch_k", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"slow\s+stochastic\s+fast\s*\(\s*({_RE_INT})\s*\)\s*%k", t)
    if m:
        return MeasureSpec(raw=text, kind="fast_stoch_k", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:fast|full)\s+stochastics?\s+(?:fast\s*)?%k\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="fast_stoch_k", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"fast\s+stochastic\s+slow\s*%k\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="slow_stoch_k", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:slow|full)\s+stochastics?\s+(?:slow\s*)?%k\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="slow_stoch_k", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"fast\s+stochastic\s+slow\s*%d\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="slow_stoch_d", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:slow|full)\s+stochastics?\s+(?:slow\s*)?%d\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="slow_stoch_d", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"atr\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="atr", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"momentum\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="momentum", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"williams\s*%r\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="williams_r", params=(int(m.group(1)),), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"signal\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        fast = int(m.group(1))
        slow = int(m.group(2))
        signal = int(m.group(3)) if m.group(3) else 9
        return MeasureSpec(raw=text, kind="macd_signal", params=(fast, slow, signal), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"macd\s+histogram\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        fast = int(m.group(1))
        slow = int(m.group(2))
        signal = int(m.group(3)) if m.group(3) else 9
        return MeasureSpec(raw=text, kind="macd_hist", params=(fast, slow, signal), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:percent\s+price\s+oscillator|ppo)\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="ppo", params=(int(m.group(1)), int(m.group(2))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:percent\s+volume\s+oscillator|pvo)\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*\)", t)
    if m:
        return MeasureSpec(raw=text, kind="pvo", params=(int(m.group(1)), int(m.group(2))), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"macd\s*\(\s*volume\s+weighted\s*\)\s*(fast\s+line|slow\s+line|signal\s+line|histogram|hist)?",
        t,
        flags=re.I,
    )
    if m:
        suffix = (m.group(1) or "").lower()
        if suffix.startswith("slow") or suffix.startswith("signal"):
            kind = "vwmacd_signal"
        elif suffix.startswith("hist"):
            kind = "vwmacd_hist"
        else:
            kind = "vwmacd_fast"
        return MeasureSpec(raw=text, kind=kind, params=(12, 26, 9), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"\+di\s+line(?:\s*\(\s*({_RE_INT})\s*\))?", t)
    if m:
        period = int(m.group(1)) if m.group(1) else 14
        return MeasureSpec(raw=text, kind="plus_di", params=(period,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"-di\s+line(?:\s*\(\s*({_RE_INT})\s*\))?", t)
    if m:
        period = int(m.group(1)) if m.group(1) else 14
        return MeasureSpec(raw=text, kind="minus_di", params=(period,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:accumulation\s+distribution|ad)", t)
    if m:
        return MeasureSpec(raw=text, kind="accdist", params=(), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower|middle|median)\s+bollinger\s+band(?:s)?\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        which = m.group(1)
        period = int(m.group(2))
        kind = {"upper": "bb_upper", "lower": "bb_lower", "middle": "bb_middle", "median": "bb_median"}[which]
        return MeasureSpec(raw=text, kind=kind, params=(period,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower|middle|median)\s+bollinger\s*\(\s*({_RE_INT})\s*\)\s+band(?:s)?", t)
    if m:
        which = m.group(1)
        period = int(m.group(2))
        kind = {"upper": "bb_upper", "lower": "bb_lower", "middle": "bb_middle", "median": "bb_median"}[which]
        return MeasureSpec(raw=text, kind=kind, params=(period,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(
        rf"macd\s+(fast|slow|signal|histogram|hist)\s+line\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)",
        t,
        flags=re.I,
    )
    if m:
        part = m.group(1).lower()
        fast = int(m.group(2))
        slow = int(m.group(3))
        signal = int(m.group(4)) if m.group(4) else 9
        if part == "slow" or part == "signal":
            kind = "macd_signal"
        elif part.startswith("hist"):
            kind = "macd_hist"
        else:
            kind = "macd_fast"
        return MeasureSpec(raw=text, kind=kind, params=(fast, slow, signal), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if re.search(r"[+\-*/]", t):
        return MeasureSpec(raw=text, kind="expr", params=(text,), offset=0, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(upper|lower|middle)\s+acceleration\s+band(?:s)?\s*\(\s*({_RE_INT})\s*\)", t)
    if m:
        which = m.group(1)
        period = int(m.group(2))
        kind = {"upper": "accel_upper", "lower": "accel_lower", "middle": "accel_middle"}[which]
        return MeasureSpec(raw=text, kind=kind, params=(period,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"shooting\s*star", t)
    if m:
        return MeasureSpec(raw=text, kind="cdl_shooting_star", params=(), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"(?:bullish|bearish)\s+engulfing", t)
    if m:
        return MeasureSpec(raw=text, kind="cdl_engulfing", params=(), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if re.search(r"[+\-*/]", t):
        return MeasureSpec(raw=text, kind="expr", params=(text,), offset=0, hl_lookback=hl_lookback, hl_kind=hl_kind)

    if re.fullmatch(r"[a-zA-Z_]\w*", t):
        return MeasureSpec(raw=text, kind="var", params=(t,), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    raise ValueError(f"Could not parse measure: '{text}'")


# -------------------------
# Expression parsing for set{var, expr}
# -------------------------

_TOKEN_RE = re.compile(
    r"\s*("
    r"(?:\d+\.\d+|\d+|\.\d+)"
    r"|count\s*\([^)]*\)"
    r"|sum\s*\([^)]*\)"
    r"|round\s*\([^)]*\)"
    r"|indposition\s*\([^)]*\)"
    r"|abs\s*\([^)]*\)"
    r"|log\s*\([^)]*\)"
    r"|sign\s*\([^)]*\)"
    r"|cma\s*\([^)]*\)"
    r"|cema\s*\([^)]*\)"
    r"|MA\(\s*\d+\s*\)"
    r"|EMA\(\s*\d+\s*\)"
    r"|RSI\(\s*\d+\s*\)"
    r"|CRSI\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)"
    r"|Connors\s+RSI\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)"
    r"|ADX\(\s*\d+\s*\)"
    r"|signal\s*\(\s*\d+\s*,\s*\d+(?:,\s*\d+)?\s*\)"
    r"|macd\s+histogram\s*\(\s*\d+\s*,\s*\d+(?:,\s*\d+)?\s*\)"
    r"|Average\s+Volume\(\s*\d+\s*\)"
    r"|QStick\(\s*\d+\s*\)"
    r"|upper\s+bollinger\s+band\(.*?\)"
    r"|lower\s+bollinger\s+band\(.*?\)"
    r"|middle\s+bollinger\s+band\(.*?\)"
    r"|median\s+bollinger\s+band\(.*?\)"
    r"|upper\s+acceleration\s+band\(.*?\)"
    r"|lower\s+acceleration\s+band\(.*?\)"
    r"|middle\s+acceleration\s+band\(.*?\)"
    r"|fast\s+stochastic\s+slow\s*%d\(.*?\)"
    r"|fast\s+stochastic\s+slow\s*%k\(.*?\)"
    r"|fast\s+stochastic\s+fast\s*%k\(.*?\)"
    r"|macd\s+(?:fast|slow|signal|histogram|hist)\s+line\(.*?\)"
    r"|[+\-]di\s+line(?:\s*\(.*?\))?"
    r"|vwap"
    r"|shooting\s*star"
    r"|[A-Za-z_][\w.]*"
    r"|[()+\-*/]"
    r")",
    re.IGNORECASE
)

_OPS = {"+": 1, "-": 1, "*": 2, "/": 2}

def _tokenize_expr(expr: str) -> List[str]:
    tokens = []
    i = 0
    while i < len(expr):
        # Special handling for count(...) to allow nested parentheses inside
        if expr[i:].lower().startswith("count("):
            depth = 0
            j = i
            while j < len(expr):
                if expr[j] == "(":
                    depth += 1
                elif expr[j] == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
            if depth != 0:
                raise ValueError(f"Cannot tokenize expression near: {expr[i:i+20]!r}")
            tokens.append(expr[i:j])
            i = j
            continue
        m = _TOKEN_RE.match(expr, i)
        if not m:
            raise ValueError(f"Cannot tokenize expression near: {expr[i:i+20]!r}")
        tok = m.group(1)
        tokens.append(tok)
        i = m.end()
    return tokens

def _to_rpn(tokens: List[str]) -> List[str]:
    out: List[str] = []
    stack: List[str] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        if re.fullmatch(_RE_NUM, t):
            out.append(t)
        elif (
            re.fullmatch(r"[A-Za-z_][\w.]*", t)
            or re.match(r"(?i)^(ma|ema|rsi)\(", t)
            or re.match(r"(?i)^(crsi|connors\s+rsi)\(", t)
            or re.match(r"(?i)^adx\(", t)
            or re.match(r"(?i)^signal\(", t)
            or re.match(r"(?i)^macd\s+histogram\(", t)
            or re.match(r"(?i)^average\s+volume\(", t)
            or re.match(r"(?i)^qstick\(", t)
            or re.match(r"(?i)^(upper|lower|middle|median)\s+bollinger", t)
            or re.match(r"(?i)^(upper|lower|middle)\s+acceleration", t)
            or t.lower() == "vwap"
            or t.lower() == "shootingstar"
            or t.lower() == "shooting star"
            or t.lower().startswith("count(")
            or t.lower().startswith("sum(")
            or t.lower().startswith("abs(")
            or t.lower().startswith("log(")
            or t.lower().startswith("sign(")
            or t.lower().startswith("cma(")
            or t.lower().startswith("cema(")
        ):
            out.append(t)
        elif t in _OPS:
            while stack and stack[-1] in _OPS and _OPS[stack[-1]] >= _OPS[t]:
                out.append(stack.pop())
            stack.append(t)
        elif t == "(":
            stack.append(t)
        elif t == ")":
            while stack and stack[-1] != "(":
                out.append(stack.pop())
            if not stack or stack[-1] != "(":
                raise ValueError("Mismatched parentheses in expression")
            stack.pop()
        else:
            raise ValueError(f"Unexpected token in expression: {t!r}")
    while stack:
        if stack[-1] in ("(", ")"):
            raise ValueError("Mismatched parentheses in expression")
        out.append(stack.pop())
    return out

def eval_expr_to_series(expr: str, ctx: MeasureContext) -> np.ndarray:
    expr = re.sub(r"(?i)shares\s+outstanding", "shares_outstanding", expr)
    expr = re.sub(r"(?i)min\s*\(", "np.minimum(", expr)
    expr = re.sub(r"(?i)max\s*\(", "np.maximum(", expr)
    expr_stripped = expr.strip()

    def _split_top_level_args(s: str) -> Optional[Tuple[str, str]]:
        depth = 0
        split_idx = None
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 0:
                split_idx = i
                break
        if split_idx is None:
            return None
        return s[:split_idx], s[split_idx+1:]

    if expr_stripped.lower().startswith("np.minimum") and expr_stripped.endswith(")"):
        inner = expr_stripped[expr_stripped.find("(")+1:-1]
        parts = _split_top_level_args(inner)
        if parts:
            left_expr, right_expr = parts[0].strip(), parts[1].strip()
            return np.minimum(eval_expr_to_series(left_expr, ctx), eval_expr_to_series(right_expr, ctx))

    if expr_stripped.lower().startswith("np.maximum") and expr_stripped.endswith(")"):
        inner = expr_stripped[expr_stripped.find("(")+1:-1]
        parts = _split_top_level_args(inner)
        if parts:
            left_expr, right_expr = parts[0].strip(), parts[1].strip()
            return np.maximum(eval_expr_to_series(left_expr, ctx), eval_expr_to_series(right_expr, ctx))

    # If the whole expression is just a measure (e.g., "High 10 week High"), evaluate directly.
    try:
        spec = parse_measure(expr.strip(), allow_plain_number=True)
        if isinstance(spec, float):
            return np.full(ctx.n, float(spec), dtype=float)
        return ctx.series(spec)
    except Exception:
        pass

    expr = re.sub(r"(?i)\bminus\b", "-", expr)
    expr = re.sub(r"(?i)\bplus\b", "+", expr)
    expr = re.sub(r"(?i)\bdivided\s+by\b", "/", expr)
    expr = re.sub(r"(?i)\btimes\b", "*", expr)
    tokens = _tokenize_expr(expr)
    rpn = _to_rpn(tokens)
    stack: List[np.ndarray] = []

    for tok in rpn:
        t = tok.strip()
        if re.fullmatch(_RE_NUM, t):
            stack.append(np.full(ctx.n, float(t), dtype=float))
        elif t in _OPS:
            if len(stack) < 2:
                raise ValueError("Bad expression: operator without enough operands")
            b = stack.pop()
            a = stack.pop()
            if t == "+":
                stack.append(a + b)
            elif t == "-":
                stack.append(a - b)
            elif t == "*":
                stack.append(a * b)
            elif t == "/":
                stack.append(a / b)
        else:
            spec = parse_measure(t)
            if isinstance(spec, float):
                stack.append(np.full(ctx.n, spec, dtype=float))
            else:
                stack.append(ctx.series(spec))
    if len(stack) != 1:
        raise ValueError("Bad expression: leftover operands")
    return stack[0]


# -------------------------
# Conditions
# -------------------------

class Condition:
    def eval(self, ctx: MeasureContext) -> bool:
        raise NotImplementedError

@dataclass
class CompareCondition(Condition):
    left: Union[MeasureSpec, float]
    op: str  # "above", "below"
    right: Union[MeasureSpec, float]
    for_last: Optional[int] = None  # bars

    def eval(self, ctx: MeasureContext) -> bool:
        l = self._val(self.left, ctx)
        r = self._val(self.right, ctx)
        if self.for_last is None:
            li = l[-1]
            ri = r[-1]
            if np.isnan(li) or np.isnan(ri):
                return False
            return (li >= ri) if self.op == "above" else (li <= ri)

        n = self.for_last
        if n <= 0:
            return False
        start = max(0, ctx.n - n)
        ls = l[start:]
        rs = r[start:]
        mask = ~np.isnan(ls) & ~np.isnan(rs)
        if not mask.any():
            return False
        if self.op == "above":
            return bool(np.all(ls[mask] >= rs[mask]))
        else:
            return bool(np.all(ls[mask] <= rs[mask]))

    @staticmethod
    def _val(x: Union[MeasureSpec, float], ctx: MeasureContext) -> np.ndarray:
        if isinstance(x, MeasureSpec):
            return ctx.series(x)
        return np.full(ctx.n, float(x), dtype=float)

@dataclass
class BetweenCondition(Condition):
    x: Union[MeasureSpec, float]
    lo: Union[MeasureSpec, float]
    hi: Union[MeasureSpec, float]

    def eval(self, ctx: MeasureContext) -> bool:
        xs = CompareCondition._val(self.x, ctx)[-1]
        lo = CompareCondition._val(self.lo, ctx)[-1]
        hi = CompareCondition._val(self.hi, ctx)[-1]
        if np.isnan(xs) or np.isnan(lo) or np.isnan(hi):
            return False
        return lo <= xs <= hi

@dataclass
class RelativeCompareCondition(Condition):
    left: Union[MeasureSpec, float]
    rel: str          # "more" or "less"
    amount: float
    amount_unit: str  # "percent" or "points"
    direction: str    # "above" or "below"
    right: Union[MeasureSpec, float]

    def eval(self, ctx: MeasureContext) -> bool:
        l = CompareCondition._val(self.left, ctx)[-1]
        r = CompareCondition._val(self.right, ctx)[-1]
        if np.isnan(l) or np.isnan(r):
            return False

        if self.amount_unit == "percent":
            threshold = abs(r) * (self.amount / 100.0)
        else:
            threshold = self.amount

        dist = (l - r) if self.direction == "above" else (r - l)

        return (dist >= threshold) if self.rel == "more" else (dist <= threshold)

@dataclass
class NearCondition(Condition):
    left: Union[MeasureSpec, float]
    right: Union[MeasureSpec, float]
    pct: float = 2.0

    def eval(self, ctx: MeasureContext) -> bool:
        l = CompareCondition._val(self.left, ctx)[-1]
        r = CompareCondition._val(self.right, ctx)[-1]
        if np.isnan(l) or np.isnan(r):
            return False
        return _pct_dist(l, r) <= self.pct

@dataclass
class TouchingCondition(Condition):
    left: Union[MeasureSpec, float]
    right: Union[MeasureSpec, float]
    pct: float = 0.2

    def eval(self, ctx: MeasureContext) -> bool:
        l = CompareCondition._val(self.left, ctx)[-1]
        r = CompareCondition._val(self.right, ctx)[-1]
        if np.isnan(l) or np.isnan(r):
            return False
        return _pct_dist(l, r) <= self.pct

@dataclass
class ConvergingDivergingCondition(Condition):
    left: Union[MeasureSpec, float]
    right: Union[MeasureSpec, float]
    direction: str  # "converging" or "diverging"
    lookback: int = 3

    def eval(self, ctx: MeasureContext) -> bool:
        l = CompareCondition._val(self.left, ctx)
        r = CompareCondition._val(self.right, ctx)
        if ctx.n < 2:
            return False
        lb = max(2, min(self.lookback, ctx.n))
        d = np.abs(l[-lb:] - r[-lb:])
        if np.isnan(d).any():
            return False
        if self.direction == "converging":
            return bool(d[-1] < d[0] and np.all(np.diff(d) <= 0))
        return bool(d[-1] > d[0] and np.all(np.diff(d) >= 0))

@dataclass
class ApproachingCondition(Condition):
    left: MeasureSpec
    target: Union[MeasureSpec, float]
    from_dir: str  # "above" or "below"
    lookback: int = 3

    def eval(self, ctx: MeasureContext) -> bool:
        s = ctx.series(self.left)
        tgt = CompareCondition._val(self.target, ctx)
        if ctx.n < 2:
            return False
        lb = min(self.lookback, ctx.n - 1)
        distances = []
        for k in range(lb+1):
            i = ctx.n - 1 - k
            if np.isnan(s[i]) or np.isnan(tgt[i]):
                return False
            if self.from_dir == "above" and not (s[i] >= tgt[i]):
                return False
            if self.from_dir == "below" and not (s[i] <= tgt[i]):
                return False
            distances.append(abs(s[i] - tgt[i]))
        return distances[0] <= min(distances[1:])

@dataclass
class CrossCondition(Condition):
    left: MeasureSpec
    direction: str  # "above" or "below"
    right: Union[MeasureSpec, float]
    within_last: int = 1  # bars

    def eval(self, ctx: MeasureContext) -> bool:
        l = ctx.series(self.left)
        r = CompareCondition._val(self.right, ctx)
        win = max(1, self.within_last)
        end = ctx.n - 1
        start = max(1, ctx.n - win)
        for i in range(start, end+1):
            if np.isnan(l[i-1]) or np.isnan(l[i]) or np.isnan(r[i-1]) or np.isnan(r[i]):
                continue
            prev = l[i-1] - r[i-1]
            curr = l[i] - r[i]
            if self.direction == "above":
                if prev <= 0 and curr > 0:
                    return True
            else:
                if prev >= 0 and curr < 0:
                    return True
        return False

@dataclass
class IncreasingCondition(Condition):
    measure: MeasureSpec
    direction: str  # "increasing" or "decreasing"
    bars: int

    def eval(self, ctx: MeasureContext) -> bool:
        s = ctx.series(self.measure)
        n = self.bars
        if ctx.n < n + 1:
            return False
        start = ctx.n - (n + 1)
        seg = s[start:]
        if np.isnan(seg).any():
            return False
        diffs = np.diff(seg)
        return bool(np.all(diffs > 0)) if self.direction == "increasing" else bool(np.all(diffs < 0))

@dataclass
class GainedDroppedCondition(Condition):
    measure: MeasureSpec
    kind: str  # "gained" or "dropped"
    amount: float
    unit: str  # "percent" or "points"
    over_last: int  # bars

    def eval(self, ctx: MeasureContext) -> bool:
        s = ctx.series(self.measure)
        n = self.over_last
        if ctx.n < n + 1:
            return False
        end = ctx.n - 1
        start = ctx.n - 1 - n
        a = s[start]
        b = s[end]
        if np.isnan(a) or np.isnan(b):
            return False
        change = b - a
        if self.kind == "dropped":
            change = -change

        if self.unit == "points":
            return change >= self.amount
        else:
            if a == 0:
                return False
            pct = (change / abs(a)) * 100.0
            return pct >= self.amount

@dataclass
class RecordCondition(Condition):
    measure: MeasureSpec
    kind: str  # "high" or "low"
    lookback: int
    within_last: Optional[int] = None  # bars

    def eval(self, ctx: MeasureContext) -> bool:
        s = ctx.series(self.measure)
        lb = self.lookback
        if ctx.n < 2:
            return False

        def is_record_at(i: int) -> bool:
            j0 = max(0, i - lb + 1)
            window = s[j0:i+1]
            if np.isnan(window).all() or np.isnan(s[i]):
                return False
            return (s[i] >= np.nanmax(window)) if self.kind == "high" else (s[i] <= np.nanmin(window))

        if self.within_last is None:
            return is_record_at(ctx.n - 1)

        win = max(1, self.within_last)
        start = max(0, ctx.n - win)
        for i in range(start, ctx.n):
            if is_record_at(i):
                return True
        return False

@dataclass
class PatternCondition(Condition):
    kind: str
    lookback: int = 60

    def eval(self, ctx: MeasureContext) -> bool:
        n = min(self.lookback, ctx.n)
        if n < 20:
            return False
        h = ctx.high[-n:]
        l = ctx.low[-n:]
        c = ctx.close[-n:]
        x = np.arange(n, dtype=float)

        if self.kind == "double_bottom":
            idx = np.argsort(l)[:2]
            i1, i2 = int(np.min(idx)), int(np.max(idx))
            if i2 - i1 < 5:
                return False
            lv1, lv2 = l[i1], l[i2]
            if np.isnan(lv1) or np.isnan(lv2):
                return False
            tol = 0.03 * max(1e-9, (lv1 + lv2) / 2.0)
            return abs(lv1 - lv2) <= tol and c[-1] > max(lv1, lv2) * 1.03

        if self.kind == "double_top":
            idx = np.argsort(h)[-2:]
            i1, i2 = int(np.min(idx)), int(np.max(idx))
            if i2 - i1 < 5:
                return False
            hv1, hv2 = h[i1], h[i2]
            if np.isnan(hv1) or np.isnan(hv2):
                return False
            tol = 0.03 * max(1e-9, (hv1 + hv2) / 2.0)
            return abs(hv1 - hv2) <= tol and c[-1] < min(hv1, hv2) * 0.97

        if self.kind == "cup_handle":
            left_hi = np.nanmax(h[: n // 3])
            right_hi = np.nanmax(h[(2 * n) // 3 :])
            mid_lo = np.nanmin(l[n // 3 : (2 * n) // 3])
            if any(np.isnan(v) for v in (left_hi, right_hi, mid_lo)):
                return False
            rim_close = abs(left_hi - right_hi) <= 0.08 * max(left_hi, 1e-9)
            cup_depth = mid_lo < min(left_hi, right_hi) * 0.9
            handle_pullback = c[-1] >= right_hi * 0.9
            return rim_close and cup_depth and handle_pullback

        slope_high = np.polyfit(x, h, 1)[0]
        slope_low = np.polyfit(x, l, 1)[0]
        high_spread = np.nanstd(h) / max(1e-9, np.nanmean(h))
        low_spread = np.nanstd(l) / max(1e-9, np.nanmean(l))

        if self.kind == "triangle_ascending":
            return abs(slope_high) < 0.001 * np.nanmean(h) and slope_low > 0
        if self.kind == "triangle_descending":
            return abs(slope_low) < 0.001 * np.nanmean(l) and slope_high < 0
        if self.kind == "triangle_symmetric":
            return slope_high < 0 and slope_low > 0 and high_spread > 0 and low_spread > 0
        if self.kind == "triangle_diverging":
            return slope_high > 0 and slope_low < 0
        return False


# -------------------------
# Parsing conditions from lines
# -------------------------

_IGNORE_PREFIXES = (
    "draw ",
    "draw on",
    "chart-",
    "chart ",
    "comparison chart",
    "primary-plot-size",
    "add column",
    "sort column",
    "apply to watch list",
    "date offset",
    "set{",  # handled separately
)

def _strip_show_stocks_where(line: str) -> str:
    line = line.strip()
    line = re.sub(r"(?i)^\s*show\s+stocks\s+where\s+", "", line)
    line = re.sub(r"(?i)^\s*where\s+", "", line)
    return line.strip()

def _parse_timephrase(s: str) -> Optional[int]:
    s = _norm(s)
    m = re.search(rf"\b(?:within|for|over)\s+(?:the\s+)?last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years|bar|bars)\b", s)
    if not m:
        return None
    return _bars_for(int(m.group(1)), m.group(2))

def _strip_timephrase(s: str) -> str:
    return re.sub(
        rf"\s+(?:within|for|over)\s+(?:the\s+)?last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years|bar|bars)\s*$",
        "",
        s,
        flags=re.I,
    ).strip()

def parse_condition(line: str) -> Optional[Condition]:
    raw = line.strip()
    if not raw:
        return None
    l = _strip_show_stocks_where(raw)
    l = re.sub(r"(?i)\btoday\b", "", l)
    l = re.sub(r"(?i)^\s*and\s+", "", l).strip()
    l = re.sub(r"(?i)^\s*the\s+", "", l).strip()

    low = _norm(l)
    if any(low.startswith(p) for p in _IGNORE_PREFIXES):
        return None

    m = re.match(rf"(?:is\s+)?(?:a\s+)?(double[\s\-]?bottom|double[\s\-]?top|cup\s+and\s+handle|ascending\s+triangle|descending\s+triangle|symmetric\s+triangle|diverging\s+triangle)(?:\s+within\s+the\s+last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years|bar|bars))?$", low, flags=re.I)
    if m:
        key = m.group(1).replace("-", " ").strip().lower()
        kind_map = {
            "double bottom": "double_bottom",
            "double top": "double_top",
            "cup and handle": "cup_handle",
            "ascending triangle": "triangle_ascending",
            "descending triangle": "triangle_descending",
            "symmetric triangle": "triangle_symmetric",
            "diverging triangle": "triangle_diverging",
        }
        lookback = 60
        if m.group(2) and m.group(3):
            lookback = _bars_for(int(m.group(2)), m.group(3))
        return PatternCondition(kind=kind_map[key], lookback=lookback)

    m = re.match(rf"(.+?)\s+is\s+between\s+(.+?)\s+and\s+(.+)$", l, flags=re.I)
    if m:
        x = parse_measure(m.group(1), allow_plain_number=True)
        lo = parse_measure(m.group(2), allow_plain_number=True)
        hi = parse_measure(m.group(3), allow_plain_number=True)
        return BetweenCondition(x=x, lo=lo, hi=hi)

    m = re.match(rf"(.+?)\s+between\s+(.+?)\s+and\s+(.+)$", l, flags=re.I)
    if m:
        x = parse_measure(m.group(1), allow_plain_number=True)
        lo = parse_measure(m.group(2), allow_plain_number=True)
        hi = parse_measure(m.group(3), allow_plain_number=True)
        return BetweenCondition(x=x, lo=lo, hi=hi)

    m = re.match(rf"(.+?)\s+was\s+(above|below)\s+(.+)$", l, flags=re.I)
    if m:
        left = parse_measure(m.group(1))
        op = m.group(2).lower()
        right_raw = m.group(3)
        bars = _parse_timephrase(l)
        right = parse_measure(_strip_timephrase(right_raw), allow_plain_number=True)
        if bars is not None and re.search(r"(?i)\bfor the last\b", l):
            return CompareCondition(left=left, op=op, right=right, for_last=bars)
        return CompareCondition(left=left, op=op, right=right)

    m = re.match(
        rf"(.+?)\s+has\s+been\s+(above|below)\s+(.+?)\s+for\s+the\s+last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)$",
        l, flags=re.I
    )
    if m:
        left = parse_measure(m.group(1))
        op = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        bars = _bars_for(int(m.group(4)), m.group(5))
        return CompareCondition(left=left, op=op, right=right, for_last=bars)

    m = re.match(
        rf"(.+?)\s+(above|below)\s+(.+?)\s+for\s+the\s+last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)$",
        l, flags=re.I
    )
    if m:
        left = parse_measure(m.group(1))
        op = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        bars = _bars_for(int(m.group(4)), m.group(5))
        return CompareCondition(left=left, op=op, right=right, for_last=bars)

    m = re.match(rf"(.+?)\s+is\s+(above|below)\s+(.+)$", l, flags=re.I)
    if m:
        left = parse_measure(m.group(1))
        op = m.group(2).lower()
        right = parse_measure(_strip_timephrase(m.group(3)), allow_plain_number=True)
        bars = _parse_timephrase(l)
        if bars is not None and re.search(r"(?i)\bfor the last\b", l):
            return CompareCondition(left=left, op=op, right=right, for_last=bars)
        return CompareCondition(left=left, op=op, right=right)

    m = re.match(rf"(.+?)\s*(>=|<=|==|=|>|<)\s*(.+)$", l, flags=re.I)
    if m:
        left = parse_measure(m.group(1), allow_plain_number=True)
        op = m.group(2)
        right = parse_measure(m.group(3), allow_plain_number=True)
        if op in (">", ">="):
            cmp_op = "above"
        elif op in ("<", "<="):
            cmp_op = "below"
        else:
            cmp_op = "above"
        return CompareCondition(left=left, op=cmp_op, right=right)

    m = re.match(
        rf"(.+?)\s+is\s+(more|less)\s+than\s+({_RE_NUM})\s*(%|percent|points?)\s+(above|below)\s+(.+)$",
        l, flags=re.I
    )
    if m:
        left = parse_measure(m.group(1), allow_plain_number=True)
        rel = m.group(2).lower()
        amount = float(m.group(3))
        unit = m.group(4).lower()
        unit = "percent" if unit in ("%", "percent") else "points"
        direction = m.group(5).lower()
        right = parse_measure(m.group(6), allow_plain_number=True)
        return RelativeCompareCondition(left=left, rel=rel, amount=amount, amount_unit=unit, direction=direction, right=right)

    m = re.match(
        rf"(.+?)\s+crossed\s+(above|below)\s+(.+?)(?:\s+within\s+(?:the\s+)?(?:last\s+)?({_RE_INT})\s+(day|days|week|weeks|month|months|year|years|bar|bars))?$",
        l, flags=re.I
    )
    if m:
        left = parse_measure(m.group(1))
        direction = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        within = 1
        if m.group(4) and m.group(5):
            within = _bars_for(int(m.group(4)), m.group(5))
        return CrossCondition(left=left, direction=direction, right=right, within_last=within)

    m = re.match(
        rf"(.+?)\s+crosses\s+(above|below)\s+(.+?)(?:\s+within\s+(?:the\s+)?(?:last\s+)?({_RE_INT})\s+(day|days|week|weeks|month|months|year|years|bar|bars))?$",
        l, flags=re.I
    )
    if m:
        left = parse_measure(m.group(1))
        direction = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        within = 1
        if m.group(4) and m.group(5):
            within = _bars_for(int(m.group(4)), m.group(5))
        return CrossCondition(left=left, direction=direction, right=right, within_last=within)

    m = re.match(
        rf"(.+?)\s+has\s+been\s+(increasing|decreasing)\s+(?:for|over)\s+(?:the\s+)?last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)$",
        l, flags=re.I
    )
    if m:
        meas = parse_measure(m.group(1))
        direction = m.group(2).lower()
        bars = _bars_for(int(m.group(3)), m.group(4))
        return IncreasingCondition(measure=meas, direction=direction, bars=bars)

    m = re.match(
        rf"(.+?)\s+(increasing|decreasing)\s+for\s+the\s+last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)$",
        l, flags=re.I
    )
    if m:
        meas = parse_measure(m.group(1))
        direction = m.group(2).lower()
        bars = _bars_for(int(m.group(3)), m.group(4))
        return IncreasingCondition(measure=meas, direction=direction, bars=bars)

    m = re.match(
        rf"(.+?)\s+is\s+(greater|less)\s+than\s+(.+)$",
        l,
        flags=re.I,
    )
    if m:
        left = parse_measure(m.group(1))
        op = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        cmp_op = "above" if op == "greater" else "below"
        return CompareCondition(left=left, op=cmp_op, right=right)

    m = re.match(
        rf"(.+?)\s+(greater|less)\s+than\s+(.+)$",
        l,
        flags=re.I,
    )
    if m:
        left = parse_measure(m.group(1), allow_plain_number=True)
        op = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        cmp_op = "above" if op == "greater" else "below"
        return CompareCondition(left=left, op=cmp_op, right=right)

    if re.fullmatch(r"(?i)(?:the\s+)?stock\s+is\s+bullish\s+engulfing|(?:bullish\s+engulfing)", l):
        return CompareCondition(left=parse_measure("bullish engulfing"), op="above", right=0.0)
    if re.fullmatch(r"(?i)(?:the\s+)?stock\s+is\s+bearish\s+engulfing|(?:bearish\s+engulfing)", l):
        return CompareCondition(left=parse_measure("bearish engulfing"), op="below", right=0.0)

    m = re.match(
        rf"(.+?)\s+(gained|dropped)\s+more\s+than\s+({_RE_NUM})\s*(%|percent|points?)\s+over\s+the\s+last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)$",
        l, flags=re.I
    )
    if m:
        meas = parse_measure(m.group(1))
        kind = m.group(2).lower()
        amount = float(m.group(3))
        unit = m.group(4).lower()
        unit = "percent" if unit in ("%", "percent") else "points"
        bars = _bars_for(int(m.group(5)), m.group(6))
        return GainedDroppedCondition(measure=meas, kind=kind, amount=amount, unit=unit, over_last=bars)

    m = re.match(rf"(.+?)\s+is\s+near\s+(.+)$", l, flags=re.I)
    if m:
        left = parse_measure(m.group(1), allow_plain_number=True)
        right = parse_measure(m.group(2), allow_plain_number=True)
        return NearCondition(left=left, right=right, pct=2.0)

    m = re.match(rf"(.+?)\s+is\s+touch(?:ing|es)\s+(.+)$", l, flags=re.I)
    if m:
        left = parse_measure(m.group(1), allow_plain_number=True)
        right = parse_measure(m.group(2), allow_plain_number=True)
        return TouchingCondition(left=left, right=right, pct=0.2)

    m = re.match(
        rf"(.+?)\s+is\s+(converging|diverging)\s+(?:towards|toward|with|from|to)?\s*(.+?)(?:\s+(?:for|over)\s+the\s+last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years|bar|bars))?$",
        l,
        flags=re.I,
    )
    if m:
        left = parse_measure(m.group(1), allow_plain_number=True)
        direction = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        lookback = 3
        if m.group(4) and m.group(5):
            lookback = _bars_for(int(m.group(4)), m.group(5))
        return ConvergingDivergingCondition(left=left, right=right, direction=direction, lookback=lookback)

    m = re.match(rf"(.+?)\s+is\s+approaching\s+(.+?)\s+from\s+(above|below)$", l, flags=re.I)
    if m:
        left = parse_measure(m.group(1))
        target = parse_measure(m.group(2), allow_plain_number=True)
        from_dir = m.group(3).lower()
        return ApproachingCondition(left=left, target=target, from_dir=from_dir)

    m = re.match(rf"(.+?)\s+(above|below)\s+(.+)$", l, flags=re.I)
    if m:
        left = parse_measure(m.group(1))
        op = m.group(2).lower()
        right = parse_measure(m.group(3), allow_plain_number=True)
        return CompareCondition(left=left, op=op, right=right)

    m = re.match(
        rf"(.+?)\s+reached\s+a\s+new\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years)\s+(high|low)(?:\s+within\s+the\s+last\s+({_RE_INT})\s+(day|days|week|weeks|month|months|year|years))?$",
        l, flags=re.I
    )
    if m:
        meas = parse_measure(m.group(1))
        lookback = _bars_for(int(m.group(2)), m.group(3))
        kind = m.group(4).lower()
        within_last = None
        if m.group(5) and m.group(6):
            within_last = _bars_for(int(m.group(5)), m.group(6))
        return RecordCondition(measure=meas, kind=kind, lookback=lookback, within_last=within_last)

    try:
        meas = parse_measure(l)
        return CompareCondition(left=meas, op="above", right=0)
    except Exception:
        pass

    raise ValueError(f"Unsupported/unknown condition syntax: '{raw}'")


# -------------------------
# Strategy parsing
# -------------------------

_SET_RE = re.compile(r"(?i)^\s*set\s*\{\s*([A-Za-z_]\w*)\s*,\s*(.*?)\s*\}\s*$")

def _split_and_clauses(line: str) -> List[str]:
    words = line.strip().split()
    if not words:
        return []
    parts: List[str] = []
    buf: List[str] = []
    paren_depth = 0
    between_pending = False
    for i, w in enumerate(words):
        lw = w.lower()
        if lw == "between":
            between_pending = True
        if lw == "and" and paren_depth == 0:
            prev_w = words[i - 1].lower() if i > 0 else ""
            next_w = words[i + 1].lower() if i + 1 < len(words) else ""
            if (prev_w == "cup" and next_w == "handle") or (prev_w == "price" and next_w == "volume"):
                buf.append(w)
                continue
            if between_pending:
                between_pending = False
                buf.append(w)
                continue
            if buf:
                parts.append(" ".join(buf).strip())
                buf = []
            continue
        paren_depth += w.count("(") - w.count(")")
        buf.append(w)
    if buf:
        parts.append(" ".join(buf).strip())
    return parts

def parse_strategy(text: str) -> Tuple[List[Tuple[str, str]], List[Condition]]:
    # Remove block comments /* ... */
    cleaned = re.sub(r"/\*.*?\*/", "", text, flags=re.S)

    lines = []
    for raw_line in cleaned.splitlines():
        # Strip inline and full-line comments starting with // or #
        line = re.split(r"(?://|#)", raw_line, 1)[0].strip()
        if not line:
            continue
        lines.append(line)
    set_stmts: List[Tuple[str, str]] = []
    conditions: List[Condition] = []

    for ln in lines:
        for piece in re.split(r"[;\n]+", ln):
            p = piece.strip()
            if not p:
                continue
            m = _SET_RE.match(p)
            if m:
                set_stmts.append((m.group(1).lower(), m.group(2)))
                continue
            clauses = _split_and_clauses(p)
            if not clauses:
                clauses = [p]
            for clause in clauses:
                cond = parse_condition(clause)
                if cond is not None:
                    conditions.append(cond)

    return set_stmts, conditions


# -------------------------
# Public API
# -------------------------

def build_buy_logic(strategy_text: str) -> Callable[[str, List[dict]], bool]:
    """
    Compile strategy_text into a function buy_logic(ticker, data)->bool.

    - All parsed conditions are AND'ed together (StockFetcher default behavior).
    - If a condition can't be evaluated (NaNs due to insufficient bars), it returns False.
    - Raises ValueError on unknown syntax.
    """
    set_stmts, conditions = parse_strategy(strategy_text)

    def buy_logic(ticker: str, data: List[dict]) -> bool:
        ctx = MeasureContext(data)

        for var, expr in set_stmts:
            try:
                ctx.vars[var] = eval_expr_to_series(expr, ctx)
            except Exception as e:
                print(f"[{ticker}] Error evaluating set{{{var},{expr}}}: {e}")
                return False

        for cond in conditions:
            try:
                ok = cond.eval(ctx)
            except Exception as e:
                print(f"[{ticker}] Error evaluating condition {cond}: {e}")
                return False
            if not ok:
                return False
        print(f"Buying {ticker} based on {strategy_text}")
        return True

    return buy_logic
    m = re.fullmatch(rf"signal\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        fast = int(m.group(1))
        slow = int(m.group(2))
        signal = int(m.group(3)) if m.group(3) else 9
        return MeasureSpec(raw=text, kind="macd_signal", params=(fast, slow, signal), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)

    m = re.fullmatch(rf"macd\s+histogram\s*\(\s*({_RE_INT})\s*,\s*({_RE_INT})\s*(?:,\s*({_RE_INT}))?\s*\)", t)
    if m:
        fast = int(m.group(1))
        slow = int(m.group(2))
        signal = int(m.group(3)) if m.group(3) else 9
        return MeasureSpec(raw=text, kind="macd_hist", params=(fast, slow, signal), offset=offset, hl_lookback=hl_lookback, hl_kind=hl_kind)
