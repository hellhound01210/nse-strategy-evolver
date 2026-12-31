from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Exact allowlist of strictly causal columns exposed to the AST DSL & Gemini
PRIMITIVE_COLUMNS = (
    # Price action & order-flow proxies (5m, shifted 1 bar)
    "rvol", "atr_pct", "squeeze_ratio", "dist_vwap", "body_ratio",
    "lower_wick_ratio", "upper_wick_ratio", "clv", "gap_pct", "minute_of_day",
    # 5m causal market structure (event pulses use 6-bar / 30m causal recency window)
    "trend_5m", "bos_bull_5m", "bos_bear_5m", "choch_bull_5m", "choch_bear_5m",
    "conf_rev_bull_5m", "conf_rev_bear_5m",
    # 15m & 1H causal market structure
    "trend_15m", "choch_bull_15m", "conf_rev_bull_15m",
    "trend_1h", "bos_bull_1h", "conf_rev_bull_1h",
    # Multi-timeframe FVG mitigation
    "in_bull_fvg_5m", "in_bear_fvg_5m", "in_bull_fvg_15m", "in_bull_fvg_1h",
    # Multi-timeframe S/R distance (normalized by ATR) & liquidity sweeps
    "dist_sup_5m", "dist_res_5m", "dist_sup_1h", "dist_res_1h", "dist_sup_1d", "dist_res_1d",
    "sweep_low_5m", "sweep_high_5m",
    # Demand & Supply zone taps (causal displacement order blocks)
    "in_demand_5m", "in_demand_1h", "in_supply_5m", "in_supply_1h",
    # Market & cross-sectional context (known pre-open)
    "rs_rank_5d", "breadth_ratio", "nifty_above_ema50", "nifty_ret_1d",
)

EVENT_RECENCY_BARS = 6  # 6 x 5m = 30-minute causal recency window


def _causal_structure(high: np.ndarray, low: np.ndarray, close: np.ndarray, open_: np.ndarray, lag: int = 3):
    """Computes strictly causal Swing Highs/Lows, HH/HL/LH/LL trend, BOS, CHoCH, FVG, Demand/Supply, Sweeps."""
    n = len(close)
    trend = np.zeros(n, dtype=np.int8)
    bos_bull = np.zeros(n, dtype=np.int8)
    bos_bear = np.zeros(n, dtype=np.int8)
    choch_bull = np.zeros(n, dtype=np.int8)
    choch_bear = np.zeros(n, dtype=np.int8)
    conf_rev_bull = np.zeros(n, dtype=np.int8)
    conf_rev_bear = np.zeros(n, dtype=np.int8)
    sup_lvl = np.full(n, np.nan, dtype=np.float32)
    res_lvl = np.full(n, np.nan, dtype=np.float32)
    in_bull_fvg = np.zeros(n, dtype=np.int8)
    in_bear_fvg = np.zeros(n, dtype=np.int8)
    in_demand = np.zeros(n, dtype=np.int8)
    in_supply = np.zeros(n, dtype=np.int8)
    sweep_low = np.zeros(n, dtype=np.int8)
    sweep_high = np.zeros(n, dtype=np.int8)

    last_sh, prev_sh = np.nan, np.nan
    last_sl, prev_sl = np.nan, np.nan
    cur_trend = 0
    pending_choch = 0

    bull_fvg_lo, bull_fvg_hi = np.nan, np.nan
    bear_fvg_lo, bear_fvg_hi = np.nan, np.nan
    dem_lo, dem_hi = np.nan, np.nan
    sup_z_lo, sup_z_hi = np.nan, np.nan

    tr = np.maximum(high - low, np.abs(high - np.roll(close, 1)))
    tr[0] = high[0] - low[0]
    atr_arr = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy(dtype=np.float32)

    for i in range(2 * lag, n):
        p = i - lag
        win_h = high[p - lag : i + 1]
        win_l = low[p - lag : i + 1]

        if high[p] == np.max(win_h):
            prev_sh, last_sh = last_sh, high[p]
            if not np.isnan(prev_sh):
                if last_sh < prev_sh and pending_choch == -1:
                    conf_rev_bear[i] = 1
                    cur_trend = -1
                    pending_choch = 0
                elif last_sh > prev_sh and (np.isnan(prev_sl) or last_sl >= prev_sl):
                    cur_trend = 1

        if low[p] == np.min(win_l):
            prev_sl, last_sl = last_sl, low[p]
            if not np.isnan(prev_sl):
                if last_sl > prev_sl and pending_choch == 1:
                    conf_rev_bull[i] = 1
                    cur_trend = 1
                    pending_choch = 0
                elif last_sl < prev_sl and (np.isnan(prev_sh) or last_sh <= prev_sh):
                    cur_trend = -1

        if not np.isnan(last_sh):
            res_lvl[i] = last_sh
            if close[i] > last_sh:
                if cur_trend >= 0:
                    bos_bull[i] = 1
                else:
                    choch_bull[i] = 1
                    pending_choch = 1
            elif high[i] > last_sh and close[i] < last_sh:
                sweep_high[i] = 1

        if not np.isnan(last_sl):
            sup_lvl[i] = last_sl
            if close[i] < last_sl:
                if cur_trend <= 0:
                    bos_bear[i] = 1
                else:
                    choch_bear[i] = 1
                    pending_choch = -1
            elif low[i] < last_sl and close[i] > last_sl:
                sweep_low[i] = 1

        trend[i] = cur_trend

        if not np.isnan(bull_fvg_hi) and low[i] <= bull_fvg_hi and high[i] >= bull_fvg_lo:
            in_bull_fvg[i] = 1
            if close[i] < bull_fvg_lo:
                bull_fvg_lo, bull_fvg_hi = np.nan, np.nan
        if not np.isnan(bear_fvg_lo) and high[i] >= bear_fvg_lo and low[i] <= bear_fvg_hi:
            in_bear_fvg[i] = 1
            if close[i] > bear_fvg_hi:
                bear_fvg_lo, bear_fvg_hi = np.nan, np.nan

        if low[i] > high[i - 2]:
            bull_fvg_lo, bull_fvg_hi = high[i - 2], low[i]
        if high[i] < low[i - 2]:
            bear_fvg_lo, bear_fvg_hi = high[i], low[i - 2]

        # Demand zone (red candle before strong green displacement)
        if not np.isnan(dem_hi) and low[i] <= dem_hi and high[i] >= dem_lo:
            in_demand[i] = 1
            if close[i] < dem_lo:
                dem_lo, dem_hi = np.nan, np.nan
        # Supply zone (green candle before strong red displacement)
        if not np.isnan(sup_z_lo) and high[i] >= sup_z_lo and low[i] <= sup_z_hi:
            in_supply[i] = 1
            if close[i] > sup_z_hi:
                sup_z_lo, sup_z_hi = np.nan, np.nan

        body = close[i] - open_[i]
        if not np.isnan(atr_arr[i]) and atr_arr[i] > 0:
            if body > 1.8 * atr_arr[i] and close[i - 1] < open_[i - 1]:
                dem_lo, dem_hi = low[i - 1], high[i - 1]
            elif body < -1.8 * atr_arr[i] and close[i - 1] > open_[i - 1]:
                sup_z_lo, sup_z_hi = low[i - 1], high[i - 1]

    return {
        "trend": trend, "bos_bull": bos_bull, "bos_bear": bos_bear,
        "choch_bull": choch_bull, "choch_bear": choch_bear,
        "conf_rev_bull": conf_rev_bull, "conf_rev_bear": conf_rev_bear,
        "sup_lvl": sup_lvl, "res_lvl": res_lvl,
        "in_bull_fvg": in_bull_fvg, "in_bear_fvg": in_bear_fvg,
        "in_demand": in_demand, "in_supply": in_supply,
        "sweep_low": sweep_low, "sweep_high": sweep_high,
    }


def _resample_and_align(df_5m: pd.DataFrame, rule: str, suffix: str) -> pd.DataFrame:
    """Resamples 5m to HTF causally (label/closed=right, shifted +1 completed bar before merge_asof)."""
    htf = (
        df_5m.set_index("timestamp")[["open", "high", "low", "close"]]
        .resample(rule, label="right", closed="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    if len(htf) < 20:
        return pd.DataFrame(index=df_5m.index)

    st = _causal_structure(
        htf["high"].to_numpy(), htf["low"].to_numpy(),
        htf["close"].to_numpy(), htf["open"].to_numpy(), lag=2,
    )
    prev_c = htf["close"].shift(1)
    tr = np.maximum(htf["high"] - htf["low"], np.maximum((htf["high"] - prev_c).abs(), (htf["low"] - prev_c).abs()))
    atr14 = tr.rolling(14, min_periods=5).mean()

    feat = pd.DataFrame({"timestamp": htf["timestamp"]})
    feat[f"atr_{suffix}"] = atr14.shift(1).astype(np.float32)
    for k, arr in st.items():
        feat[f"{k}_{suffix}"] = pd.Series(arr).shift(1)

    merged = pd.merge_asof(
        df_5m[["timestamp"]], feat.sort_values("timestamp"),
        on="timestamp", direction="backward",
    )
    return merged.drop(columns=["timestamp"])


def compute_symbol_primitives(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["date"] = d["timestamp"].dt.normalize()
    d["hhmm"] = (d["timestamp"].dt.hour * 100 + d["timestamp"].dt.minute).astype(np.int16)
    d["minute_of_day"] = (d["timestamp"].dt.hour * 60 + d["timestamp"].dt.minute).astype(np.float32)
    d["is_circuit"] = ((d["high"] <= d["low"]) | (d["volume"] <= 0)).astype(np.int8)
    d["rupee_vol"] = (d["close"] * d["volume"]).astype(np.float32)

    prev_c = d["close"].shift(1)
    tr = np.maximum(d["high"] - d["low"], np.maximum((d["high"] - prev_c).abs(), (d["low"] - prev_c).abs()))
    atr20 = tr.rolling(20, min_periods=10).mean().shift(1).astype(np.float32)
    atr6 = tr.rolling(6, min_periods=4).mean().shift(1).astype(np.float32)
    d["atr20"] = atr20
    d["atr_pct"] = (atr20 / prev_c.replace(0, np.nan)).astype(np.float32)
    d["squeeze_ratio"] = (atr6 / atr20.replace(0, np.nan)).astype(np.float32)

    tp = (d["high"] + d["low"] + d["close"]) / 3.0
    cum_pv = (tp * d["volume"]).groupby(d["date"]).cumsum()
    cum_v = d["volume"].groupby(d["date"]).cumsum().replace(0, np.nan)
    vwap = (cum_pv / cum_v).shift(1)
    d["dist_vwap"] = ((prev_c - vwap) / vwap).astype(np.float32)

    vol_ma = d["volume"].rolling(20, min_periods=10).mean().shift(1).replace(0, np.nan)
    d["rvol"] = (d["volume"].shift(1) / vol_ma).astype(np.float32)

    rng = (d["high"] - d["low"]).replace(0, np.nan)
    d["body_ratio"] = ((d["close"] - d["open"]).abs() / rng).shift(1).astype(np.float32)
    d["lower_wick_ratio"] = ((np.minimum(d["open"], d["close"]) - d["low"]) / rng).shift(1).astype(np.float32)
    d["upper_wick_ratio"] = ((d["high"] - np.maximum(d["open"], d["close"])) / rng).shift(1).astype(np.float32)
    d["clv"] = (((d["close"] - d["low"]) - (d["high"] - d["close"])) / rng).shift(1).astype(np.float32)

    day_open = d.groupby("date")["open"].transform("first")
    day_close = d.groupby("date")["close"].last().shift(1)
    prev_day_c = d["date"].map(day_close)
    d["gap_pct"] = ((day_open - prev_day_c) / prev_day_c).astype(np.float32)

    s5 = _causal_structure(
        d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(), d["open"].to_numpy(), lag=3
    )
    for k in ("trend", "in_bull_fvg", "in_bear_fvg", "in_demand", "in_supply"):
        d[f"{k}_5m"] = pd.Series(s5[k]).shift(1).fillna(0).astype(np.int8)
    for k in ("bos_bull", "bos_bear", "choch_bull", "choch_bear", "conf_rev_bull", "conf_rev_bear", "sweep_low", "sweep_high"):
        d[f"{k}_5m"] = (
            pd.Series(s5[k]).shift(1).rolling(EVENT_RECENCY_BARS, min_periods=1).max().fillna(0).astype(np.int8)
        )

    atr_safe = atr20.replace(0, np.nan)
    d["dist_sup_5m"] = ((prev_c - pd.Series(s5["sup_lvl"]).shift(1)) / atr_safe).astype(np.float32)
    d["dist_res_5m"] = ((pd.Series(s5["res_lvl"]).shift(1) - prev_c) / atr_safe).astype(np.float32)

    m15 = _resample_and_align(d, "15min", "15m")
    m1h = _resample_and_align(d, "1h", "1h")
    m1d = _resample_and_align(d, "1D", "1d")

    for col in ("trend_15m", "in_bull_fvg_15m"):
        d[col] = m15[col].fillna(0).astype(np.int8) if col in m15 else np.int8(0)
    for col in ("choch_bull_15m", "conf_rev_bull_15m"):
        d[col] = (
            m15[col].rolling(EVENT_RECENCY_BARS, min_periods=1).max().fillna(0).astype(np.int8)
            if col in m15 else np.int8(0)
        )

    for col in ("trend_1h", "in_bull_fvg_1h", "in_demand_1h", "in_supply_1h"):
        d[col] = m1h[col].fillna(0).astype(np.int8) if col in m1h else np.int8(0)
    for col in ("bos_bull_1h", "conf_rev_bull_1h"):
        d[col] = (
            m1h[col].rolling(EVENT_RECENCY_BARS, min_periods=1).max().fillna(0).astype(np.int8)
            if col in m1h else np.int8(0)
        )

    d["dist_sup_1h"] = ((prev_c - m1h["sup_lvl_1h"]) / atr_safe).astype(np.float32) if "sup_lvl_1h" in m1h else np.float32(np.nan)
    d["dist_res_1h"] = ((m1h["res_lvl_1h"] - prev_c) / atr_safe).astype(np.float32) if "res_lvl_1h" in m1h else np.float32(np.nan)
    d["dist_sup_1d"] = ((prev_c - m1d["sup_lvl_1d"]) / atr_safe).astype(np.float32) if "sup_lvl_1d" in m1d else np.float32(np.nan)
    d["dist_res_1d"] = ((m1d["res_lvl_1d"] - prev_c) / atr_safe).astype(np.float32) if "res_lvl_1d" in m1d else np.float32(np.nan)

    d["atr_1h"] = m1h["atr_1h"].astype(np.float32) if "atr_1h" in m1h else (atr20 * np.float32(3.5))
    d["atr_1d"] = m1d["atr_1d"].astype(np.float32) if "atr_1d" in m1d else (atr20 * np.float32(8.5))
    return d


def build_all_primitives(bars_5m: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    enriched: Dict[str, pd.DataFrame] = {}
    daily_closes = {}

    for sym, df in bars_5m.items():
        ed = compute_symbol_primitives(df)
        daily_closes[sym] = ed.groupby("date")["close"].last()
        enriched[sym] = ed

    close_mat = pd.DataFrame(daily_closes).sort_index()
    ema20 = close_mat.ewm(span=20, adjust=False).mean()
    breadth = (close_mat > ema20).mean(axis=1).shift(1).fillna(0.5).astype(np.float32)

    # Strictly causal 5-day cross-sectional relative strength rank [0.0, 1.0] (known pre-open)
    rs_5d_rank = close_mat.pct_change(5).rank(axis=1, pct=True).shift(1).fillna(0.5).astype(np.float32)

    nifty_col = next((c for c in close_mat.columns if "NIFTYBEES" in c), close_mat.columns[0])
    nifty_s = close_mat[nifty_col]
    nifty_above = (nifty_s > nifty_s.ewm(span=50, adjust=False).mean()).shift(1).fillna(False).astype(np.int8)
    nifty_ret_1d = nifty_s.pct_change().shift(1).fillna(0.0).astype(np.float32)

    regime_df = pd.DataFrame(
        {"breadth_ratio": breadth, "nifty_above_ema50": nifty_above, "nifty_ret_1d": nifty_ret_1d}
    )

    for sym, ed in enriched.items():
        ed["breadth_ratio"] = ed["date"].map(regime_df["breadth_ratio"]).fillna(0.5).astype(np.float32)
        ed["nifty_above_ema50"] = ed["date"].map(regime_df["nifty_above_ema50"]).fillna(0).astype(np.int8)
        ed["nifty_ret_1d"] = ed["date"].map(regime_df["nifty_ret_1d"]).fillna(0.0).astype(np.float32)
        ed["rs_rank_5d"] = (
            ed["date"].map(rs_5d_rank[sym]).fillna(0.5).astype(np.float32)
            if sym in rs_5d_rank.columns else np.float32(0.5)
        )

    return enriched, regime_df


def assert_zero_lookahead(sample_df: pd.DataFrame) -> None:
    """Startup self-test: mutates the final 50 bars and verifies earlier primitives never change."""
    if len(sample_df) < 400:
        return
    base = compute_symbol_primitives(sample_df.iloc[:400].copy())
    mutated_in = sample_df.iloc[:400].copy()
    mutated_in.loc[mutated_in.index[-50:], ["open", "high", "low", "close"]] *= 1.35
    mutated = compute_symbol_primitives(mutated_in)

    check_cols = [c for c in list(PRIMITIVE_COLUMNS) + ["atr_1h", "atr_1d"] if c in base.columns]
    for col in check_cols:
        a = base[col].iloc[:340].to_numpy()
        b = mutated[col].iloc[:340].to_numpy()
        if not np.allclose(np.nan_to_num(a, nan=-999.0), np.nan_to_num(b, nan=-999.0), atol=1e-6):
            raise AssertionError(f"LOOKAHEAD LEAK DETECTED in primitive '{col}'!")
    print("[AUDIT] Startup zero-lookahead perturbation self-test PASSED.")
