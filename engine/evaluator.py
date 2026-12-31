from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from engine.genome import StrategyGenome

EULER_GAMMA = 0.5772156649


def _generate_entry_mask(df: pd.DataFrame, g: StrategyGenome, regime_df: pd.DataFrame) -> np.ndarray:
    base = (
        (~df["is_circuit"])
        & (df["hhmm"] >= 930)
        & (df["hhmm"] <= g.entry_cutoff_hhmm)
        & (df["rvol"] >= g.rvol_min)
        & (df["atr20"] > 0)
    )

    if g.family == "orb_breakout":
        sig = df["close"] > df["orb_high"]
    elif g.family == "vol_squeeze":
        sig = (df["squeeze_ratio"] < 0.72) & (df["close"] > df["roll_high_20"])
    elif g.family == "vwap_reclaim":
        sig = (df["close"] > df["vwap"]) & (df["low"] <= df["vwap"]) & (df["dist_vwap"] > -0.015)
    elif g.family == "xsec_rs":
        sig = (df["intraday_ret"] > 0.012) & (df["close"] > df["roll_high_40"])
    else:
        sig = pd.Series(False, index=df.index)

    if g.regime_filter == "nifty_above_ema50":
        reg = df["date"].map(regime_df["nifty_above_ema50"]).fillna(False)
    elif g.regime_filter == "breadth_gt_45":
        reg = df["date"].map(regime_df["breadth_ratio"]).fillna(0.0) > 0.45
    else:
        reg = pd.Series(True, index=df.index)

    return (base & sig & reg).to_numpy()


def simulate_trades_5m(
    genome: StrategyGenome,
    bars_5m: Dict[str, pd.DataFrame],
    regime_df: pd.DataFrame,
    cfg: Dict,
) -> pd.DataFrame:
    mode_cfg = cfg["modes"][genome.mode]
    exec_cfg = cfg["execution"]
    min_rupee_vol = exec_cfg["assumed_order_value_inr"] / exec_cfg["max_bar_volume_participation"]
    force_eod = mode_cfg["force_eod_exit"]
    eod_hhmm = 1515

    records = []
    for sym, df in bars_5m.items():
        if "NIFTYBEES" in sym:
            continue
        mask = _generate_entry_mask(df, genome, regime_df)
        entry_indices = np.flatnonzero(mask)
        if len(entry_indices) == 0:
            continue

        ts = df["timestamp"].to_numpy()
        dates = df["date"].to_numpy()
        hhmm = df["hhmm"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()
        opens = df["open"].to_numpy()
        atr = df["atr20"].to_numpy()
        rvol = df["rvol"].to_numpy()
        atr_pct = df["atr_pct"].to_numpy()
        dist_vwap = df["dist_vwap"].to_numpy()
        min_day = df["minute_of_day"].to_numpy()
        rupee_vol = df["rupee_vol"].to_numpy()
        circuit = df["is_circuit"].to_numpy()

        n = len(df)
        next_free_idx = 0
        for i in entry_indices:
            if i < next_free_idx or i + 1 >= n:
                continue
            # Enter on next bar open to strictly avoid signal-bar lookahead
            entry_idx = i + 1
            if circuit[entry_idx] or rupee_vol[entry_idx] < min_rupee_vol:
                continue

            entry_price = opens[entry_idx]
            if entry_price <= 0 or np.isnan(atr[i]) or atr[i] <= 0:
                continue

            stop_px = entry_price - genome.stop_atr_mult * atr[i]
            target_px = entry_price + genome.target_atr_mult * atr[i]
            entry_date = dates[entry_idx]

            exit_idx = entry_idx
            exit_px = closes[entry_idx]
            days_held = 0
            last_date = entry_date

            for j in range(entry_idx, n):
                if dates[j] != last_date:
                    days_held += 1
                    last_date = dates[j]

                # Conservative intrabar ordering: stop checked before target
                if lows[j] <= stop_px:
                    exit_idx, exit_px = j, stop_px
                    break
                if highs[j] >= target_px:
                    exit_idx, exit_px = j, target_px
                    break

                if force_eod and (dates[j] > entry_date or hhmm[j] >= eod_hhmm):
                    exit_idx, exit_px = j, closes[j]
                    break
                if not force_eod and days_held >= genome.hold_days and hhmm[j] >= 1510:
                    exit_idx, exit_px = j, closes[j]
                    break

            gross_ret = (exit_px - entry_price) / entry_price
            records.append(
                {
                    "symbol": sym,
                    "entry_ts": ts[entry_idx],
                    "exit_ts": ts[exit_idx],
                    "entry_date": entry_date,
                    "exit_date": dates[exit_idx],
                    "entry_px": entry_price,
                    "stop_px": stop_px,
                    "target_px": target_px,
                    "exit_px": exit_px,
                    "gross_ret": gross_ret,
                    "rvol": float(rvol[i]),
                    "atr_pct": float(atr_pct[i]),
                    "dist_vwap": float(dist_vwap[i]),
                    "minute_of_day": float(min_day[i]),
                }
            )
            next_free_idx = exit_idx + 1

    if not records:
        return pd.DataFrame()

    tdf = pd.DataFrame(records).sort_values("entry_ts").reset_index(drop=True)
    tdf["breadth_ratio"] = tdf["entry_date"].map(regime_df["breadth_ratio"]).fillna(0.5)
    tdf["nifty_ret_1d"] = tdf["entry_date"].map(regime_df["nifty_ret_1d"]).fillna(0.0)
    return tdf


def _profit_factor(rets: np.ndarray) -> float:
    gains = rets[rets > 0].sum()
    losses = -rets[rets < 0].sum()
    if losses <= 1e-12:
        return 5.0 if gains > 0 else 0.0
    return float(gains / losses)


def _daily_portfolio_metrics(trades: pd.DataFrame, cost_bps: float, max_pos: int) -> Tuple[pd.Series, float, float, float]:
    net_ret = trades["gross_ret"] - (cost_bps / 10000.0)
    daily = net_ret.groupby(trades["exit_date"]).sum() / float(max_pos)
    daily = daily.sort_index()
    if len(daily) < 10 or daily.std() <= 1e-12:
        return daily, 0.0, 0.0, 1.0

    sharpe_ann = float((daily.mean() / daily.std()) * np.sqrt(252.0))
    equity = (1.0 + daily).cumprod()
    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    max_dd = float(abs(dd.min()))
    years = max(0.25, (daily.index[-1] - daily.index[0]).days / 365.25)
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0) if equity.iloc[-1] > 0 else -1.0
    calmar = float(cagr / max(max_dd, 0.02))
    return daily, sharpe_ann, calmar, max_dd


def deflated_sharpe_ratio(daily_rets: pd.Series, n_total_trials: int, trial_daily_std: float) -> float:
    t = len(daily_rets)
    if t < 15 or daily_rets.std() <= 1e-12:
        return 0.0
    sr_daily = float(daily_rets.mean() / daily_rets.std())
    g3 = float(skew(daily_rets))
    g4 = float(kurtosis(daily_rets, fisher=False))  # Non-excess kurtosis (normal = 3)

    n = max(2, int(n_total_trials))
    sr_0 = max(trial_daily_std, 0.03) * (
        (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n)
        + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n * np.e))
    )
    var_sr = max(1e-9, (1.0 - g3 * sr_daily + ((g4 - 1.0) / 4.0) * (sr_daily ** 2)) / (t - 1.0))
    z = (sr_daily - sr_0) / np.sqrt(var_sr)
    return float(norm.cdf(z))


def micro_verify_1m(
    trades: pd.DataFrame,
    bars_1m: Dict[str, pd.DataFrame],
    cost_bps: float,
) -> float:
    """Replays matched symbols on 1m bars to verify intrabar stop vs target order."""
    sub = trades[trades["symbol"].isin(bars_1m.keys())]
    if len(sub) < 15:
        return 1.0  # Not enough 1m overlap to penalize

    ret_5m_list, ret_1m_list = [], []
    cost = cost_bps / 10000.0

    for row in sub.itertuples(index=False):
        df1 = bars_1m[row.symbol]
        window = df1[(df1["timestamp"] >= row.entry_ts) & (df1["timestamp"] <= row.exit_ts)]
        if window.empty:
            continue
        lows = window["low"].to_numpy()
        highs = window["high"].to_numpy()
        closes = window["close"].to_numpy()

        exit_1m = closes[-1]
        for lo, hi in zip(lows, highs):
            if lo <= row.stop_px:
                exit_1m = row.stop_px
                break
            if hi >= row.target_px:
                exit_1m = row.target_px
                break

        ret_5m_list.append(row.gross_ret - cost)
        ret_1m_list.append(((exit_1m - row.entry_px) / row.entry_px) - cost)

    if len(ret_5m_list) < 10:
        return 1.0
    exp_5m = float(np.mean(ret_5m_list))
    exp_1m = float(np.mean(ret_1m_list))
    if exp_5m <= 0:
        return 0.0
    return float(exp_1m / exp_5m)


def apply_meta_labeling(
    trades: pd.DataFrame,
    evolve_end: str,
    embargo_days: int,
    cost_bps: float,
    prob_threshold: float,
) -> pd.DataFrame:
    """Trains LightGBM strictly on 2021-2023 (with embargo) to filter 2024 WF trades."""
    feats = ["rvol", "atr_pct", "dist_vwap", "minute_of_day", "breadth_ratio", "nifty_ret_1d"]
    split_dt = pd.Timestamp(evolve_end)
    embargo_dt = split_dt + pd.Timedelta(days=embargo_days)

    train = trades[trades["exit_date"] <= split_dt].dropna(subset=feats)
    val = trades[trades["entry_date"] > embargo_dt].dropna(subset=feats)
    if len(train) < 80 or len(val) < 20:
        return val

    y_train = ((train["gross_ret"] - (cost_bps / 10000.0)) > 0).astype(int)
    if y_train.nunique() < 2:
        return val

    clf = lgb.LGBMClassifier(
        n_estimators=60,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.05,
        subsample_for_bin=5000,
        min_child_samples=20,
        random_state=42,
        verbose=-1,
    )
    clf.fit(train[feats], y_train)
    probs = clf.predict_proba(val[feats])[:, 1]
    filtered = val[probs >= prob_threshold]
    return filtered if len(filtered) >= 15 else val


def evaluate_genome(
    genome: StrategyGenome,
    bars_5m: Dict[str, pd.DataFrame],
    bars_1m: Dict[str, pd.DataFrame],
    regime_df: pd.DataFrame,
    cfg: Dict,
    n_total_trials: int,
    trial_daily_std: float,
) -> Dict:
    gates = cfg["kill_gates"]
    mode_cfg = cfg["modes"][genome.mode]
    evo_cfg = cfg["evolution"]
    exec_cfg = cfg["execution"]

    base_res = {
        **genome.to_dict(),
        "fitness": -999.0,
        "status": "FAIL",
        "fail_reason": "",
        "trades": 0,
        "folds_pos": 0,
        "pf_base": 0.0,
        "pf_stress_2x": 0.0,
        "wf_sharpe": 0.0,
        "wf_calmar": 0.0,
        "max_dd": 1.0,
        "dsr": 0.0,
        "micro_retention_1m": 0.0,
        "n_total_trials": n_total_trials,
    }

    if genome.active_param_count() > gates["max_active_params"]:
        base_res["fail_reason"] = "FAIL_PARAM_CAP"
        return base_res

    trades = simulate_trades_5m(genome, bars_5m, regime_df, cfg)
    if len(trades) < gates["min_trades_total"]:
        base_res["trades"] = len(trades)
        base_res["fail_reason"] = "FAIL_MIN_TRADES"
        return base_res

    base_cost = mode_cfg["base_cost_bps"]
    stress_cost = mode_cfg["stress_cost_bps"]
    net_base = (trades["gross_ret"] - base_cost / 10000.0).to_numpy()
    net_stress = (trades["gross_ret"] - stress_cost / 10000.0).to_numpy()
    pf_base = _profit_factor(net_base)
    pf_stress = _profit_factor(net_stress)

    # 5-fold Purged Chronological CV
    all_dates = np.sort(trades["entry_date"].unique())
    fold_edges = np.array_split(all_dates, exec_cfg["cv_folds"])
    folds_pos = 0
    for fold_dates in fold_edges:
        if len(fold_dates) == 0:
            continue
        f_start, f_end = fold_dates[0], fold_dates[-1]
        # Purge trades crossing fold boundaries
        f_trades = trades[(trades["entry_date"] >= f_start) & (trades["exit_date"] <= f_end)]
        if len(f_trades) > 0 and (f_trades["gross_ret"] - base_cost / 10000.0).mean() > 0:
            folds_pos += 1

    base_res.update(
        {
            "trades": len(trades),
            "folds_pos": folds_pos,
            "pf_base": round(pf_base, 4),
            "pf_stress_2x": round(pf_stress, 4),
        }
    )

    if folds_pos < gates["min_positive_folds"]:
        base_res["fail_reason"] = "FAIL_FOLD_STABILITY"
        return base_res

    if pf_stress < gates["min_stress_pf"]:
        base_res["fail_reason"] = "FAIL_STRESS_2X"
        return base_res

    # Gate 5: 1-minute micro-verification
    micro_ret = micro_verify_1m(trades, bars_1m, base_cost)
    base_res["micro_retention_1m"] = round(micro_ret, 4)
    if micro_ret < gates["min_micro_1m_retention"]:
        base_res["fail_reason"] = "FAIL_1M_MICRO"
        return base_res

    # Walk-Forward Validation (2024) + Optional LightGBM Meta-Labeling
    if evo_cfg["use_meta_labeling"]:
        wf_trades = apply_meta_labeling(
            trades,
            cfg["splits"]["evolve_end"],
            exec_cfg["embargo_trading_days"],
            base_cost,
            evo_cfg["meta_prob_threshold"],
        )
    else:
        wf_trades = trades[trades["entry_date"] >= pd.Timestamp(cfg["splits"]["wf_val_start"])]

    if len(wf_trades) < 15:
        base_res["fail_reason"] = "FAIL_WF_TRADES"
        return base_res

    daily_wf, wf_sharpe, wf_calmar, max_dd = _daily_portfolio_metrics(
        wf_trades, base_cost, exec_cfg["max_concurrent_positions"]
    )
    dsr = deflated_sharpe_ratio(daily_wf, n_total_trials, trial_daily_std)

    k = genome.active_param_count()
    occam = 1.0 - evo_cfg["occam_penalty_per_param"] * k
    dd_pen = evo_cfg["max_dd_penalty_lambda"] * max(0.0, max_dd - evo_cfg["max_dd_threshold"])
    fitness = dsr * min(wf_sharpe, 2.0 * wf_calmar) * occam - dd_pen

    base_res.update(
        {
            "fitness": round(float(fitness), 4),
            "status": "PASS" if fitness > 0 else "FAIL",
            "fail_reason": "" if fitness > 0 else "FAIL_NEG_FITNESS",
            "wf_sharpe": round(wf_sharpe, 4),
            "wf_calmar": round(wf_calmar, 4),
            "max_dd": round(max_dd, 4),
            "dsr": round(dsr, 4),
        }
    )
    return base_res
