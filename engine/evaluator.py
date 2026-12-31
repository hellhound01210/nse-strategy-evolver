import hashlib
from typing import Dict, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from engine.data_loader import Lazy1mStore
from engine.dsl_parser import DSLValidationError, eval_dsl_mask, validate_dsl

EULER_GAMMA = 0.5772156649


def run_event_study(
    experiment: Dict,
    bars_5m: Dict[str, pd.DataFrame],
    cv_folds: int = 5,
) -> Dict:
    """Phase A: Empirically tests an atomic market-structure claim across 5 chronological folds."""
    expr = experiment["dsl_condition"]
    direction = 1.0 if experiment.get("direction", "long") == "long" else -1.0
    out = {**experiment, "events": 0, "verdict": "INVALID", "fwd_30m_bps": 0.0, "fwd_2h_bps": 0.0, "fwd_1d_bps": 0.0, "folds_aligned": 0}

    try:
        validate_dsl(expr, max_numeric_params=4)
    except DSLValidationError as exc:
        out["error"] = str(exc)
        return out

    rows = []
    for sym, df in bars_5m.items():
        if "NIFTYBEES" in sym:
            continue
        try:
            mask = eval_dsl_mask(expr, df, max_numeric_params=4) & (df["is_circuit"].to_numpy() == 0)
        except DSLValidationError:
            continue
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            continue
        closes = df["close"].to_numpy()
        opens = df["open"].to_numpy()
        dates = df["date"].to_numpy()
        n = len(df)
        for i in idx:
            if i + 76 >= n:
                continue
            entry = opens[i + 1]
            if entry <= 0:
                continue
            r_30m = direction * ((closes[i + 7] - entry) / entry) * 10000.0
            r_2h = direction * ((closes[i + 25] - entry) / entry) * 10000.0
            r_1d = direction * ((closes[i + 75] - entry) / entry) * 10000.0
            rows.append((dates[i + 1], r_30m, r_2h, r_1d))

    if len(rows) < 100:
        out["events"] = len(rows)
        out["verdict"] = "INSUFFICIENT_DATA"
        return out

    edf = pd.DataFrame(rows, columns=["date", "r30m", "r2h", "r1d"]).sort_values("date")
    mean_30m, mean_2h, mean_1d = float(edf["r30m"].mean()), float(edf["r2h"].mean()), float(edf["r1d"].mean())

    folds = np.array_split(np.sort(edf["date"].unique()), cv_folds)
    pos_folds = sum(1 for fd in folds if len(fd) > 0 and edf[edf["date"].isin(fd)]["r1d"].mean() > 0)
    neg_folds = sum(1 for fd in folds if len(fd) > 0 and edf[edf["date"].isin(fd)]["r1d"].mean() < 0)

    if pos_folds >= 4 and mean_1d >= 20.0:
        verdict = "PROVEN_EDGE"
    elif neg_folds >= 4 and mean_1d <= -20.0:
        verdict = "INVERSE_EDGE"
    else:
        verdict = "NO_EDGE"

    out.update(
        {
            "events": len(edf),
            "fwd_30m_bps": round(mean_30m, 2),
            "fwd_2h_bps": round(mean_2h, 2),
            "fwd_1d_bps": round(mean_1d, 2),
            "folds_aligned": max(pos_folds, neg_folds),
            "verdict": verdict,
        }
    )
    return out


def _apply_portfolio_slots(trades: pd.DataFrame, max_slots: int) -> pd.DataFrame:
    """Enforces a realistic max_slots concurrent portfolio cap prioritized by cross-sectional RS & RVOL."""
    if trades.empty:
        return trades
    ordered = trades.sort_values(["entry_ts", "priority"], ascending=[True, False])
    active = []  # list of (exit_ts, symbol)
    keep_idx = []

    for row in ordered.itertuples():
        e_ts = row.entry_ts
        active = [(ex, s) for ex, s in active if ex > e_ts]
        if len(active) >= max_slots:
            continue
        if any(s == row.symbol for _, s in active):
            continue
        active.append((row.exit_ts, row.symbol))
        keep_idx.append(row.Index)

    return ordered.loc[keep_idx].sort_values("entry_ts").reset_index(drop=True)


def _simulate_dsl_5m(
    expr: str,
    mode: str,
    direction: str,
    exit_mode: str,
    stop_atr: float,
    target_atr: float,
    hold_days: int,
    bars_5m: Dict[str, pd.DataFrame],
    cfg: Dict,
) -> pd.DataFrame:
    mode_cfg = cfg["modes"][mode]
    exec_cfg = cfg["execution"]
    min_rupee_vol = exec_cfg["assumed_order_value_inr"] / exec_cfg["max_bar_volume_participation"]
    force_eod = mode_cfg["force_eod_exit"]
    eod_hhmm = int(mode_cfg.get("eod_exit_hhmm", 1515))
    cost_frac = mode_cfg["base_cost_bps"] / 10000.0
    atr_col = "atr_1d" if mode == "cnc_swing" else "atr_1h"
    is_long = (direction == "long") or (mode == "cnc_swing")

    records = []
    for sym, df in bars_5m.items():
        if "NIFTYBEES" in sym:
            continue
        mask = (
            eval_dsl_mask(expr, df, max_numeric_params=3)
            & (df["is_circuit"].to_numpy() == 0)
            & (df["hhmm"].to_numpy() >= 925)
            & (df["hhmm"].to_numpy() <= 1430)
        )
        entry_indices = np.flatnonzero(mask)
        if len(entry_indices) == 0:
            continue

        ts = df["timestamp"].to_numpy()
        dates = df["date"].to_numpy()
        hhmm = df["hhmm"].to_numpy()
        opens = df["open"].to_numpy()
        highs = df["high"].to_numpy()
        lows = df["low"].to_numpy()
        closes = df["close"].to_numpy()
        atr = df[atr_col].to_numpy()
        rupee_vol = df["rupee_vol"].to_numpy()
        circuit = df["is_circuit"].to_numpy()
        rvol = df["rvol"].to_numpy()
        atr_pct = df["atr_pct"].to_numpy()
        dist_vwap = df["dist_vwap"].to_numpy()
        min_day = df["minute_of_day"].to_numpy()
        breadth = df["breadth_ratio"].to_numpy()
        nret = df["nifty_ret_1d"].to_numpy()
        rs_rank = df["rs_rank_5d"].to_numpy()

        n = len(df)
        next_free = 0
        for i in entry_indices:
            if i < next_free or i + 1 >= n:
                continue
            ei = i + 1
            if circuit[ei] or rupee_vol[ei] < min_rupee_vol or np.isnan(atr[i]) or atr[i] <= 0:
                continue

            entry_px = float(opens[ei])
            if entry_px <= 0:
                continue
            e_atr = float(atr[i])
            risk_dist = stop_atr * e_atr

            if is_long:
                stop_px = entry_px - risk_dist
                target_px = entry_px + target_atr * e_atr
            else:
                stop_px = entry_px + risk_dist
                target_px = entry_px - target_atr * e_atr

            init_stop = stop_px
            entry_date = dates[ei]
            exit_idx, exit_px = ei, float(closes[ei])
            days_held, last_date = 0, entry_date

            for j in range(ei, n):
                if dates[j] != last_date:
                    days_held += 1
                    last_date = dates[j]

                if is_long:
                    if opens[j] <= stop_px:
                        exit_idx, exit_px = j, float(opens[j]); break
                    if exit_mode != "atr_trail" and opens[j] >= target_px:
                        exit_idx, exit_px = j, float(opens[j]); break
                    if lows[j] <= stop_px:
                        exit_idx, exit_px = j, stop_px; break
                    if exit_mode != "atr_trail" and highs[j] >= target_px:
                        exit_idx, exit_px = j, target_px; break
                    if exit_mode == "atr_trail" and highs[j] > entry_px:
                        stop_px = max(stop_px, float(highs[j]) - risk_dist)
                    elif exit_mode == "breakeven_trail" and highs[j] >= entry_px + risk_dist:
                        stop_px = max(stop_px, entry_px * (1.0 + cost_frac))
                else:
                    if opens[j] >= stop_px:
                        exit_idx, exit_px = j, float(opens[j]); break
                    if exit_mode != "atr_trail" and opens[j] <= target_px:
                        exit_idx, exit_px = j, float(opens[j]); break
                    if highs[j] >= stop_px:
                        exit_idx, exit_px = j, stop_px; break
                    if exit_mode != "atr_trail" and lows[j] <= target_px:
                        exit_idx, exit_px = j, target_px; break
                    if exit_mode == "atr_trail" and lows[j] < entry_px:
                        stop_px = min(stop_px, float(lows[j]) + risk_dist)
                    elif exit_mode == "breakeven_trail" and lows[j] <= entry_px - risk_dist:
                        stop_px = min(stop_px, entry_px * (1.0 - cost_frac))

                if force_eod and (dates[j] > entry_date or hhmm[j] >= eod_hhmm):
                    exit_idx, exit_px = j, float(closes[j]); break
                if not force_eod and days_held >= hold_days and hhmm[j] >= 1510:
                    exit_idx, exit_px = j, float(closes[j]); break

            gross_ret = ((exit_px - entry_px) / entry_px) if is_long else ((entry_px - exit_px) / entry_px)
            prio = (float(rs_rank[i]) if is_long else (1.0 - float(rs_rank[i]))) + 0.1 * min(float(rvol[i]), 5.0)
            records.append(
                {
                    "symbol": sym, "direction": "long" if is_long else "short",
                    "entry_ts": ts[ei], "exit_ts": ts[exit_idx],
                    "entry_date": entry_date, "exit_date": dates[exit_idx],
                    "entry_px": entry_px, "stop_px": init_stop, "target_px": target_px,
                    "gross_ret": gross_ret, "priority": prio,
                    "rvol": float(rvol[i]), "atr_pct": float(atr_pct[i]),
                    "dist_vwap": float(dist_vwap[i]), "minute_of_day": float(min_day[i]),
                    "breadth_ratio": float(breadth[i]), "nifty_ret_1d": float(nret[i]),
                }
            )
            next_free = exit_idx + 1

    raw_df = pd.DataFrame(records)
    return _apply_portfolio_slots(raw_df, exec_cfg["max_concurrent_positions"])


def _profit_factor(rets: np.ndarray) -> float:
    g, l = rets[rets > 0].sum(), -rets[rets < 0].sum()
    return 5.0 if (l <= 1e-12 and g > 0) else (0.0 if l <= 1e-12 else float(g / l))


def _daily_metrics(trades: pd.DataFrame, cost_bps: float, max_pos: int) -> Tuple[pd.Series, float, float, float]:
    net = trades["gross_ret"] - (cost_bps / 10000.0)
    daily = (net.groupby(trades["exit_date"]).sum() / float(max_pos)).sort_index()
    if len(daily) < 10 or daily.std() <= 1e-12:
        return daily, 0.0, 0.0, 1.0
    sharpe = float((daily.mean() / daily.std()) * np.sqrt(252.0))
    eq = (1.0 + daily).cumprod()
    max_dd = float(abs(((eq / eq.cummax()) - 1.0).min()))
    years = max(0.25, (daily.index[-1] - daily.index[0]).days / 365.25)
    cagr = float(eq.iloc[-1] ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else -1.0
    return daily, sharpe, float(cagr / max(max_dd, 0.02)), max_dd


def _dsr(daily: pd.Series, n_trials: int, trial_daily_std: float) -> float:
    t = len(daily)
    if t < 15 or daily.std() <= 1e-12:
        return 0.0
    sr = float(daily.mean() / daily.std())
    g3, g4 = float(skew(daily)), float(kurtosis(daily, fisher=False))
    n = max(2, int(n_trials))
    sr0 = max(trial_daily_std, 0.03) * (
        (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n) + EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n * np.e))
    )
    var_sr = max(1e-9, (1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr ** 2)) / (t - 1.0))
    return float(norm.cdf((sr - sr0) / np.sqrt(var_sr)))


def _lazy_micro_verify_1m(trades: pd.DataFrame, store_1m: Lazy1mStore, cost_bps: float) -> float:
    syms = [s for s in trades["symbol"].unique() if store_1m.has_symbol(s)]
    sub = trades[trades["symbol"].isin(syms)]
    if len(sub) < 15:
        return 1.0

    r5, r1 = [], []
    cost = cost_bps / 10000.0
    for sym, grp in sub.groupby("symbol"):
        df1 = store_1m.get(sym)
        if df1 is None or df1.empty:
            continue
        ts1 = df1["timestamp"].to_numpy()
        op1, hi1, lo1, cl1 = df1["open"].to_numpy(), df1["high"].to_numpy(), df1["low"].to_numpy(), df1["close"].to_numpy()
        for row in grp.itertuples(index=False):
            s_idx = int(np.searchsorted(ts1, row.entry_ts, side="left"))
            e_idx = int(np.searchsorted(ts1, row.exit_ts, side="right"))
            if s_idx >= e_idx:
                continue
            is_long = row.direction == "long"
            ex_px = float(cl1[e_idx - 1])
            for k in range(s_idx, e_idx):
                if is_long:
                    if op1[k] <= row.stop_px:
                        ex_px = float(op1[k]); break
                    if op1[k] >= row.target_px:
                        ex_px = float(op1[k]); break
                    if lo1[k] <= row.stop_px:
                        ex_px = row.stop_px; break
                    if hi1[k] >= row.target_px:
                        ex_px = row.target_px; break
                else:
                    if op1[k] >= row.stop_px:
                        ex_px = float(op1[k]); break
                    if op1[k] <= row.target_px:
                        ex_px = float(op1[k]); break
                    if hi1[k] >= row.stop_px:
                        ex_px = row.stop_px; break
                    if lo1[k] <= row.target_px:
                        ex_px = row.target_px; break
            ret1 = ((ex_px - row.entry_px) / row.entry_px) if is_long else ((row.entry_px - ex_px) / row.entry_px)
            r5.append(row.gross_ret - cost)
            r1.append(ret1 - cost)

    if len(r5) < 10 or np.mean(r5) <= 0:
        return 0.0 if len(r5) >= 10 else 1.0
    return float(np.mean(r1) / np.mean(r5))


def _check_param_fragility(
    expr: str, mode: str, direction: str, exit_mode: str,
    stop_atr: float, target_atr: float, hold_days: int,
    bars_5m: Dict[str, pd.DataFrame], cfg: Dict, pf_stress_base: float,
) -> bool:
    """±15% parameter perturbation gate: rejects fragile overfit cliffs."""
    stress_c = cfg["modes"][mode]["stress_cost_bps"]
    for scale in (0.85, 1.15):
        t_pert = _simulate_dsl_5m(
            expr, mode, direction, exit_mode,
            stop_atr * scale, target_atr * scale, hold_days, bars_5m, cfg,
        )
        if len(t_pert) < 60:
            return False
        pf_p = _profit_factor((t_pert["gross_ret"] - stress_c / 10000.0).to_numpy())
        if pf_p < 0.75 * pf_stress_base:
            return False
    return True


def evaluate_dsl_strategy(
    strat: Dict,
    mode: str,
    bars_5m: Dict[str, pd.DataFrame],
    store_1m: Lazy1mStore,
    cfg: Dict,
    n_total: int,
    trial_daily_std: float,
) -> Dict:
    gates, evo_cfg, exec_cfg = cfg["kill_gates"], cfg["evolution"], cfg["execution"]
    mode_cfg = cfg["modes"][mode]
    expr = strat["dsl_entry"]
    direction = "long" if mode == "cnc_swing" else strat.get("direction", "long")
    exit_mode = strat.get("exit_mode", "fixed_bracket")
    if exit_mode not in ("fixed_bracket", "atr_trail", "breakeven_trail"):
        exit_mode = "fixed_bracket"

    if mode == "cnc_swing":
        stop_atr = float(np.clip(strat["stop_atr_mult"] * 0.5, 0.5, 2.0))
        target_atr = float(np.clip(strat["target_atr_mult"] * 0.6, 1.2, 4.0))
    else:
        stop_atr = float(np.clip(strat["stop_atr_mult"] * 0.7, 0.8, 2.5))
        target_atr = float(np.clip(strat["target_atr_mult"] * 0.8, 1.5, 4.5))

    hb = mode_cfg["hold_days_bounds"]
    hold_days = 0 if mode == "mis_intraday" else int(np.clip(strat.get("hold_days", 3), hb[0], hb[1]))

    sid = hashlib.sha1(f"{mode}|{direction}|{exit_mode}|{expr}|{stop_atr:.2f}|{target_atr:.2f}|{hold_days}".encode()).hexdigest()[:12]
    res = {
        "strategy_id": sid, "mode": mode, "direction": direction, "exit_mode": exit_mode,
        "thesis": strat.get("thesis", ""), "dsl_entry": expr,
        "stop_atr_mult": stop_atr, "target_atr_mult": target_atr, "hold_days": hold_days,
        "fitness": -999.0, "status": "FAIL", "fail_reason": "",
        "trades": 0, "folds_pos": 0, "pf_base": 0.0, "pf_stress_2x": 0.0,
        "wf_sharpe": 0.0, "wf_calmar": 0.0, "max_dd": 1.0, "dsr": 0.0,
        "micro_retention_1m": 0.0, "n_total_trials": n_total,
    }

    try:
        _, dsl_params = validate_dsl(expr, max_numeric_params=3)
    except DSLValidationError as exc:
        res["fail_reason"] = f"INVALID_DSL:{str(exc)[:40]}"
        return res

    k_params = dsl_params + 2
    if k_params > gates["max_active_params"]:
        res["fail_reason"] = "FAIL_PARAM_CAP"
        return res

    trades = _simulate_dsl_5m(expr, mode, direction, exit_mode, stop_atr, target_atr, hold_days, bars_5m, cfg)
    res["trades"] = len(trades)
    if len(trades) < gates["min_trades_total"]:
        res["fail_reason"] = "FAIL_MIN_TRADES"
        return res

    base_c, stress_c = mode_cfg["base_cost_bps"], mode_cfg["stress_cost_bps"]
    pf_base = _profit_factor((trades["gross_ret"] - base_c / 10000.0).to_numpy())
    pf_stress = _profit_factor((trades["gross_ret"] - stress_c / 10000.0).to_numpy())

    folds = np.array_split(np.sort(trades["entry_date"].unique()), exec_cfg["cv_folds"])
    folds_pos = sum(
        1 for fd in folds
        if len(fd) > 0 and (trades[(trades["entry_date"] >= fd[0]) & (trades["exit_date"] <= fd[-1])]["gross_ret"] - base_c / 10000.0).mean() > 0
    )
    res.update({"folds_pos": folds_pos, "pf_base": round(pf_base, 4), "pf_stress_2x": round(pf_stress, 4)})

    if folds_pos < gates["min_positive_folds"]:
        res["fail_reason"] = "FAIL_FOLD_STABILITY"
        return res
    if pf_stress < gates["min_stress_pf"]:
        res["fail_reason"] = "FAIL_STRESS_2X"
        return res

    micro_ret = _lazy_micro_verify_1m(trades, store_1m, base_c)
    res["micro_retention_1m"] = round(micro_ret, 4)
    if micro_ret < gates["min_micro_1m_retention"]:
        res["fail_reason"] = "FAIL_1M_MICRO"
        return res

    # Gate 6: ±15% Parameter Fragility Gate
    if not _check_param_fragility(expr, mode, direction, exit_mode, stop_atr, target_atr, hold_days, bars_5m, cfg, pf_stress):
        res["fail_reason"] = "FAIL_FRAGILE_CLIFF"
        return res

    feats = ["rvol", "atr_pct", "dist_vwap", "minute_of_day", "breadth_ratio", "nifty_ret_1d"]
    split_dt = pd.Timestamp(cfg["splits"]["evolve_end"])
    emb_dt = split_dt + pd.Timedelta(days=exec_cfg["embargo_trading_days"])
    tr_df = trades[trades["exit_date"] <= split_dt].dropna(subset=feats)
    wf_df = trades[trades["entry_date"] > emb_dt].dropna(subset=feats)

    if evo_cfg["use_meta_labeling"] and len(tr_df) >= 80 and len(wf_df) >= 20:
        y = ((tr_df["gross_ret"] - base_c / 10000.0) > 0).astype(int)
        if y.nunique() == 2:
            clf = lgb.LGBMClassifier(n_estimators=60, max_depth=3, num_leaves=7, learning_rate=0.05, min_child_samples=20, random_state=42, verbose=-1)
            clf.fit(tr_df[feats], y)
            probs = clf.predict_proba(wf_df[feats])[:, 1]
            filt = wf_df[probs >= evo_cfg["meta_prob_threshold"]]
            if len(filt) >= 15:
                wf_df = filt

    if len(wf_df) < 15:
        res["fail_reason"] = "FAIL_WF_TRADES"
        return res

    daily_wf, wf_sh, wf_cal, max_dd = _daily_metrics(wf_df, base_c, exec_cfg["max_concurrent_positions"])
    dsr_val = _dsr(daily_wf, n_total, trial_daily_std)
    occam = 1.0 - evo_cfg["occam_penalty_per_param"] * k_params
    dd_pen = evo_cfg["max_dd_penalty_lambda"] * max(0.0, max_dd - evo_cfg["max_dd_threshold"])
    fitness = dsr_val * min(wf_sh, 2.0 * wf_cal) * occam - dd_pen

    res.update(
        {
            "fitness": round(float(fitness), 4),
            "status": "PASS" if fitness > 0 else "FAIL",
            "fail_reason": "" if fitness > 0 else "FAIL_NEG_FITNESS",
            "wf_sharpe": round(wf_sh, 4), "wf_calmar": round(wf_cal, 4),
            "max_dd": round(max_dd, 4), "dsr": round(dsr_val, 4),
        }
    )
    return res
