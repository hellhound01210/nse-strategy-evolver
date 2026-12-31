import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
import yaml

from engine.data_loader import Lazy1mStore, load_5m_bundle
from engine.evaluator import _daily_metrics, _lazy_micro_verify_1m, _profit_factor, _simulate_dsl_5m
from engine.primitives import assert_zero_lookahead, build_all_primitives


def send_telegram(msg: str) -> None:
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_ID")
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"},
            timeout=15,
        )
    except Exception as exc:
        print(f"[TELEGRAM] Error: {exc}")


def _niftybees_benchmark(bars_5m: Dict[str, pd.DataFrame], oos_start: pd.Timestamp) -> Dict[str, float]:
    col = next((k for k in bars_5m if "NIFTYBEES" in k), None)
    if col is None:
        return {"niftybees_sharpe": 0.0, "niftybees_max_dd": 0.0}
    df = bars_5m[col]
    daily_px = df.groupby("date")["close"].last().sort_index()
    daily_px = daily_px[daily_px.index >= oos_start]
    rets = daily_px.pct_change().dropna()
    if len(rets) < 15 or rets.std() <= 1e-12:
        return {"niftybees_sharpe": 0.0, "niftybees_max_dd": 0.0}
    sharpe = float((rets.mean() / rets.std()) * np.sqrt(252.0))
    eq = (1.0 + rets).cumprod()
    max_dd = float(abs(((eq / eq.cummax()) - 1.0).min()))
    return {"niftybees_sharpe": round(sharpe, 4), "niftybees_max_dd": round(max_dd, 4)}


def audit_champion(
    mode: str,
    cfg: Dict,
    bars_5m: Dict[str, pd.DataFrame],
    store_1m: Lazy1mStore,
    state_dir: Path,
) -> Dict:
    hof_path = state_dir / f"hall_of_fame_{mode}.json"
    if not hof_path.exists():
        raise FileNotFoundError(f"No Hall of Fame file found at {hof_path}")
    hof = json.loads(hof_path.read_text())
    if not hof or hof.get("status") != "PASS":
        raise ValueError(f"No passing Hall of Fame champion exists yet for '{mode}'.")

    mode_cfg = cfg["modes"][mode]
    exec_cfg = cfg["execution"]
    evo_cfg = cfg["evolution"]
    oos_start = pd.Timestamp(cfg["splits"]["sealed_oos_start"])
    embargo_end = oos_start + pd.Timedelta(days=exec_cfg["embargo_trading_days"])

    # Simulate across full timeline so HTF structures/ATR warm up causally
    all_trades = _simulate_dsl_5m(
        expr=hof["dsl_entry"],
        mode=mode,
        stop_atr=float(hof["stop_atr_mult"]),
        target_atr=float(hof["target_atr_mult"]),
        hold_days=int(hof["hold_days"]),
        bars_5m=bars_5m,
        cfg=cfg,
    )
    if all_trades.empty:
        raise RuntimeError("Champion produced 0 trades on full dataset.")

    base_c, stress_c = mode_cfg["base_cost_bps"], mode_cfg["stress_cost_bps"]
    feats = ["rvol", "atr_pct", "dist_vwap", "minute_of_day", "breadth_ratio", "nifty_ret_1d"]

    # Strictly fit meta-labeler on pre-2025 trades only (zero OOS leakage)
    pre_oos = all_trades[all_trades["exit_date"] < oos_start].dropna(subset=feats)
    oos_trades = all_trades[all_trades["entry_date"] >= embargo_end].dropna(subset=feats)

    meta_applied = False
    if evo_cfg["use_meta_labeling"] and len(pre_oos) >= 80 and len(oos_trades) >= 15:
        y = ((pre_oos["gross_ret"] - base_c / 10000.0) > 0).astype(int)
        if y.nunique() == 2:
            clf = lgb.LGBMClassifier(
                n_estimators=60, max_depth=3, num_leaves=7, learning_rate=0.05,
                min_child_samples=20, random_state=42, verbose=-1,
            )
            clf.fit(pre_oos[feats], y)
            probs = clf.predict_proba(oos_trades[feats])[:, 1]
            filt = oos_trades[probs >= evo_cfg["meta_prob_threshold"]]
            if len(filt) >= 15:
                oos_trades = filt
                meta_applied = True

    if len(oos_trades) < 15:
        verdict = "REJECT_OOS_LOW_TRADES"
        report = {
            "audited_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode, "strategy_id": hof["strategy_id"], "dsl_entry": hof["dsl_entry"],
            "oos_trades": len(oos_trades), "verdict": verdict,
        }
        return report

    pf_base = _profit_factor((oos_trades["gross_ret"] - base_c / 10000.0).to_numpy())
    pf_stress = _profit_factor((oos_trades["gross_ret"] - stress_c / 10000.0).to_numpy())
    _, oos_sharpe, oos_calmar, oos_max_dd = _daily_metrics(oos_trades, base_c, exec_cfg["max_concurrent_positions"])
    oos_1m_ret = _lazy_micro_verify_1m(oos_trades, store_1m, base_c)
    bench = _niftybees_benchmark(bars_5m, oos_start)

    passed = (
        pf_stress >= cfg["kill_gates"]["min_stress_pf"]
        and oos_1m_ret >= cfg["kill_gates"]["min_micro_1m_retention"]
        and oos_sharpe > 0.50
        and oos_max_dd <= 0.25
    )

    return {
        "audited_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "strategy_id": hof["strategy_id"],
        "thesis": hof.get("thesis", ""),
        "dsl_entry": hof["dsl_entry"],
        "meta_applied": meta_applied,
        "oos_trades": len(oos_trades),
        "oos_pf_base": round(pf_base, 4),
        "oos_pf_stress_2x": round(pf_stress, 4),
        "oos_sharpe": round(oos_sharpe, 4),
        "oos_calmar": round(oos_calmar, 4),
        "oos_max_dd": round(oos_max_dd, 4),
        "oos_1m_retention": round(oos_1m_ret, 4),
        **bench,
        "verdict": "GRADUATE_TO_PAPER" if passed else "REJECT_OOS",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cnc_swing", "mis_intraday"], required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("config/evolver_config.yml").read_text())
    ds = cfg["data_sources"]
    state_dir = Path(ds["state_dir"])

    raw_5m = load_5m_bundle(ds["cache_5m_url"], ds["local_data_dir"], cfg["splits"]["wf_val_end"], unlock_oos=True)
    assert_zero_lookahead(raw_5m[next(iter(raw_5m))])
    bars_5m, _ = build_all_primitives(raw_5m)
    del raw_5m
    store_1m = Lazy1mStore(ds["cache_1m_url"], ds["local_data_dir"], cfg["splits"]["wf_val_end"], unlock_oos=True)

    report = audit_champion(args.mode, cfg, bars_5m, store_1m, state_dir)

    # Append to permanent OOS vault access log (tracks snooping count honestly)
    log_path = state_dir / "oos_audit_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    log.append(report)
    log_path.write_text(json.dumps(log, indent=2))

    print("\n=== SEALED 2025-2026 OOS VAULT AUDIT ===")
    print(json.dumps(report, indent=2))

    msg = (
        f"*Sealed OOS Vault Audit ({args.mode})*\n"
        f"Verdict: `{report['verdict']}` (Vault Opens: `{len(log)}`)\n"
        f"ID: `{report['strategy_id']}`\n"
        f"DSL: `{report['dsl_entry']}`\n"
        f"OOS Trades: `{report['oos_trades']}` | PF (Base/2x): `{report.get('oos_pf_base', 0)} / {report.get('oos_pf_stress_2x', 0)}`\n"
        f"OOS Sharpe/Calmar: `{report.get('oos_sharpe', 0)} / {report.get('oos_calmar', 0)}` | MaxDD: `{report.get('oos_max_dd', 0)}`\n"
        f"1m Retention: `{report.get('oos_1m_retention', 0)}` | NIFTYBEES Sharpe: `{report.get('niftybees_sharpe', 0)}`"
    )
    send_telegram(msg)


if __name__ == "__main__":
    main()
