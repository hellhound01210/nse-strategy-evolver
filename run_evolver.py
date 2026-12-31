import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

from engine.data_loader import Lazy1mStore, load_5m_bundle
from engine.evaluator import evaluate_dsl_strategy, run_event_study
from engine.llm_researcher import GeminiWaterfallClient, propose_dsl_strategies, propose_research_questions
from engine.primitives import assert_zero_lookahead, build_all_primitives


def send_telegram(msg: str) -> None:
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_ID")
    if not token or not chat_id:
        print("[TELEGRAM] Skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_ID missing.")
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "parse_mode": "Markdown"},
            timeout=15,
        )
        if r.status_code != 200:
            print(f"[TELEGRAM] HTTP {r.status_code}: {r.text[:200]}")
        else:
            print("[TELEGRAM] Message sent successfully.")
    except Exception as exc:
        print(f"[TELEGRAM] Error: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cnc_swing", "mis_intraday", "both"], default="both")
    ap.add_argument("--unlock-oos-vault", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("config/evolver_config.yml").read_text())
    ds, llm_cfg = cfg["data_sources"], cfg["llm"]
    state_dir = Path(ds["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    cutoff = cfg["splits"]["wf_val_end"]

    raw_5m = load_5m_bundle(ds["cache_5m_url"], ds["local_data_dir"], cutoff, args.unlock_oos_vault)
    assert_zero_lookahead(raw_5m[next(iter(raw_5m))])

    bars_5m, _ = build_all_primitives(raw_5m)
    del raw_5m
    store_1m = Lazy1mStore(ds["cache_1m_url"], ds["local_data_dir"], cutoff, args.unlock_oos_vault)

    client = GeminiWaterfallClient(
        models=llm_cfg["waterfall_models"],
        max_retries_transient=llm_cfg["max_retries_transient"],
        rpm_wait_seconds=llm_cfg["rpm_wait_seconds"],
    )

    # Phase A: Autonomous Empirical Research Notebook
    nb_path = state_dir / "research_notebook.json"
    notebook = json.loads(nb_path.read_text()) if nb_path.exists() else []
    exps, res_model = propose_research_questions(client, notebook, llm_cfg["research_questions_per_run"])
    print(f"\n[PHASE A] Running {len(exps)} empirical experiments (source={res_model})")
    for exp in exps:
        ev = run_event_study(exp, bars_5m, cfg["execution"]["cv_folds"])
        ev["tested_utc"] = datetime.now(timezone.utc).isoformat()
        notebook.append(ev)
        print(f"  [{ev['verdict']:12s}] {ev['question']} | 1D={ev['fwd_1d_bps']} bps | Folds={ev['folds_aligned']}/5 | N={ev['events']}")
    nb_path.write_text(json.dumps(notebook, indent=2))

    # Phase B: Strategy Synthesis & Kill-Gate Evaluation
    modes = ["cnc_swing", "mis_intraday"] if args.mode == "both" else [args.mode]
    for mode in modes:
        l_path = state_dir / f"ledger_{mode}.parquet"
        h_path = state_dir / f"hall_of_fame_{mode}.json"
        ledger = pd.read_parquet(l_path) if l_path.exists() else pd.DataFrame()
        hof = json.loads(h_path.read_text()) if h_path.exists() else {}
        best_fit = float(hof.get("fitness", -999.0))
        n_total = len(ledger)
        trial_std = float(ledger["wf_sharpe"].std() / np.sqrt(252.0)) if len(ledger) >= 10 else 0.03

        cands, strat_model = propose_dsl_strategies(
            client, mode, notebook, ledger, llm_cfg["strategies_per_run"], cfg["modes"][mode]["hold_days_bounds"]
        )
        print(f"\n[PHASE B - {mode.upper()}] Evaluating {len(cands)} DSL strategies (source={strat_model})")
        new_rows = []
        for s in cands:
            n_total += 1
            res = evaluate_dsl_strategy(s, mode, bars_5m, store_1m, cfg, n_total, trial_std)
            res["llm_source"] = strat_model
            res["evaluated_utc"] = datetime.now(timezone.utc).isoformat()
            new_rows.append(res)
            print(f"  {res['strategy_id']} | {res['status']:4s} ({res['fail_reason']:20s}) | Fit={res['fitness']:7.3f} | PF2x={res['pf_stress_2x']:.2f} | N={res['trades']}")

            if res["status"] == "PASS" and res["fitness"] > best_fit:
                best_fit = res["fitness"]
                hof = res
                send_telegram(
                    f"*New Champion (`{mode}`)*\n"
                    f"DSL: `{res['dsl_entry']}`\n"
                    f"Fitness: `{res['fitness']}` | DSR: `{res['dsr']}`\n"
                    f"WF Sharpe/Calmar: `{res['wf_sharpe']} / {res['wf_calmar']}`\n"
                    f"PF (Base/2x): `{res['pf_base']} / {res['pf_stress_2x']}` | 1m Ret: `{res['micro_retention_1m']}`"
                )

        if new_rows:
            updated = pd.concat([ledger, pd.DataFrame(new_rows)], ignore_index=True)
            if len(updated) >= len(ledger):
                updated.to_parquet(l_path, index=False)
        h_path.write_text(json.dumps(hof, indent=2))

    # End-of-run summary sent on every run
    summary = [f"*NSE Evolver Run Complete* (Phase A: `{res_model}`)"]
    for ev in notebook[-len(exps):]:
        summary.append(
            f"• `{ev['verdict']}` | 1D `{ev['fwd_1d_bps']} bps` | Folds `{ev['folds_aligned']}/5` | N `{ev['events']}`"
        )
    for mode in modes:
        lp = state_dir / f"ledger_{mode}.parquet"
        if lp.exists():
            ldf = pd.read_parquet(lp)
            best_pf2 = float(ldf["pf_stress_2x"].max()) if not ldf.empty else 0.0
            passes = int((ldf["status"] == "PASS").sum()) if not ldf.empty else 0
            summary.append(f"• `{mode}`: Trials `{len(ldf)}` | Passes `{passes}` | Best PF2x `{best_pf2:.2f}`")
    if client.warnings:
        summary.append("*Model Warnings:*\n" + "\n".join(client.warnings))
    send_telegram("\n".join(summary))


if __name__ == "__main__":
    main()
