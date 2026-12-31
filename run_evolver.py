import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import requests
import yaml

from engine.data_loader import load_parquet_bundle, precompute_features
from engine.evaluator import evaluate_genome
from engine.genome import StrategyGenome, crossover, mutate_genome, random_genome


def send_telegram(message: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_ID")
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
            timeout=15,
        )
    except Exception as exc:
        print(f"[TELEGRAM] Failed: {exc}")


def load_state(state_dir: Path, mode: str) -> tuple[pd.DataFrame, List[Dict], Dict]:
    state_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = state_dir / f"ledger_{mode}.parquet"
    pop_path = state_dir / f"population_{mode}.json"
    hof_path = state_dir / f"hall_of_fame_{mode}.json"

    ledger = pd.read_parquet(ledger_path) if ledger_path.exists() else pd.DataFrame()
    pop = json.loads(pop_path.read_text()) if pop_path.exists() else []
    hof = json.loads(hof_path.read_text()) if hof_path.exists() else {}
    return ledger, pop, hof


def save_state(state_dir: Path, mode: str, ledger: pd.DataFrame, pop: List[Dict], hof: Dict) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(state_dir / f"ledger_{mode}.parquet", index=False)
    (state_dir / f"population_{mode}.json").write_text(json.dumps(pop, indent=2))
    (state_dir / f"hall_of_fame_{mode}.json").write_text(json.dumps(hof, indent=2))


def dict_to_genome(d: Dict) -> StrategyGenome:
    return StrategyGenome(
        mode=d["mode"],
        family=d["family"],
        regime_filter=d["regime_filter"],
        rvol_min=float(d["rvol_min"]),
        stop_atr_mult=float(d["stop_atr_mult"]),
        target_atr_mult=float(d["target_atr_mult"]),
        entry_cutoff_hhmm=int(d["entry_cutoff_hhmm"]),
        hold_days=int(d["hold_days"]),
    )


def run_mode(
    mode: str,
    generations: int,
    cfg: Dict,
    bars_5m: Dict[str, pd.DataFrame],
    bars_1m: Dict[str, pd.DataFrame],
    regime_df: pd.DataFrame,
) -> None:
    state_dir = Path(cfg["data_sources"]["state_dir"])
    evo_cfg = cfg["evolution"]
    hold_bounds = cfg["modes"][mode]["hold_days_bounds"]
    rng = random.Random()

    ledger, saved_pop, hof = load_state(state_dir, mode)
    seen_ids = set(ledger["genome_id"].tolist()) if not ledger.empty else set()
    n_total = len(ledger)

    # Seed or reload population
    population: List[StrategyGenome] = [dict_to_genome(d) for d in saved_pop]
    while len(population) < evo_cfg["population_size"]:
        population.append(random_genome(mode, hold_bounds, rng))

    best_prior_fitness = float(hof.get("fitness", -999.0))
    new_rows = []

    for gen in range(1, generations + 1):
        print(f"\n[{mode.upper()}] === Generation {gen}/{generations} (N_total={n_total}) ===")
        scored = []
        trial_daily_std = (
            float(ledger["wf_sharpe"].std() / np.sqrt(252.0))
            if (not ledger.empty and len(ledger) >= 10)
            else 0.03
        )

        for g in population:
            gid = g.genome_id()
            if gid in seen_ids:
                prev = ledger[ledger["genome_id"] == gid].iloc[-1].to_dict()
                scored.append((g, prev))
                continue

            n_total += 1
            res = evaluate_genome(g, bars_5m, bars_1m, regime_df, cfg, n_total, trial_daily_std)
            res["evaluated_utc"] = datetime.now(timezone.utc).isoformat()
            seen_ids.add(gid)
            new_rows.append(res)
            scored.append((g, res))
            print(
                f"  {gid} | {g.family:12s} | {res['status']:4s} ({res['fail_reason']:18s}) "
                f"| Fit={res['fitness']:7.3f} | PF2x={res['pf_stress_2x']:.2f} | Trades={res['trades']}"
            )

        # Rank population by fitness
        scored.sort(key=lambda x: x[1]["fitness"], reverse=True)
        top_genome, top_res = scored[0]

        if top_res["status"] == "PASS" and top_res["fitness"] > best_prior_fitness:
            best_prior_fitness = top_res["fitness"]
            hof = top_res
            msg = (
                f"*New Hall of Fame Champion ({mode})*\n"
                f"ID: `{top_res['genome_id']}` | Family: `{top_res['family']}`\n"
                f"Fitness: `{top_res['fitness']}` | DSR: `{top_res['dsr']}`\n"
                f"WF Sharpe: `{top_res['wf_sharpe']}` | WF Calmar: `{top_res['wf_calmar']}`\n"
                f"PF (Base / 2x): `{top_res['pf_base']} / {top_res['pf_stress_2x']}`\n"
                f"1m Retention: `{top_res['micro_retention_1m']}` | Trials: `{top_res['n_total_trials']}`"
            )
            send_telegram(msg)

        # Build next generation: Elites + Crossover/Mutations + Fresh Explorers
        elites = [g for g, _ in scored[: evo_cfg["elite_count"]]]
        next_pop = list(elites)
        while len(next_pop) < evo_cfg["population_size"] - 2:
            p1, p2 = rng.sample(elites, 2) if len(elites) >= 2 else (elites[0], elites[0])
            child = crossover(p1, p2, rng)
            child = mutate_genome(child, hold_bounds, evo_cfg["mutation_rate"], rng)
            next_pop.append(child)
        while len(next_pop) < evo_cfg["population_size"]:
            next_pop.append(random_genome(mode, hold_bounds, rng))
        population = next_pop

    if new_rows:
        ledger = pd.concat([ledger, pd.DataFrame(new_rows)], ignore_index=True)

    save_state(state_dir, mode, ledger, [g.to_dict() for g in population], hof)
    print(f"[{mode.upper()}] Saved state: total trials={len(ledger)}, HOF fitness={hof.get('fitness', 'NONE')}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cnc_swing", "mis_intraday", "both"], default="both")
    parser.add_argument("--generations", type=int, default=2)
    parser.add_argument("--unlock-oos-vault", action="store_true", help="Manual OOS audit only")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("config/evolver_config.yml").read_text())
    ds = cfg["data_sources"]
    cutoff = cfg["splits"]["wf_val_end"]

    raw_5m = load_parquet_bundle(ds["cache_5m_url"], ds["local_data_dir"], "nifty200_5m", cutoff, args.unlock_oos_vault)
    raw_1m = load_parquet_bundle(ds["cache_1m_url"], ds["local_data_dir"], "nifty_1m", cutoff, args.unlock_oos_vault)
    bars_5m, regime_df = precompute_features(raw_5m)

    modes = ["cnc_swing", "mis_intraday"] if args.mode == "both" else [args.mode]
    for m in modes:
        run_mode(m, args.generations, cfg, bars_5m, raw_1m, regime_df)


if __name__ == "__main__":
    main()
