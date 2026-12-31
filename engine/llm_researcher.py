import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from engine.primitives import PRIMITIVE_COLUMNS


class GeminiWaterfallClient:
    """Error-code-routed free-tier waterfall: 3.8-flash -> 3.6-flash -> 3.5-flash-lite -> 3.1-flash-lite."""

    def __init__(self, models: List[str], max_retries_transient: int = 2, rpm_wait_seconds: int = 45):
        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.models = list(models)
        self.dead_models = set()
        self.warnings: List[str] = []
        self.max_retries_transient = max_retries_transient
        self.rpm_wait_seconds = rpm_wait_seconds

    def generate_json(self, prompt: str, response_schema: Dict[str, Any]) -> Tuple[Optional[Dict], str]:
        if not self.api_key:
            return None, "NO_API_KEY"

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.65,
                "responseMimeType": "application/json",
                "responseSchema": response_schema,
            },
        }

        for model in self.models:
            if model in self.dead_models:
                continue
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.api_key}"
            rpm_retried = False
            transient_attempts = 0

            while True:
                try:
                    resp = requests.post(url, json=payload, timeout=90)
                except requests.RequestException as exc:
                    transient_attempts += 1
                    if transient_attempts <= self.max_retries_transient:
                        wait_s = (8 * transient_attempts) + random.uniform(1, 4)
                        print(f"[LLM] {model} network error ({exc}); retrying in {wait_s:.1f}s")
                        time.sleep(wait_s)
                        continue
                    print(f"[LLM] {model} failed after retries; bouncing to next model.")
                    break

                code = resp.status_code
                body_text = resp.text[:400].lower()

                if code == 200:
                    try:
                        text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                        text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                        return json.loads(text), model
                    except Exception as exc:
                        print(f"[LLM] {model} malformed JSON ({exc}); bouncing.")
                        break

                if code in (404, 403):
                    self.dead_models.add(model)
                    self.warnings.append(f"Model `{model}` returned HTTP {code} (deprecated/restricted); skipped.")
                    print(f"[LLM] {model} returned HTTP {code}; marking dead and bouncing immediately.")
                    break

                if code == 429:
                    is_daily = any(k in body_text for k in ("per day", "rpd", "daily", "quota exceeded for quota metric"))
                    if is_daily or rpm_retried:
                        print(f"[LLM] {model} 429 exhausted (daily={is_daily}); bouncing immediately.")
                        break
                    rpm_retried = True
                    retry_after = int(resp.headers.get("Retry-After", self.rpm_wait_seconds))
                    wait_s = min(65, max(20, retry_after))
                    print(f"[LLM] {model} 429 RPM limit; waiting {wait_s}s then retrying once.")
                    time.sleep(wait_s)
                    continue

                if code in (500, 502, 503, 504):
                    transient_attempts += 1
                    if transient_attempts <= self.max_retries_transient:
                        wait_s = (8 if transient_attempts == 1 else 20) + random.uniform(1, 5)
                        print(f"[LLM] {model} HTTP {code} busy; sleeping {wait_s:.1f}s")
                        time.sleep(wait_s)
                        continue
                    print(f"[LLM] {model} still busy ({code}); bouncing.")
                    break

                print(f"[LLM] {model} HTTP {code}; bouncing.")
                break

        return None, "LLM_FALLBACK_LOCAL"


def _build_digest(notebook: List[Dict], ledger: pd.DataFrame) -> str:
    proven = [x for x in notebook if x.get("verdict") == "PROVEN_EDGE"][-10:]
    promising_research = [
        {
            "question": x.get("question"),
            "dsl_condition": x.get("dsl_condition"),
            "fwd_1d_bps": x.get("fwd_1d_bps"),
            "folds_aligned": x.get("folds_aligned"),
            "events": x.get("events"),
        }
        for x in notebook
        if x.get("verdict") == "NO_EDGE" and x.get("folds_aligned", 0) >= 4 and x.get("events", 0) >= 100
    ][-8:]
    busted = [
        x.get("question")
        for x in notebook
        if x.get("verdict") in ("NO_EDGE", "INSUFFICIENT_DATA") and x.get("folds_aligned", 0) < 4
    ][-10:]

    fail_counts = (
        ledger["fail_reason"].value_counts().head(5).to_dict()
        if (not ledger.empty and "fail_reason" in ledger.columns)
        else {}
    )

    top_strats = []
    if not ledger.empty:
        valid = ledger[ledger["trades"] >= 120] if "trades" in ledger.columns else ledger
        pool = valid if not valid.empty else ledger
        cols = [
            c for c in (
                "strategy_id", "direction", "exit_mode", "dsl_entry", "stop_atr_mult",
                "target_atr_mult", "hold_days", "fitness", "pf_base", "pf_stress_2x",
                "folds_pos", "trades", "fail_reason",
            )
            if c in pool.columns
        ]
        top_strats = (
            pool.sort_values(by=["fitness", "pf_stress_2x", "pf_base"], ascending=[False, False, False])[cols]
            .head(6)
            .to_dict(orient="records")
        )

    return json.dumps(
        {
            "proven_market_laws": proven,
            "consistent_fold_tilts_to_combine": promising_research,
            "busted_myths_do_not_repeat": busted,
            "top_failure_reasons": fail_counts,
            "top_strategies_and_near_misses": top_strats,
        },
        indent=1,
    )


def propose_research_questions(
    client: GeminiWaterfallClient, notebook: List[Dict], count: int
) -> Tuple[List[Dict], str]:
    schema = {
        "type": "OBJECT",
        "properties": {
            "experiments": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "question": {"type": "STRING"},
                        "dsl_condition": {"type": "STRING"},
                        "direction": {"type": "STRING", "enum": ["long", "short"]},
                    },
                    "required": ["question", "dsl_condition", "direction"],
                },
            }
        },
        "required": ["experiments"],
    }
    tested = [x.get("dsl_condition") for x in notebook[-25:]]
    prompt = (
        f"You are an unbiased quantitative researcher studying 5-year NSE NIFTY 200 intraday & swing price action.\n"
        f"Allowed causal primitive columns ONLY: {list(PRIMITIVE_COLUMNS)}\n"
        f"Note: Event columns (bos_*, choch_*, conf_rev_*, sweep_*) are 30-minute causal recency flags (1 if triggered in last 6 bars). "
        f"rs_rank_5d is the stock's 5-day cross-sectional relative strength percentile [0.0, 1.0].\n"
        f"Already tested conditions (do not repeat): {tested}\n"
        f"Propose {count} NEW atomic, falsifiable market-structure experiments using Python bitwise & / | and "
        f"parenthesized comparisons (<= 3 numeric thresholds)."
    )
    res, model_used = client.generate_json(prompt, schema)
    if res and "experiments" in res:
        return res["experiments"][:count], model_used

    fallback = [
        {"question": "1H support touch in 1H uptrend among top RS leaders", "dsl_condition": "(dist_sup_1h <= 0.6) & (trend_1h == 1) & (rs_rank_5d >= 0.7)", "direction": "long"},
        {"question": "Confirmed bullish reversal (CHoCH+HL) on 15m", "dsl_condition": "(conf_rev_bull_15m == 1) & (rvol >= 1.4)", "direction": "long"},
        {"question": "1H supply zone tap + sweep high on weak RS laggards", "dsl_condition": "(in_supply_1h == 1) & (sweep_high_5m == 1) & (rs_rank_5d <= 0.3)", "direction": "short"},
    ]
    return fallback[:count], model_used


def propose_dsl_strategies(
    client: GeminiWaterfallClient,
    mode: str,
    notebook: List[Dict],
    ledger: pd.DataFrame,
    count: int,
    hold_bounds: List[int],
) -> Tuple[List[Dict], str]:
    allowed_dirs = ["long"] if mode == "cnc_swing" else ["long", "short"]
    schema = {
        "type": "OBJECT",
        "properties": {
            "strategies": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "thesis": {"type": "STRING"},
                        "direction": {"type": "STRING", "enum": allowed_dirs},
                        "exit_mode": {"type": "STRING", "enum": ["fixed_bracket", "atr_trail", "breakeven_trail"]},
                        "dsl_entry": {"type": "STRING"},
                        "stop_atr_mult": {"type": "NUMBER"},
                        "target_atr_mult": {"type": "NUMBER"},
                        "hold_days": {"type": "INTEGER"},
                    },
                    "required": ["thesis", "direction", "exit_mode", "dsl_entry", "stop_atr_mult", "target_atr_mult", "hold_days"],
                },
            }
        },
        "required": ["strategies"],
    }
    digest = _build_digest(notebook, ledger)
    dir_note = "LONG ONLY (Indian CNC equity delivery)." if mode == "cnc_swing" else "LONG or SHORT (NSE MIS intraday)."
    prompt = (
        f"You are an unbiased quant strategy designer for NSE NIFTY 200 ({mode} — {dir_note}).\n"
        f"Allowed causal primitive columns ONLY: {list(PRIMITIVE_COLUMNS)}\n"
        f"Note: Event columns (bos_*, choch_*, conf_rev_*, sweep_*) are 30-minute causal recency flags. "
        f"Portfolio enforces a strict 5-slot cap prioritized by rs_rank_5d.\n"
        f"Research & Near-Miss Digest:\n{digest}\n\n"
        f"Invent {count} distinct strategies using ONLY allowed columns with bitwise & / | and parentheses. "
        f"Half should REFINE the highest pf_stress_2x & pf_base near-misses in top_strategies_and_near_misses "
        f"(testing atr_trail or breakeven_trail exits and sharper filters to reach pf_stress_2x >= 1.05 across >= 4/5 folds); "
        f"half should explore fresh combinations from proven_market_laws and consistent_fold_tilts_to_combine. "
        f"Rules: <= 3 numeric thresholds inside dsl_entry (total active params <= 5 including stop/target), "
        f"stop_atr_mult in [1.2, 3.5], target_atr_mult in [2.0, 6.0], hold_days in {hold_bounds}."
    )
    res, model_used = client.generate_json(prompt, schema)
    if res and "strategies" in res:
        return res["strategies"][:count], model_used

    rng = random.Random()
    hold = 0 if mode == "mis_intraday" else rng.randint(hold_bounds[0], hold_bounds[1])
    fallback = [
        {"thesis": "Fallback: 1H FVG + 5m sweep + RS leaders", "direction": "long", "exit_mode": "atr_trail", "dsl_entry": "(in_bull_fvg_1h == 1) & (sweep_low_5m == 1) & (rs_rank_5d >= 0.7)", "stop_atr_mult": 1.8, "target_atr_mult": 4.2, "hold_days": hold},
        {"thesis": "Fallback: 1D support + 15m confirmed reversal", "direction": "long", "exit_mode": "breakeven_trail", "dsl_entry": "(dist_sup_1d <= 1.0) & (conf_rev_bull_15m == 1) & (rvol >= 1.3)", "stop_atr_mult": 2.0, "target_atr_mult": 4.5, "hold_days": hold},
        {"thesis": "Fallback: 1H demand zone + 1H uptrend", "direction": "long", "exit_mode": "fixed_bracket", "dsl_entry": "(in_demand_1h == 1) & (trend_1h == 1) & (rs_rank_5d >= 0.6)", "stop_atr_mult": 1.6, "target_atr_mult": 3.8, "hold_days": hold},
    ]
    return fallback[:count], model_used
