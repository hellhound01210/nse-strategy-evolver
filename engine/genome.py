import copy
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Dict, List

FAMILIES = ("orb_breakout", "vol_squeeze", "vwap_reclaim", "xsec_rs")
REGIME_FILTERS = ("none", "nifty_above_ema50", "breadth_gt_45")


@dataclass
class StrategyGenome:
    mode: str                 # "cnc_swing" or "mis_intraday"
    family: str               # Structural entry family
    regime_filter: str        # Market regime gate
    # Active numeric parameters (strictly <= 5)
    rvol_min: float           # [1.0, 3.0]
    stop_atr_mult: float      # [1.0, 3.5]
    target_atr_mult: float    # [1.5, 6.0]
    entry_cutoff_hhmm: int    # [1030, 1430]
    hold_days: int            # [2, 5] for CNC, 0 for MIS

    def active_param_count(self) -> int:
        # MIS fixes hold_days=0 (4 active params); CNC uses all 5
        return 4 if self.mode == "mis_intraday" else 5

    def genome_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["genome_id"] = self.genome_id()
        d["k_params"] = self.active_param_count()
        return d


def random_genome(mode: str, hold_bounds: List[int], rng: random.Random) -> StrategyGenome:
    hold = 0 if mode == "mis_intraday" else rng.randint(hold_bounds[0], hold_bounds[1])
    return StrategyGenome(
        mode=mode,
        family=rng.choice(FAMILIES),
        regime_filter=rng.choice(REGIME_FILTERS),
        rvol_min=round(rng.uniform(1.1, 2.6), 2),
        stop_atr_mult=round(rng.uniform(1.2, 3.0), 2),
        target_atr_mult=round(rng.uniform(2.0, 5.5), 2),
        entry_cutoff_hhmm=rng.choice([1030, 1130, 1230, 1330, 1415]),
        hold_days=hold,
    )


def mutate_genome(
    parent: StrategyGenome,
    hold_bounds: List[int],
    mutation_rate: float,
    rng: random.Random,
) -> StrategyGenome:
    g = copy.deepcopy(parent)
    if rng.random() < mutation_rate * 0.5:
        g.family = rng.choice(FAMILIES)
    if rng.random() < mutation_rate * 0.5:
        g.regime_filter = rng.choice(REGIME_FILTERS)
    if rng.random() < mutation_rate:
        g.rvol_min = round(min(3.0, max(1.0, g.rvol_min + rng.uniform(-0.35, 0.35))), 2)
    if rng.random() < mutation_rate:
        g.stop_atr_mult = round(min(3.5, max(1.0, g.stop_atr_mult + rng.uniform(-0.4, 0.4))), 2)
    if rng.random() < mutation_rate:
        g.target_atr_mult = round(min(6.0, max(1.5, g.target_atr_mult + rng.uniform(-0.6, 0.6))), 2)
    if rng.random() < mutation_rate:
        g.entry_cutoff_hhmm = rng.choice([1030, 1130, 1230, 1330, 1415])
    if g.mode == "cnc_swing" and rng.random() < mutation_rate:
        g.hold_days = rng.randint(hold_bounds[0], hold_bounds[1])
    if g.target_atr_mult <= g.stop_atr_mult * 1.1:
        g.target_atr_mult = round(min(6.0, g.stop_atr_mult * 1.4), 2)
    return g


def crossover(a: StrategyGenome, b: StrategyGenome, rng: random.Random) -> StrategyGenome:
    return StrategyGenome(
        mode=a.mode,
        family=a.family if rng.random() < 0.5 else b.family,
        regime_filter=a.regime_filter if rng.random() < 0.5 else b.regime_filter,
        rvol_min=a.rvol_min if rng.random() < 0.5 else b.rvol_min,
        stop_atr_mult=a.stop_atr_mult if rng.random() < 0.5 else b.stop_atr_mult,
        target_atr_mult=a.target_atr_mult if rng.random() < 0.5 else b.target_atr_mult,
        entry_cutoff_hhmm=a.entry_cutoff_hhmm if rng.random() < 0.5 else b.entry_cutoff_hhmm,
        hold_days=a.hold_days if rng.random() < 0.5 else b.hold_days,
    )
