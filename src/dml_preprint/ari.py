"""Reproducible single-strain wrapper and vectorized backend for Multiagent_ARI.

Transmission rules match upstream Multiagent_ARI identically, including RNG
call ordering. Only initialization, nested vaccination, seeds, and outcome
recording are adapted for factorial causal evaluation.
"""

from collections import defaultdict
import contextlib
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VENDOR_ARI = ROOT / "vendor/Multiagent_ARI"
if VENDOR_ARI.exists() and str(VENDOR_ARI) not in sys.path:
    sys.path.insert(0, str(VENDOR_ARI))

try:
    from simulation_influenza import Main as _UpstreamMain
    from simulation_influenza.tools.Preprocess import Preprocess as _UpstreamPreprocess
except ImportError:  # Upstream repo is optional when running numeric_run or offline tests.
    _UpstreamMain = None
    _UpstreamPreprocess = None


class Extinct(Exception):
    """Raised internally to fast-forward once active infections reach zero."""


if _UpstreamPreprocess is not None and _UpstreamMain is not None:

    class Init(_UpstreamPreprocess):
        """Deterministic pre-intervention population setup and nested vaccination."""

        def preprocess_data(self) -> None:
            super().preprocess_data()
            self.pool.data_current = self.pool.data_current.sort_index()

        def set_initial_values(self) -> bool:
            pool = self.pool
            data = pool.data_current
            rng = np.random.default_rng(pool.population_seed)
            u = rng.uniform(size=len(data))
            sus = u < pool.alpha_dic["H1N1"]
            data["susceptible_H1N1"] = sus.astype(int)
            data["infected"] = 0
            data["illness_day"] = 0
            # Seed cases are fixed before vaccination and identical across all four regimes.
            pool.seed_ids = rng.choice(
                data.index[sus], pool.infected_init_dic["H1N1"], replace=False
            )
            data.loc[pool.seed_ids, ["infected", "illness_day", "susceptible_H1N1"]] = [1, 3, 0]
            return True

        def vaccination(self) -> bool:
            pool = self.pool
            data = pool.data_current
            rng = np.random.default_rng(pool.vaccine_seed)
            # Independent uniform draw per agent yields nested coverage under CRN.
            u = rng.uniform(size=len(data))
            protected = np.zeros(len(data), bool)
            age_bins = [(0, 10), (11, 17), (18, 59), (60, 150)]
            for (low, hi), coverage in zip(age_bins, pool.coverage):
                if coverage < 0 or coverage > 1:
                    raise ValueError("Invalid vaccination coverage")
                protected |= (
                    (data.age.to_numpy() >= low)
                    & (data.age.to_numpy() <= hi)
                    & (u < coverage)
                )
            # All-or-none protection follows upstream mechanics, not empirical VE.
            data.loc[protected & ~data.index.isin(pool.seed_ids), "susceptible_H1N1"] = 0
            return True

        def init_infected(self) -> bool:
            return True

    class ResearchMain(_UpstreamMain):
        """Upstream Multiagent_ARI runner instrumented for factorial attack-rate logging."""

        def age_groups_params(self, age_groups: list[str], vaccined_fraction: list[float]) -> None:
            self.age_groups = age_groups
            self.vaccined_fraction = vaccined_fraction
            Init(self)
            self.ever = set(self.seed_ids)
            self.inc: list[int] = []
            self.active: list[int] = []

        def csv_from_dict(self, *args: Any) -> bool:
            return True

        def json_from_dict(self, *args: Any) -> bool:
            return True

        def main(self, number_seed: int) -> bool:
            try:
                return super().main(number_seed)
            except Extinct:
                return True

        def day(self, j: int, number_seed: int) -> Any:
            if not (self.data_current.infected.to_numpy() > 0).any():
                self.inc.extend([0] * (181 - j))
                self.active.extend([0] * (181 - j))
                raise Extinct()
            return super().day(j, number_seed)

        def current_infected(self, data_current: pd.DataFrame) -> tuple[Any, Any, Any]:
            hh, work, school = defaultdict(list), defaultdict(list), defaultdict(list)
            cols = ["sp_hh_id", "work_id", "age", "illness_day", "infected"]
            x = data_current.loc[data_current.illness_day > 2, cols].to_numpy()
            for hid, wid, age, day, strain in x:
                key = self.StrainForIndex(int(strain))
                hh[hid, key].append(day)
                if wid != 0:
                    (work if age > 17 else school)[wid, key].append(day)
            return hh, work, school

        def update_dict(
            self, key: Any, col_type: str, dict_id: dict, real_inf_results_dic: dict
        ) -> bool:
            current = {v for values in dict_id[key].values() for v in values}
            inf = [i for i in real_inf_results_dic[key] if i in current]
            for i, j in zip(self.data_current.loc[inf, col_type], inf):
                values = dict_id[key][int(i)]
                if j in values:
                    values.remove(j)
            return True

        def infected_info(self, j: int, number_seed: int) -> bool:
            d = self.data_current
            active = d.infected.to_numpy() > 0
            self.ever.update(d.index[active])
            self.inc.append(int((d.illness_day == 1).sum()))
            self.active.append(int(active.sum()))
            return True

else:

    class Init:  # pragma: no cover - requires optional vendor/Multiagent_ARI
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "vendor/Multiagent_ARI is not available; run scripts/fetch_data.py first."
            )

    class ResearchMain:  # pragma: no cover - requires optional vendor/Multiagent_ARI
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "vendor/Multiagent_ARI is not available; run scripts/fetch_data.py first."
            )


def scenarios(n: int, seed: int) -> list[dict[str, Any]]:
    """Sample n independent city epidemic scenarios and deterministic seed bundles."""
    rng = np.random.default_rng(seed)
    out: list[dict[str, Any]] = []
    for i in range(n):
        out.append(
            {
                "scenario_id": i,
                "alpha": float(rng.uniform(0.55, 0.9)),
                "lmbd": float(rng.uniform(0.12, 0.35)),
                "baseline_teen": float(rng.uniform(0, 0.15)),
                "baseline_old": float(rng.uniform(0, 0.2)),
                "initial": int(rng.integers(3, 11)),
                "population_seed": int(rng.integers(1, 2**30)),
                "seed_base": int(rng.integers(1, 2**30)),
            }
        )
    return out


def run_scenario(
    s: dict[str, Any],
    increment: float = 0.2,
    reps: int = 4,
    coupling: str = "common",
) -> tuple[list[dict[str, Any]], float]:
    """Run all four vaccination regimes via the upstream DataFrame wrapper."""
    start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for r in range(reps):
        for d in range(4):
            extra = 0 if coupling == "common" else d * 10007
            seed = int((s["seed_base"] + r * 1009 + extra) % (2**32 - 1))
            np.random.seed(seed)
            random.seed(seed)
            with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
                p = ResearchMain(["H1N1"], [s["initial"]], [s["alpha"]], s["lmbd"])
                p.population_seed = s["population_seed"]
                p.vaccine_seed = (s["seed_base"] + r * 7919 + extra) % (2**32 - 1)
                p.coverage = [
                    0,
                    s["baseline_teen"] + (d % 2) * increment,
                    0,
                    s["baseline_old"] + (d // 2) * increment,
                ]
                p.runs_params(1, [1, 180], "synthetic_sample_4000")
                p.age_groups_params(
                    ["0-10", "11-17", "18-59", "60-150"],
                    [v * 100 for v in p.coverage],
                )
                np.random.seed(seed)
                random.seed(seed)
                p.main(r)
            rows.append(
                {
                    **s,
                    "regime": d,
                    "replicate": r,
                    "increment": increment,
                    "coupling": coupling,
                    "epidemic_seed": seed,
                    "vaccine_seed": p.vaccine_seed,
                    "attack_rate": len(p.ever) / len(p.data_current),
                    "peak_incidence": max(p.inc),
                    "active_day180": p.active[-1],
                    "N": len(p.data_current),
                    "last_active_day": max(
                        (i + 1 for i, v in enumerate(p.active) if v), default=0
                    ),
                }
            )
    return rows, time.perf_counter() - start


def numeric_run(
    s: dict[str, Any],
    increment: float,
    r: int,
    d: int,
    coupling: str = "common",
    horizon: int = 180,
) -> dict[str, Any]:
    """Vectorized NumPy simulation matching upstream transitions and RNG sequence."""
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")

    frame = pd.read_csv(ROOT / "data_raw/ari_people.txt", sep="\t", index_col=0).sort_index()
    age = frame.age.to_numpy(int)
    hh = frame.sp_hh_id.to_numpy(int)
    work = frame.work_id.replace("X", "0").to_numpy(int)
    n_pop = len(frame)

    rng = np.random.default_rng(s["population_seed"])
    sus = rng.uniform(size=n_pop) < s["alpha"]
    seed_ids = rng.choice(np.flatnonzero(sus), s["initial"], replace=False)

    ill = np.zeros(n_pop, dtype=int)
    ill[seed_ids] = 3
    sus[seed_ids] = False
    ever = np.zeros(n_pop, bool)
    ever[seed_ids] = True

    extra = 0 if coupling == "common" else d * 10007
    seed = int((s["seed_base"] + r * 1009 + extra) % (2**32 - 1))
    vseed = (s["seed_base"] + r * 7919 + extra) % (2**32 - 1)
    v = np.random.default_rng(vseed).uniform(size=n_pop)
    cov = np.select(
        [(age >= 11) & (age <= 17), age >= 60],
        [
            s["baseline_teen"] + (d % 2) * increment,
            s["baseline_old"] + (d // 2) * increment,
        ],
        default=0.0,
    )
    sus[(v < cov) & ~ever] = False

    ids = np.arange(n_pop)
    masks = [np.ones(n_pop, bool), age > 17, age < 18]
    places = [hh, work, work]
    groups = [
        {val: ids[(arr == val) & mask] for val in np.unique(arr[mask])}
        for arr, mask in zip(places, masks)
    ]
    school_len = {
        val: int(np.sum((work == val) & (age < 18)))
        for val in np.unique(work[(age < 18) & (work != 0)])
    }

    caches = []
    for t, (arr, mask) in enumerate(zip(places, masks)):
        keys = arr[(ill > 0) & mask & ((arr != 0) if t else True)]
        caches.append({k: ids[(arr == k) & mask & sus].tolist() for k in keys})

    np.random.seed(seed)
    random.seed(seed)
    inc: list[int] = []
    active: list[int] = []
    profile = np.array([0.0, 0.0, 0.9, 0.9, 0.55, 0.3, 0.15, 0.05])

    for day in range(1, horizon + 1):
        if not (ill > 0).any():
            inc.extend([0] * (horizon + 1 - day))
            active.extend([0] * (horizon + 1 - day))
            break
        if (ill > 2).any():
            xr = np.random.rand(1000000)
            infectious: list[dict[int, list[int]]] = [
                defaultdict(list),
                defaultdict(list),
                defaultdict(list),
            ]
            for i in np.flatnonzero(ill > 2):
                infectious[0][hh[i]].append(ill[i])
                if work[i] != 0:
                    infectious[1 if age[i] > 17 else 2][work[i]].append(ill[i])

            new_by_place: list[int] = []
            for t in range(3):
                keys = list(infectious[t])
                random.shuffle(keys)
                new_t: list[int] = []
                for place in keys:
                    cache = caches[t]
                    if place not in cache:
                        members = groups[t].get(place, np.array([], int))
                        if t in (0, 1):
                            members = members[age[members] <= 100]
                        else:
                            members = members[(age[members] >= 7) & (age[members] <= 17)]
                        cache[place] = members[sus[members]].tolist()
                    candidates = np.array(cache[place], int)
                    length = len(candidates)
                    if not length:
                        continue
                    temp = profile[np.asarray(infectious[t][place], int) - 1]
                    if t == 2:
                        total = school_len[place]
                        pc = 8.5 / (total - 1) if 9.5 < total else 1
                        count = np.random.binomial(
                            total - 1, 1 - np.prod(1 - pc * s["lmbd"] * temp)
                        )
                    else:
                        probabilities = np.repeat(temp, length) * s["lmbd"]
                        count = int(np.sum(xr[: len(probabilities)] < probabilities))
                    chosen = np.random.choice(candidates, min(length, count), replace=False)
                    new_t.extend(chosen)
                new_by_place.extend(new_t)

            new_arr = np.unique(new_by_place).astype(int)
            if np.any(ever[new_arr]):
                raise AssertionError("Reinfection detected in single-strain model")
            sus[new_arr] = False
            ill[new_arr] = 1
            for t in range(3):
                present = {v for vals in caches[t].values() for v in vals}
                for i in new_arr:
                    if i in present:
                        vals = caches[t][places[t][i]]
                        if i in vals:
                            vals.remove(i)

        ever[ill > 0] = True
        inc.append(int(np.sum(ill == 1)))
        active.append(int(np.sum(ill > 0)))
        ill[ill > 0] += 1
        sus[ill > 8] = False
        ill[ill > 8] = 0

    return {
        **s,
        "regime": d,
        "replicate": r,
        "increment": increment,
        "coupling": coupling,
        "epidemic_seed": seed,
        "vaccine_seed": vseed,
        "attack_rate": float(ever.mean()),
        "peak_incidence": max(inc),
        "active_day180": active[179] if horizon >= 180 else None,
        "N": n_pop,
        "last_active_day": max((i + 1 for i, v in enumerate(active) if v), default=0),
        "active_end": active[-1],
        "horizon_days": horizon,
    }


def run_scenario_numeric(
    s: dict[str, Any],
    increment: float = 0.2,
    reps: int = 4,
    coupling: str = "common",
    horizon: int = 180,
) -> tuple[list[dict[str, Any]], float]:
    """Run all 4 regimes across reps replicates using the vectorized NumPy backend."""
    start = time.perf_counter()
    rows = [
        numeric_run(s, increment, r, d, coupling, horizon)
        for r in range(reps)
        for d in range(4)
    ]
    return rows, time.perf_counter() - start
