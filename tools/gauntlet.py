#!/usr/bin/env python3
"""Dynamic evaluation gauntlet + Nash pruning for the PLAN.md hyperparameter
spec (§2.3, §1).

The gauntlet is the active set of M decks that candidates race against. It is
drawn from a combatant pool (the downloaded benchmark decks) and maintained by
two forces:

* **Hall-of-Fame injection** — every ``hof_interval`` generations, a few of the
  highest-fitness evolved elites from distinct archive regions join the
  gauntlet (§2.3 step 1).
* **Nash-weight pruning** — the empirical payoff matrix over the gauntlet is
  turned into a Nash mixture with replicator dynamics; injected decks whose
  equilibrium weight is ~0 are dropped once the gauntlet exceeds its target
  size. Core (human benchmark) decks are never pruned (§2.3 step 3).

Stdlib + numpy only — no scipy. The Nash mixture is an explicit-Euler
replicator-dynamics integration. Everything here is pure (deck names, payoff
matrices): no engine, no database, so it is hermetically testable. The C2
persists the resulting member state.
"""

from __future__ import annotations

import numpy as np

# ── the baseline hyperparameter profile (PLAN.md spec §1) ───────────────────
# The compact profile (§3) is the same shape with different numbers; both
# resolve through SpecProfile. Values are the spec's defaults.
SPEC_BASELINE: dict = {
    "grid": (10, 10),               # MAP-Elites archive shape (100 cells)
    "gauntlet_size": 10,            # M — active gauntlet decks
    "prune_cap": 12,                # overflow before zero-weight injected decks are pruned (§2.3)
    "num_seeds": 250,               # gen-0 seed count (2.5x grid capacity)
    "seed_games": 120,              # games per seed (12 paired per gauntlet opp)
    "seed_race_after": 100,         # race random-walk seeds after the first 100
    "stage0_batch": 256,            # full over-generation multiplier (4x)
    "stage1_batch": 64,             # children that advance to live simulation
    "stage1_games": 20,             # 1 play + 1 draw vs each of M gauntlet decks
    "race_step": 20,                # games added per stage-2 racing checkpoint
    "max_games": 160,               # per-child cap (16 x M)
    "empty_cell_min_games": 80,     # 4 rotations before inserting into an empty cell
    "lexicase_epsilon": 0.04,       # ε-lexicase band
    "ucb": 0.90,                    # racing confidence level (cull bound and margin interval)
    "prebreed_low_water": 40,       # breed the next gen once this few units are unassigned (0: off)
    "continuous": True,             # per-candidate racing, no phase barriers (False: stage/step barriers)
    "race_margin": 0.05,            # stop racing once the CI on F is within +/- this
    "matchup_racing": False,        # opt-in: sequential win-rate testing per opponent
    "matchup_confidence": 0.95,
    "matchup_advantage": 0.0,
    "matchup_min_games": 16,        # initial balanced play/draw sample
    "matchup_max_games": 100,       # per candidate per opponent, including both seats
    "matchup_batch_games": 10,      # subsequent balanced play/draw increments
    # Archive contests add games until the top two decks in a cell separate, or
    # both 95% intervals are within +/- this.
    "archive_ci_halfwidth": 0.03,
    "max_generations": 200,
    "hof_interval": 25,             # Hall-of-Fame injection / Nash re-prune period
    "warmup_gens": 15,              # gens 1..15: no over-generation (§2.1)
    "ramp_gens": 30,                # gens 16..30: 2x over-generation
    "hof_inject": 3,                # elites injected per Hall-of-Fame event
    "hof_recal_games": 16,          # paired games per incumbent on recalibration
    "hof_payoff_games": 16,         # paired games per gauntlet pair for the matrix
}

# The §3 compact profile — selected automatically when throughput is low, or
# explicitly via spec={"profile": "compact"}.
SPEC_COMPACT: dict = {
    "grid": (8, 8),
    "gauntlet_size": 8,
    "prune_cap": 10,
    "num_seeds": 160,
    "seed_games": 96,
    "seed_race_after": 64,
    "stage0_batch": 128,
    "stage1_batch": 32,
    "stage1_games": 16,
    "race_step": 16,
    "max_games": 128,
    "empty_cell_min_games": 64,
    "lexicase_epsilon": 0.045,
    "max_generations": 180,
}


class SpecProfile:
    """Resolved spec hyperparameters.

    Defaults are the baseline profile (§1). ``spec={'profile': 'compact'}``
    switches to the compact profile (§3); any other key in ``spec`` overrides
    the individual value. The profile is immutable once resolved and is stored
    on the epoch config so a run is reproducible.
    """

    def __init__(self, spec: dict | None = None):
        spec = dict(spec or {})
        resolved = dict(SPEC_BASELINE)
        if spec.get("profile") == "compact":
            resolved.update(SPEC_COMPACT)
        for key, value in spec.items():
            if key != "profile":
                resolved[key] = value
        self._d = resolved
        # JSON turns tuples into lists; normalise the grid back to a tuple.
        self._d["grid"] = tuple(self._d["grid"])

    def __getitem__(self, key: str):
        return self._d[key]

    def get(self, key: str, default=None):
        return self._d.get(key, default)

    def as_dict(self) -> dict:
        return dict(self._d)

    @property
    def grid(self) -> tuple[int, int]:
        return self._d["grid"]

    def stage0_batch_for_gen(self, gen: int) -> int:
        """The over-generation schedule (§2.1), with the ML surrogate removed:

        * generations 1..``warmup_gens``  — no over-generation; every legal
          candidate goes to Stage 1 (batch == stage1_batch).
        * generations ``warmup_gens``+1..``ramp_gens`` — 2x proposals.
        * generations beyond ``ramp_gens`` — the full 4x proposals.
        """
        s1 = self._d["stage1_batch"]
        if gen <= self._d["warmup_gens"]:
            return s1
        if gen <= self._d["ramp_gens"]:
            return s1 * 2
        return max(self._d["stage0_batch"], s1 * 4)


def nash_replicator(payoff: np.ndarray, iters: int = 2000, dt: float = 0.1,
                    tol: float = 1e-10) -> np.ndarray:
    """Empirical Nash mixture over a payoff matrix via replicator dynamics.

    ``payoff[i, j]`` is deck *i*'s win rate against deck *j* (the row player's
    payoff); the matrix is treated as zero-sum-ish (``payoff[j, i] = 1 -
    payoff[i, j]``). The mixture ``x`` is integrated forward with explicit Euler
    steps of the replicator equation ``dx_i/dt = x_i ((Ax)_i - x·Ax)`` until it
    stabilises. A deck that is never a good response to the mixture converges
    toward weight 0. numpy only — no scipy.
    """
    A = np.asarray(payoff, dtype=float)
    m = A.shape[0]
    if m == 0:
        return np.zeros(0)
    if m == 1:
        return np.ones(1)
    x = np.full(m, 1.0 / m)
    for _ in range(iters):
        ax = A @ x                       # payoff of each deck vs the mixture
        avg = float(x @ ax)              # mixture's average payoff
        dx = x * (ax - avg)              # replicator growth rate
        x = x + dt * dx
        x = np.clip(x, 0.0, None)        # weights cannot go negative
        total = x.sum()
        if total <= 1e-15:
            x = np.full(m, 1.0 / m)      # degenerate: reset to uniform
        else:
            x = x / total
    return x


class GauntletManager:
    """The active evaluation gauntlet and its Hall-of-Fame / Nash maintenance.

    Pure state — the C2 persists ``members`` and drives the game enqueueing.
    Core decks (the downloaded human benchmarks) seed the gauntlet and are
    never pruned; Hall-of-Fame elites are injected over time and pruned once
    their Nash weight collapses and the gauntlet is over capacity.
    """

    def __init__(self, pool: list[dict], gauntlet_size: int,
                 prune_cap: int | None = None):
        """``pool`` is the combatant reservoir: ``[{"name", "path", "is_core"}]``.
        The first ``gauntlet_size`` core decks seed the active gauntlet.
        ``prune_cap`` is the overflow beyond which zero-weight injected decks
        are pruned (spec §2.3 uses 12 for a 10-deck gauntlet); it defaults to
        ``gauntlet_size``."""
        self.gauntlet_size = int(gauntlet_size)
        self.prune_cap = int(prune_cap) if prune_cap is not None else self.gauntlet_size
        self.pool: dict[str, dict] = {d["name"]: dict(d) for d in pool}
        self.members: dict[str, dict] = {}
        core = [d["name"] for d in pool if d.get("is_core", True)]
        for name in core[: self.gauntlet_size]:
            self.members[name] = {"name": name, "is_core": True,
                                  "nash_weight": 1.0 / max(len(core[: self.gauntlet_size]), 1),
                                  "active": True}

    # -- membership ----------------------------------------------------------
    def active(self) -> list[str]:
        """Active gauntlet deck names, in insertion order."""
        return [n for n, m in self.members.items() if m["active"]]

    def is_core(self, name: str) -> bool:
        return bool(self.members.get(name, {}).get("is_core", False))

    def deck_path(self, name: str) -> str | None:
        return self.pool.get(name, {}).get("path")

    def add_hof(self, name: str, path: str | None = None) -> bool:
        """Inject a Hall-of-Fame elite (an evolved deck). Returns False if it is
        already a member."""
        if name in self.members:
            return False
        self.pool[name] = {"name": name, "path": path, "is_core": False}
        self.members[name] = {"name": name, "is_core": False,
                              "nash_weight": 0.0, "active": True}
        return True

    def state(self) -> dict:
        """Serialisable snapshot for persistence."""
        return {"gauntlet_size": self.gauntlet_size, "prune_cap": self.prune_cap,
                "members": {n: dict(m) for n, m in self.members.items()}}

    def load_state(self, state: dict) -> None:
        """Restore from :meth:`state` (re-points pool paths from the live pool)."""
        self.gauntlet_size = int(state.get("gauntlet_size", self.gauntlet_size))
        self.prune_cap = int(state.get("prune_cap", self.prune_cap))
        self.members = {n: dict(m) for n, m in state.get("members", {}).items()}

    # -- Nash maintenance ----------------------------------------------------
    def recompute_nash(self, payoff: dict[tuple[str, str], float]) -> np.ndarray:
        """Set each active member's Nash weight from the empirical win-rate
        matrix ``payoff[(a, b)] = a's win rate vs b``, then prune. Returns the
        weight vector aligned with :meth:`active`."""
        active = self.active()
        m = len(active)
        if m == 0:
            return np.zeros(0)
        idx = {n: i for i, n in enumerate(active)}
        # Neutral 0.5 prior for unobserved matchups; observed results overwrite
        # it. Initialising to zero would make a deck that loses every observed
        # game (an all-zero row) indistinguishable from one with no data, and
        # the dominated deck would survive pruning.
        A = np.full((m, m), 0.5)
        for (a, b), w in payoff.items():
            if a in idx and b in idx and a != b:
                A[idx[a], idx[b]] = float(w)
                A[idx[b], idx[a]] = 1.0 - float(w)
        np.fill_diagonal(A, 0.5)
        x = nash_replicator(A)
        for n, w in zip(active, x):
            self.members[n]["nash_weight"] = float(w)
        self._prune()
        return x

    def _prune(self, epsilon: float = 1e-6) -> list[str]:
        """Drop injected (non-core) decks whose Nash weight is ~0 once the
        gauntlet exceeds ``prune_cap``. Core decks are never pruned. Returns
        the names removed."""
        removed: list[str] = []
        while len(self.active()) > self.prune_cap:
            injected = [(n, self.members[n]["nash_weight"]) for n in self.active()
                        if not self.members[n]["is_core"]]
            if not injected:
                break  # only core decks remain; cannot prune further
            injected.sort(key=lambda t: t[1])
            name, w = injected[0]
            if w >= epsilon:
                break  # the weakest injected deck still has weight
            self.members[name]["active"] = False
            removed.append(name)
        return removed
