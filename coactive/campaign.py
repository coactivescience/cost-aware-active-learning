"""
The Coactive-learning closed-loop campaign orchestrator, with configurable ablations.

A ``Method`` toggles the three ingredients the framework adds on top of a standard
GP-UCB Bayesian-optimization loop:

  * discovery:  run cost-aware EC^2 to identify the decision region, instead of
                committing to a naive default after a full characterisation plate;
  * cost_aware: score candidate actions by expected utility *per dollar*;
  * warm_start: center-biased initial design for the first plate.

Setting all three off recovers a standard single-pathway BO loop.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .gp import GaussianProcess
from . import acquisition as acq
from .ec2 import EC2Selector
from . import simulators as sim

WELL_COST = 50.0
CONDITIONS_PER_PLATE = 8
REPLICATES = 12
PLATE_COST = CONDITIONS_PER_PLATE * REPLICATES * WELL_COST
# A pathway-committed agent still characterises the feedstock to pick a target, but
# this is a single ICP-MS reading (as in CICERO), NOT a full 96-well plate.
CHAR_COST = 90.0

HEADLINE_STAGE = {"produced_water": "mg_recovery", "smco": "sm_recovery", "ndfeb": "fe_removal"}


@dataclass(frozen=True)
class Method:
    name: str
    discovery: bool          # run the cost-sensitive discrimination phase
    cost_aware: bool         # cost-normalized acquisition in the optimization phase
    warm_start: bool         # center-biased initial design (no optimum knowledge)
    acq: str = "ucb"         # "ucb" | "log_ei" | "random"
    oracle_reagent: bool = False  # given the correct pathway in advance (upper reference)
    split_first: bool = False     # first plate split across candidate reagent pathways


# canonical method set used throughout the paper
METHODS = {
    "coactive":      Method("Coactive learning", discovery=True,  cost_aware=True,  warm_start=True),
    "no_disc":       Method("w/o discrimination", discovery=False, cost_aware=True,  warm_start=True),
    "no_cost":       Method("w/o cost-aware",    discovery=True,  cost_aware=False, warm_start=True),
    "no_warm":       Method("w/o center-biased init", discovery=True, cost_aware=True, warm_start=False),
    # Upper reference: standard BO given the correct pathway in advance.
    "vanilla_oracle":Method("Oracle-pathway BO", discovery=False, cost_aware=False,
                            warm_start=False, oracle_reagent=True),
    # Commit-first baseline: commits to a plausible default pathway, backtracks on failure.
    "vanilla_bo":    Method("Commit-first BO",   discovery=False, cost_aware=False, warm_start=False),
    # Stronger baseline: splits the first plate across candidate reagent pathways,
    # commits to the best-observed pathway, then optimizes within it.
    "split_plate":   Method("Split-plate BO",    discovery=False, cost_aware=False,
                            warm_start=False, split_first=True),
    "random":        Method("Random search",     discovery=False, cost_aware=False, warm_start=False, acq="random"),
}


# ----------------------------------------------------------------------
def _lhs(bounds, n, rng):
    d = len(bounds); cut = np.linspace(0, 1, n + 1); u = rng.uniform(size=(n, d))
    pts = cut[:n, None] + u * (1.0 / n)
    for j in range(d):
        rng.shuffle(pts[:, j])
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return lo + pts * (hi - lo)


def _round(a, n=4):
    if isinstance(a, np.ndarray):
        return np.round(a, n).tolist()
    if isinstance(a, (list, tuple)):
        return [_round(x, n) for x in a]
    try:
        return round(float(a), n)
    except (TypeError, ValueError):
        return a


def _grid(stage, gp_p, sqrt_beta, cost_aware):
    bounds = stage["bounds"]; d = len(bounds)
    if d == 1:
        xs = np.linspace(bounds[0][0], bounds[0][1], 80).reshape(-1, 1)
        m, s = gp_p.predict(xs); a = acq.ucb(m, s, sqrt_beta)
        if cost_aware:
            a = acq.cost_normalized(a, np.full(len(xs), PLATE_COST))
        return {"d": 1, "x": _round(xs[:, 0]), "mean": _round(m), "std": _round(s), "acq": _round(a)}
    g = 40
    x1 = np.linspace(bounds[0][0], bounds[0][1], g); x2 = np.linspace(bounds[1][0], bounds[1][1], g)
    X1, X2 = np.meshgrid(x1, x2); XX = np.column_stack([X1.ravel(), X2.ravel()])
    m, s = gp_p.predict(XX); a = acq.ucb(m, s, sqrt_beta)
    if cost_aware:
        a = acq.cost_normalized(a, np.full(len(XX), PLATE_COST))
    return {"d": 2, "x1": _round(x1), "x2": _round(x2),
            "mean": _round(m.reshape(g, g)), "std": _round(s.reshape(g, g)), "acq": _round(a.reshape(g, g))}


# ----------------------------------------------------------------------
def _run_discovery(fs, rng):
    sel = EC2Selector(fs["hypotheses"], fs["tests"])
    steps, cost = [], 0.0
    while not sel.is_confident(0.9) and len(sel.run_tests) < len(fs["tests"]):
        ch = sel.next_test(); test = ch["test"]
        row = np.asarray(test["likelihood"], float)[fs["winning_class"]]
        outcome = int(rng.choice(len(row), p=row / row.sum()))
        sel.observe(test, outcome); cost += test["cost"]
        steps.append({"test": test["name"], "cost": test["cost"],
                      "edges_cut": _round(ch["edges_cut"]),
                      "class_posterior": {str(k): _round(v) for k, v in sel.class_posterior().items()},
                      "hyp_posterior": _round(sel.weights)})
    win_class, conf = sel.winning_class()
    return {"steps": steps, "cost": cost, "experiments": int(round(cost / WELL_COST)),
            "decision_class": int(win_class), "confidence": _round(conf),
            "decision": sel.winning_hypothesis()["name"], "reagent": sel.winning_hypothesis()["reagent"]}


def _run_stage(stage, method, rng, start_exp, start_cost, max_rounds, wrong_reagent, keep_grids):
    bounds = np.array(stage["bounds"], float); d = bounds.shape[0]
    target = stage["target_purity"]; metric = stage["metric"]
    if wrong_reagent == "hydroxide" and stage["id"] == "fe_removal":
        purity_fn = lambda X: sim.ndfeb_feREE_sepfactor(X[:, 0], "hydroxide")
        yield_fn = lambda X: sim.ndfeb_feREE_yield(X[:, 0], "hydroxide")
        reagent = "hydroxide"
    else:
        purity_fn, yield_fn, reagent = stage["purity_fn"], stage["yield_fn"], stage["reagent"]

    X = np.empty((0, d)); P = np.array([]); Y = np.array([]); Ptrue = np.array([])
    rounds, track = [], []
    cum_e, cum_c = start_exp, start_cost
    reached_e = reached_c = None; best = -np.inf; best_true = -np.inf; best_x = bounds.mean(axis=1)

    for r in range(max_rounds):
        if r == 0 and method.split_first and stage["id"] == "fe_removal":
            # Split-plate baseline: first plate divided across the candidate reagent
            # pathways (hydroxide, oxalate); commit to the best-observed pathway.
            half = CONDITIONS_PER_PLATE // 2
            Xh = _lhs(bounds, half, rng); Xo = _lhs(bounds, half, rng)
            th = np.asarray(sim.ndfeb_feREE_sepfactor(Xh[:, 0], "hydroxide"), float)
            to = np.asarray(sim.ndfeb_feREE_sepfactor(Xo[:, 0], "oxalate"), float)
            oh = sim.observe(th, rng, lo=0); oo = sim.observe(to, rng, lo=0)
            cum_e += CONDITIONS_PER_PLATE * REPLICATES; cum_c += PLATE_COST
            if float(oo.max()) >= float(oh.max()):
                purity_fn, yield_fn, reagent = stage["purity_fn"], stage["yield_fn"], stage["reagent"]
                X = Xo.copy(); P = oo.copy(); Ptrue = to.copy()
            else:
                purity_fn = lambda Z: sim.ndfeb_feREE_sepfactor(Z[:, 0], "hydroxide")
                yield_fn = lambda Z: sim.ndfeb_feREE_yield(Z[:, 0], "hydroxide")
                reagent = "hydroxide"
                X = Xh.copy(); P = oh.copy(); Ptrue = th.copy()
            Y = np.concatenate([Y, np.zeros(len(P))])
            bi = int(np.argmax(P)); best = float(P[bi]); best_x = X[bi]
            best_true = float(Ptrue.max())
            track.append({"exp": cum_e, "cost": cum_c, "metric": _round(best), "true": _round(best_true)})
            if reached_e is None and best >= target:
                reached_e, reached_c = cum_e, cum_c
            rounds.append({"round": 1, "reagent": "split: hydroxide | oxalate",
                           "best": _round(best), "batch": []})
            continue
        if r == 0:
            base = _lhs(bounds, CONDITIONS_PER_PLATE, rng)
            if method.warm_start:
                # center-biased initial design: a mild bias toward the domain
                # centre, with no knowledge of the optimum location.
                Xq = 0.6 * base + 0.4 * bounds.mean(axis=1)
            else:
                Xq = base
            sqrt_beta = 0.0; grid = None
        elif method.acq == "random":
            Xq = _lhs(bounds, CONDITIONS_PER_PLATE, rng); sqrt_beta = 0.0; grid = None
        else:
            gp = GaussianProcess(bounds).fit(X, P, seed=r)
            cand = _lhs(bounds, 800, rng); m, s = gp.predict(cand)
            sqrt_beta = acq.beta_t(r, cand.shape[0])
            costs = np.full(cand.shape[0], PLATE_COST) if method.cost_aware else None
            strat = method.acq if method.acq in ("ucb", "log_ei") else "ucb"
            idx = acq.greedy_batch(m, s, cand, gp, strategy=strat, best_f=float(P.max()),
                                   q=CONDITIONS_PER_PLATE, sqrt_beta=sqrt_beta, costs=costs, seed=r * 3)
            Xq = cand[idx]
            grid = _grid(stage, gp, sqrt_beta, method.cost_aware) if keep_grids else None

        phi = 100.0 if metric == "purity" else None
        true_vals = np.asarray(purity_fn(Xq), float)      # noiseless, for the optimum gap
        P_obs = sim.observe(true_vals, rng, lo=0, hi=phi)
        Y_obs = sim.observe(yield_fn(Xq), rng, lo=0, hi=100)
        cum_e += CONDITIONS_PER_PLATE * REPLICATES; cum_c += PLATE_COST
        X = np.vstack([X, Xq]); P = np.concatenate([P, P_obs]); Y = np.concatenate([Y, Y_obs])
        Ptrue = np.concatenate([Ptrue, true_vals])
        bi = int(np.argmax(P)); best = float(P[bi]); best_x = X[bi]
        best_true = float(Ptrue.max())
        track.append({"exp": cum_e, "cost": cum_c, "metric": _round(best), "true": _round(best_true)})
        if reached_e is None and best >= target:
            reached_e, reached_c = cum_e, cum_c
        rec = {"round": r + 1, "reagent": reagent, "best": _round(best),
               "batch": [{"x": _round(Xq[i]), "metric": _round(P_obs[i]), "yield": _round(Y_obs[i])}
                         for i in range(len(Xq))]}
        if keep_grids:
            rec["grid"] = grid
        rounds.append(rec)
        if best >= target and r >= 1:
            break

    return ({"id": stage["id"], "label": stage["label"], "reagent": reagent, "metric": metric,
             "vars": stage["vars"], "bounds": stage["bounds"], "target": _round(target),
             "best": _round(best), "best_true": _round(best_true), "best_x": _round(best_x),
             "track": track, "rounds": rounds,
             "reached_exp": reached_e, "reached_cost": _round(reached_c) if reached_c else None},
            cum_e, cum_c)


def stage_true_optimum(stage, n=160):
    """Numeric maximum of a stage's (noiseless) response surface: the achievable ceiling."""
    b = np.array(stage["bounds"], float)
    if b.shape[0] == 1:
        xs = np.linspace(b[0, 0], b[0, 1], 600).reshape(-1, 1)
        return float(np.max(stage["purity_fn"](xs)))
    g1 = np.linspace(b[0, 0], b[0, 1], n); g2 = np.linspace(b[1, 0], b[1, 1], n)
    G1, G2 = np.meshgrid(g1, g2)
    return float(np.max(stage["purity_fn"](np.column_stack([G1.ravel(), G2.ravel()]))))


def run_campaign(fs_name: str, method, seed: int = 0, keep_grids: bool = False) -> dict:
    """Run one full campaign. `method` is a key into METHODS or a Method."""
    if isinstance(method, str):
        method = METHODS[method]
    rng = np.random.default_rng(seed + (0 if method.discovery else 1000) + (7 if method.acq == "random" else 0))
    fs = sim.get_feedstock(fs_name)
    cum_e, cum_c = 0, 0.0

    if method.discovery:
        disc = _run_discovery(fs, rng); cum_e += disc["experiments"]; cum_c += disc["cost"]
    else:
        # no discrimination stage: one ICP-MS characterisation, then commit to a chemistry.
        # The expert (oracle) commits correctly; the naive agent commits to a default.
        idx = fs["winning_class"] if method.oracle_reagent else fs["baseline_choice"]
        choice = fs["hypotheses"][idx]
        cum_e += int(round(CHAR_COST / WELL_COST)); cum_c += CHAR_COST
        disc = {"enabled": False, "choice": choice["name"], "cost": CHAR_COST}

    stages = []
    for stage in fs["stages"]:
        wrong = "hydroxide" if (not method.discovery and not method.oracle_reagent
                                and fs_name == "ndfeb" and stage["id"] == "fe_removal") else None
        rec, cum_e, cum_c = _run_stage(stage, method, rng, cum_e, cum_c,
                                       max_rounds=(4 if not method.discovery else 3),
                                       wrong_reagent=wrong, keep_grids=keep_grids)
        stages.append(rec)
        if wrong == "hydroxide" and rec["best"] < stage["target_purity"]:
            rec2, cum_e, cum_c = _run_stage(stage, method, rng, cum_e, cum_c, max_rounds=3,
                                            wrong_reagent=None, keep_grids=keep_grids)
            rec2["label"] += " (oxalate backtrack)"; stages.append(rec2)

    hid = HEADLINE_STAGE[fs_name]
    hrecs = [s for s in stages if s["id"] == hid]
    reached = [(s["reached_exp"], s["reached_cost"]) for s in hrecs if s["reached_exp"] is not None]
    h_re = min((r[0] for r in reached), default=None)
    h_rc = min((r[1] for r in reached), default=None)
    h_track = sorted([p for s in hrecs for p in s["track"]], key=lambda p: p["exp"])
    headline_stage = next(s for s in fs["stages"] if s["id"] == hid)
    true_opt = stage_true_optimum(headline_stage)
    return {
        "feedstock": fs_name, "method": method.name, "seed": seed,
        "discovery": disc, "stages": stages, "headline_track": h_track,
        "summary": {
            "metric": hrecs[0]["metric"], "target": hrecs[0]["target"],
            "true_optimum": _round(true_opt),
            "best_metric": max(s["best"] for s in hrecs),
            "best_true": max(s.get("best_true", s["best"]) for s in hrecs),
            "reached_exp": h_re, "reached_cost": h_rc,
            # if target never reached, fall back to total spend (censored)
            "cost_to_target": h_rc if h_rc is not None else cum_c,
            "exp_to_target": h_re if h_re is not None else cum_e,
            "reached": h_re is not None,
            "total_exp": cum_e, "total_cost": _round(cum_c),
        },
    }
