#!/usr/bin/env python3
"""
Reproducibility checks for the Coactive learning reference implementation.

  (1) the calibrated simulators reproduce the PNNL CICERO paper's reported optima;
  (2) Coactive learning beats the vanilla-BO baseline on cost-to-target across all feedstocks
      and a sweep of seeds (not seed-cherry-picked).

Run directly (`python tests/test_coactive.py`) or with pytest.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coactive import simulators as sim          # noqa: E402
from coactive import run_campaign               # noqa: E402

FEEDSTOCKS = ["produced_water", "smco", "ndfeb"]


def test_simulators_match_paper():
    assert np.max(sim.pw_purity(np.linspace(1.5, 6, 400))) >= 98.5      # Mg ~99%
    assert abs(float(sim.pw_yield(np.array([3.4]))[0]) - 86) < 6        # ~86% yield
    assert abs(float(sim.smco_purity(np.array([2.1]), np.array([1.0]))[0]) - 92) < 3
    ox = float(np.median(sim.ndfeb_feREE_sepfactor(np.linspace(0.3, 2, 50), "oxalate")))
    assert 150 <= ox <= 230                                            # oxalate Fe sep ~200
    assert sim.ndfeb_feREE_sepfactor(np.array([2.0]), "hydroxide")[0] < 30
    assert 1.25 <= float(np.max(sim.ndfeb_ndpr_sepfactor(np.linspace(0, 3, 50), np.full(50, 3.0)))) <= 1.45


def test_coactive_beats_baseline_every_seed():
    for fs in FEEDSTOCKS:
        for seed in range(8):
            co = run_campaign(fs, "coactive", seed=seed)["summary"]
            bl = run_campaign(fs, "vanilla_bo", seed=seed)["summary"]
            assert co["cost_to_target"] <= bl["cost_to_target"], (fs, seed, co, bl)
            assert co["reached"], (fs, seed)


def test_discovery_is_dominant_lever():
    # removing discovery should erase most of the cost advantage on NdFeB
    full = np.mean([run_campaign("ndfeb", "coactive", seed=s)["summary"]["cost_to_target"] for s in range(5)])
    nod = np.mean([run_campaign("ndfeb", "no_disc", seed=s)["summary"]["cost_to_target"] for s in range(5)])
    assert nod > 3 * full


if __name__ == "__main__":
    test_simulators_match_paper(); print("[ok] simulators match the PNNL paper")
    test_coactive_beats_baseline_every_seed(); print("[ok] Coactive learning <= vanilla cost-to-target on every seed")
    test_discovery_is_dominant_lever(); print("[ok] discovery is the dominant lever on NdFeB")
    print("ALL TESTS PASSED")
