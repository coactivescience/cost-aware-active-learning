#!/usr/bin/env python3
"""
Generate the data file for the minimal HTML viewer in app/.

Runs Coactive learning and the vanilla-BO baseline on each feedstock (seed 0) and
writes app/data.js, a small self-contained payload the viewer loads with no server.

Usage:  python experiments/make_viewer.py
"""
import os, sys, json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from coactive import run_campaign, simulators as sim  # noqa: E402

HERE = os.path.dirname(__file__)
APP = os.path.join(HERE, "..", "app")
os.makedirs(APP, exist_ok=True)

FEEDSTOCKS = ["ndfeb", "smco", "produced_water"]
LABEL = {"produced_water": "Produced water (Mg)", "smco": "SmCo (Sm)", "ndfeb": "NdFeB (Fe/REE)"}
# short hypothesis labels for the discovery chart, by feedstock and class id
HYP_SHORT = {
    "produced_water": {0: "Mg / NaOH", 1: "Cu / sulfide", 2: "Ca / carbonate"},
    "smco": {0: "Sm / carbonate", 1: "Co / hydroxide", 2: "co-precip."},
    "ndfeb": {0: "REE / oxalate", 1: "REE / hydroxide", 2: "direct precip."},
}


def main():
    out = {"feedstocks": {}}
    for fs in FEEDSTOCKS:
        co = run_campaign(fs, "coactive", seed=0)
        bl = run_campaign(fs, "vanilla_bo", seed=0)
        cs, bs = co["summary"], bl["summary"]
        disc = []
        for s in co["discovery"].get("steps", []):
            cp = s["class_posterior"]
            disc.append({
                "test": s["test"], "cost": s["cost"],
                "posterior": {HYP_SHORT[fs][int(k)]: v for k, v in cp.items()},
            })
        out["feedstocks"][fs] = {
            "label": LABEL[fs],
            "metric": cs["metric"], "target": cs["target"],
            "coactive": {"track": co["headline_track"],
                         "exp_to_target": cs["exp_to_target"], "cost_to_target": cs["cost_to_target"],
                         "best": cs["best_metric"]},
            "vanilla": {"track": bl["headline_track"],
                        "exp_to_target": bs["exp_to_target"], "cost_to_target": bs["cost_to_target"],
                        "best": bs["best_metric"]},
            "speedup": round(bs["cost_to_target"] / cs["cost_to_target"], 2),
            "committed": co["discovery"].get("decision", ""),
            "discovery": disc,
        }
    with open(os.path.join(APP, "data.js"), "w") as f:
        f.write("window.VIEWER_DATA = ")
        json.dump(out, f, separators=(",", ":"))
        f.write(";\n")
    print("wrote", os.path.join(APP, "data.js"))


if __name__ == "__main__":
    main()
