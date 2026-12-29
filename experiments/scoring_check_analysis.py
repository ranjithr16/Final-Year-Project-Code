from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import bootstrap

ROOT = Path(__file__).resolve().parents[1]
IN, OUT = ROOT / "data/scoring_check", ROOT / "results/scoring_check"
cfg = yaml.safe_load((ROOT / "configs/scoring_check.yaml").read_text())
NONE, *BREAKS = [f"new{a}" for a in cfg["breaks"]]
BOOTS = [f"boot{b}" for b in range(cfg["bootstraps"])]
SEEDS = range(cfg["repeats"])
SETUPS = [(st, *s) for st in cfg["structures"] for s in cfg["settings"]]
VERSION = ["method", "score", "compared", "surprise"]
CHOSEN = {"SHAP": "amount", "NICE": "direction", "DiCE": "direction", "PFI": "amount"}


def share(v):
    size = np.abs(v)
    total = size.sum(1, keepdims=True)
    return np.divide(size, total, out=np.zeros_like(size), where=total > 0)


# every way of turning a method's answers into numbers, one row per stock
def scores(z, model):
    sign, shap = np.sign(z["Q"]), z[f"{model}|shap"]
    towards_win = np.where(z[f"{model}|pred"] == 0, 1, -1)[:, None]
    out = {("SHAP", "direction"): np.sign(shap) * sign, ("SHAP", "amount"): shap * sign,
           ("SHAP", "share"): share(shap) * sign, ("SHAP", "size only"): np.abs(shap)}
    for key, name in (("nice", "NICE"), ("dice", "DiCE")):
        change, credit = z[f"{model}|{key}_d"], z[f"{model}|{key}_credit"]
        direction = np.sign(change) * towards_win
        out |= {(name, "used"): (change != 0) * 1.0, (name, "direction"): direction,
                (name, "distance"): change * towards_win, (name, "share"): share(credit) * direction,
                (name, "credit"): credit * np.sign(change)}
    return out


# old vs new change per feature, for every repeat of one setup
def changes(setup):
    out = {}
    for seed in SEEDS:
        z = dict(np.load(IN / ("_".join(map(str, setup)) + f"_{seed}.npz")))
        old = scores(z, "old")
        for m in [NONE, *BREAKS, *BOOTS]:
            new = scores(z, m)
            for k in old:
                out.setdefault((*k, "average"), {}).setdefault(m, []).append(np.abs(new[k].mean(0) - old[k].mean(0)))
                out.setdefault((*k, "per stock"), {}).setdefault(m, []).append(np.abs(new[k] - old[k]).mean(0))
            out.setdefault(("PFI", "amount", "average"), {}).setdefault(m, []).append(np.abs(z[f"{m}|pfi"] - z["old|pfi"]))
    return {v: {m: np.array(x) for m, x in d.items()} for v, d in out.items()}


# was A ranked first, with and without dividing by the usual change
def score_setup(setup):
    rows = []
    for version, x in changes(setup).items():
        boots = np.mean([x[b] for b in BOOTS], axis=0)
        for seed in SEEDS:
            half = [s for s in SEEDS if (s < len(SEEDS) // 2) == (seed < len(SEEDS) // 2) and s != seed]
            usual = x[NONE][half]
            for m in [NONE, *BREAKS]:
                c = x[m][seed]
                for name, s in {"none": c, "no-break runs": c / (usual.mean(0) + 1e-9),
                                "no-break runs, z": (c - usual.mean(0)) / (usual.std(0) + 1e-9),
                                "bootstrap refits": c / (boots[seed] + 1e-9)}.items():
                    top = np.isclose(s, s.max())
                    place = 1 + (s > s[0] + 1e-9).sum() + (np.isclose(s, s[0]).sum() - 1) / 2
                    rows.append((*version, name, *setup, m, seed, 100 * top[0] / top.sum(), s.max(), s[0],
                                 place, 100 * (place <= 2), "ABCDE"[s.argmax()]))
    return rows


def auc(a, b):
    a, b = np.array(a)[:, None], np.array(b)[None]
    return ((a > b) + 0.5 * (a == b)).mean()


# gap between two methods, with BCa bootstrap ranges over the repeats
def lead(g, a, b):
    p = g.pivot_table(index="seed", columns="method", values="correct")
    return (p[a] - p[b]).values


def gap(d, a, b):
    out = {"pair": f"{a} - {b}", "gap": d.mean()}
    # 98.33% is the 95% range corrected for three comparisons
    for name, level in (("95%", 0.95), ("corrected", 1 - 0.05 / 3)):
        ci = bootstrap((d,), np.mean, n_resamples=30000, confidence_level=level, batch=1000,
                       method="BCa", rng=np.random.default_rng(0)).confidence_interval
        out[f"{name} low"], out[f"{name} high"] = ci
    # rough repeats needed for an 80% chance of seeing a true 5 point gap
    out["repeats for 5 points"] = np.ceil((2.8 * d.std(ddof=1) / 5) ** 2)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        rows = [r for part in pool.map(score_setup, SETUPS) for r in part]
    setup = ["structure", "rows", "noise"]
    df = pd.DataFrame(rows, columns=VERSION + setup + ["break", "seed", "correct", "biggest", "A change",
                                                          "place", "top two", "blamed"])
    broken, quiet = df[df["break"] != NONE], df[df["break"] == NONE]

    # every version: % correct on each half of the repeats, and break vs no break
    half = np.where(broken.seed < len(SEEDS) // 2, "first half", "second half")
    table = broken.groupby(VERSION + [half]).correct.mean().unstack()
    table.insert(0, "correct", broken.groupby(VERSION).correct.mean())
    table[["top two", "average place"]] = broken.groupby(VERSION)[["top two", "place"]].mean()
    q = quiet.groupby(VERSION + setup).biggest.apply(list)
    b = broken.groupby(VERSION + setup + ["break"]).biggest.apply(list)
    table["break vs none"] = pd.Series({k: auc(v, q[k[:-1]]) for k, v in b.items()}).groupby(level=[0, 1, 2, 3]).mean()
    table.sort_values(["method", "correct"], ascending=[True, False]).round(2).to_csv(OUT / "all_versions.csv")

    # chosen version of each method, by setup and break size
    chosen = df[(df.compared == "average") & (df.surprise == "none") & (df.score == df.method.map(CHOSEN))]
    best, none = chosen[chosen["break"] != NONE], chosen[chosen["break"] == NONE]
    by_setup = best.pivot_table(index=setup + ["break"], columns="method", values=["correct", "top two", "place"])
    by_setup.round(2).to_csv(OUT / "by_setup.csv")

    # who gets blamed: when wrong, and when nothing broke
    wrong = best[best.blamed != "A"]
    blame = pd.concat({"wrong pick": pd.crosstab([wrong.structure, wrong.method], wrong.blamed, normalize="index"),
                       "nothing broke": pd.crosstab([none.structure, none.method], none.blamed, normalize="index")})
    (100 * blame.fillna(0)).round(0).to_csv(OUT / "blamed.csv")

    # break vs no break by break size, using the biggest change or A's own change
    alarm = []
    for (m, st, n, noise, br), g in best.groupby(["method"] + setup + ["break"]):
        g0 = none[(none.method == m) & (none.structure == st) & (none.rows == n) & (none.noise == noise)]
        alarm.append((m, br, auc(g.biggest, g0.biggest), auc(g["A change"], g0["A change"])))
    alarm = pd.DataFrame(alarm, columns=["method", "break", "biggest change", "A's change"])
    alarm = alarm.pivot_table(index="break", columns="method", margins=True, margins_name="all")
    alarm.round(2).to_csv(OUT / "break_vs_none.csv")
    # overall and per break size
    groups = [("all", best)] + list(best.groupby("break"))
    pairs = [("SHAP", "NICE"), ("SHAP", "DiCE"), ("NICE", "DiCE")]
    gaps = pd.DataFrame([{"break": n, **gap(lead(g, a, b), a, b)} for n, g in groups for a, b in pairs])
    # is SHAP's lead bigger when A stops mattering than when it fully flips
    by = dict(list(best.groupby("break")))
    extra = [{"break": "new0 minus new-1", **gap(lead(by["new0"], "SHAP", m) - lead(by["new-1"], "SHAP", m), "SHAP", m)}
             for m in ("NICE", "DiCE")]
    gaps = pd.concat([gaps, pd.DataFrame(extra)], ignore_index=True)
    gaps.round(1).to_csv(OUT / "gaps.csv", index=False)

    (OUT / "config.yaml").write_text((ROOT / "configs/scoring_check.yaml").read_text())

    print(best.groupby("method")[["correct", "top two", "place"]].mean().round(2))
    print(best.pivot_table(index="break", columns="method", values=["correct", "place"]).round(2).to_string())
    print((100 * blame.fillna(0)).round(0).to_string())
    print(alarm.round(2).to_string())
    print(gaps.round(1).to_string())
