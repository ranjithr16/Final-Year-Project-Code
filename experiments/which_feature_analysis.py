from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import bootstrap

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/which_feature.yaml"
IN, OUT = ROOT / "data/which_feature", ROOT / "results/which_feature"
cfg = yaml.safe_load(CONFIG.read_text())
# The first four setups are the main test, the rest vary how alike A and D are
FEATURES, SETUPS = list(cfg["weights"]), list(cfg["setups"])[:4]
COLOURS = {"DiCE": "#f47230", "NICE": "#00b894", "SHAP": "#257de0", "PFI": "#a6a6a6"}


# Mean with a 95% BCa bootstrap range over the repeats
def mean_range(x, level=0.95):
    x = np.asarray(x, float)
    if np.ptp(x) == 0:
        return x[0], x[0], x[0]
    ci = bootstrap((x,), np.mean, n_resamples=30000, confidence_level=level, batch=1000,
                   method="BCa", rng=np.random.default_rng(0)).confidence_interval
    return x.mean(), ci.low, ci.high


# Chance that a broken run shows a bigger change than an unbroken one (0.5 = guessing)
def auc(a, b):
    a, b = np.asarray(a)[:, None], np.asarray(b)[None]
    return ((a > b) + 0.5 * (a == b)).mean()


# Did the target change most, out of 100. Ties share the point
def came_first(change, target):
    top = change.round(9)
    top = top.eq(top.max(axis=1), axis=0)
    return 100.0 * pd.Series([top.at[i, f] for i, f in target.items()], target.index) / top.sum(axis=1)[target.index]


# Every feature counts equally, so leaning towards one feature doesn't help
def per_repeat(g, value="found"):
    return g.groupby(["method", "seed", "broken"])[value].mean().groupby(["method", "seed"]).mean().unstack("method")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(f) for f in sorted(IN.glob("*.csv"))], ignore_index=True)
    signed = df[FEATURES]
    df[FEATURES] = signed.abs()
    ranks = df[FEATURES].rank(axis=1, ascending=False)
    df["picked"] = df[FEATURES].idxmax(axis=1)
    df["lookalike"] = df.setup.map(lambda s: cfg["setups"][s]["lookalike"])
    df["noise"] = np.where(df.setup.str.startswith("easy"), "easy", "stock-like")
    quiet, broken = df[df.broken == "nothing"], df[df.broken != "nothing"].copy()
    broken["found"] = came_first(broken[FEATURES], broken.broken)
    broken["place"] = [ranks.at[i, f] for i, f in broken.broken.items()]
    broken["top two"] = 100.0 * (broken.place <= 2)

    # how often each method finds the broken feature, and how often it picks it when nothing broke
    table = broken.pivot_table(index=["setup", "broken", "size"], columns="method", values=["found", "top two", "place"])
    table.round(2).to_csv(OUT / "by_break.csv")
    floor = 100 * pd.crosstab([quiet.setup, quiet.method], quiet.picked, normalize="index")
    floor.round(0).to_csv(OUT / "picked_when_nothing_broke.csv")

    # can it tell a broken run from an unbroken one, using its biggest change
    alarm = {(s, f, z, m): auc(g[FEATURES].max(axis=1), quiet[(quiet.setup == s) & (quiet.method == m)][FEATURES].max(axis=1))
             for (s, f, z, m), g in broken.groupby(["setup", "broken", "size", "method"])}
    alarm = pd.Series(alarm).rename_axis(["setup", "broken", "size", "method"]).unstack()
    alarm.round(2).to_csv(OUT / "break_vs_none.csv")

    # does the winner change steadily as A and D get more alike
    strength, trend = [], []
    pairs = (("SHAP", "NICE"), ("SHAP", "DiCE"), ("NICE", "DiCE"))
    for name, g in [("both", broken), *broken.groupby("noise")]:
        p = {c: per_repeat(h) for c, h in g.groupby("lookalike")}
        strength += [(name, c, m, *mean_range(q[m])) for c, q in p.items() for m in q]
        for a, b in pairs:
            leads = np.array([q[a] - q[b] for q in p.values()])
            trend += [(name, f"{a} - {b}", c, *mean_range(x)) for c, x in zip(p, leads)]
            slope = np.polyfit(list(p), leads, 1)[0] / 10
            trend.append((name, f"{a} - {b}", "per 0.1 more alike", *mean_range(slope)))
    strength = pd.DataFrame(strength, columns=["noise", "lookalike", "method", "found", "low", "high"])
    trend = pd.DataFrame(trend, columns=["noise", "pair", "lookalike", "gap", "low", "high"])
    strength.round(1).to_csv(OUT / "lookalike_strength.csv", index=False)
    trend.round(1).to_csv(OUT / "lookalike_gaps.csv", index=False)

    # does scoring the look-alikes A and D as one feature help. Naming either twin counts as finding the pair
    joined = signed.assign(pair=signed.A + signed.D)[["pair", "B", "C", "E"]].abs().loc[broken.index]
    bigger_twin = joined.assign(pair=broken[["A", "D"]].max(axis=1))
    target = broken.broken.replace({"A": "pair", "D": "pair"})
    broken["apart"], broken["together"] = came_first(bigger_twin, target), came_first(joined, target)
    twins, twin_gaps = [], []
    for (noise, c), h in broken.groupby(["noise", "lookalike"]):
        a, b = per_repeat(h, "apart"), per_repeat(h, "together")
        for m in ("NICE", "DiCE"):
            twin_gaps += [(noise, c, f"SHAP - {m}", "both apart", *mean_range(a.SHAP - a[m])),
                          (noise, c, f"SHAP - {m}", "both together", *mean_range(b.SHAP - b[m])),
                          (noise, c, f"SHAP - {m}", f"SHAP together, {m} apart", *mean_range(b.SHAP - a[m]))]
        for name, g in [("all", h), *h.groupby("broken")]:
            a, b = per_repeat(g, "apart"), per_repeat(g, "together")
            twins += [(noise, c, name, m, a[m].mean(), b[m].mean(), *mean_range(b[m] - a[m])) for m in a]
    twins = pd.DataFrame(twins, columns=["noise", "lookalike", "broken", "method", "apart", "together", "gain", "low", "high"])
    twins.round(1).to_csv(OUT / "twins_together.csv", index=False)
    twin_gaps = pd.DataFrame(twin_gaps, columns=["noise", "lookalike", "pair", "scored", "gap", "low", "high"])
    twin_gaps.round(1).to_csv(OUT / "twins_together_gaps.csv", index=False)

    # everything below is the main test only
    broken = broken[broken.setup.isin(SETUPS)]
    quiet = quiet[quiet.setup.isin(SETUPS)]

    # who gets blamed instead
    wrong = broken[broken.picked != broken.broken]
    blamed = 100 * pd.crosstab([wrong.setup, wrong.broken, wrong.method], wrong.picked, normalize="index")
    blamed.round(0).to_csv(OUT / "blamed.csv")

    # overall score per method, then the gaps between methods
    groups = [("all", broken)] + [(s, broken[broken.setup == s]) for s in SETUPS]
    groups += [(f"size {s}", g) for s, g in broken.groupby("size")]
    groups += [(f"{f} breaks", g) for f, g in broken.groupby("broken")]
    scores, gaps = [], []
    for name, g in groups:
        p = per_repeat(g)
        for m in p:
            scores.append((name, m, *mean_range(p[m]), per_repeat(g, "top two")[m].mean(), per_repeat(g, "place")[m].mean()))
        for a, b in (("SHAP", "NICE"), ("SHAP", "DiCE"), ("NICE", "DiCE")):
            # 98.33% is the 95% range corrected for three comparisons
            gaps.append((name, f"{a} - {b}", *mean_range(p[a] - p[b]), *mean_range(p[a] - p[b], 1 - 0.05 / 3)[1:]))
    # added after seeing the results: do look-alikes and break size change who leads
    alike = broken.setup.str.contains("look-alike")
    for name, a, b in (("look-alike minus none", alike, ~alike),
                       ("full flip minus half as strong", broken["size"] == "-1", broken["size"] == "0.5")):
        p, q = per_repeat(broken[a]), per_repeat(broken[b])
        for x, y in (("SHAP", "NICE"), ("SHAP", "DiCE"), ("NICE", "DiCE")):
            d = (p[x] - p[y]) - (q[x] - q[y])
            gaps.append((name, f"{x} - {y}", *mean_range(d), *mean_range(d, 1 - 0.05 / 3)[1:]))
    for name, g in (("look-alike", broken[alike]), ("no look-alike", broken[~alike])):
        p = per_repeat(g)
        for x, y in (("SHAP", "NICE"), ("SHAP", "DiCE"), ("NICE", "DiCE")):
            gaps.append((name, f"{x} - {y}", *mean_range(p[x] - p[y]), *mean_range(p[x] - p[y], 1 - 0.05 / 3)[1:]))
    scores = pd.DataFrame(scores, columns=["group", "method", "found", "low", "high", "top two", "average place"])
    gaps = pd.DataFrame(gaps, columns=["group", "pair", "gap", "low", "high", "corrected low", "corrected high"])
    scores.round(2).to_csv(OUT / "scores.csv", index=False)
    gaps.round(1).to_csv(OUT / "gaps.csv", index=False)
    (OUT / "config.yaml").write_text(CONFIG.read_text())

    # chart: one panel per setup, how often each broken feature was found
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey=True, layout="constrained")
    for ax, setup in zip(axes.flat, SETUPS):
        g = broken[broken.setup == setup]
        for k, (m, colour) in enumerate(COLOURS.items()):
            each = [mean_range(g[(g.method == m) & (g.broken == f)].groupby("seed").found.mean()) for f in FEATURES]
            mid, low, high = np.array(each).T
            ax.errorbar(np.arange(len(FEATURES)) + (k - 1.5) * 0.17, mid, [mid - low, high - mid], fmt="o",
                        color=colour, markersize=7, elinewidth=2, label=m)
        ax.set_title(setup)
        ax.set_xticks(range(len(FEATURES)), [f"{f}\n({w:g})" for f, w in cfg["weights"].items()])
        ax.axhline(20, color="#cccccc", linewidth=1, zorder=0)
        ax.set_ylim(0, 104)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("% of runs where the broken feature came first")
    fig.supxlabel("feature that broke (its weight before). Grey line = guessing. Bars = 95% range")
    fig.suptitle("How often does each method find the broken feature?")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside right center", frameon=False)
    fig.savefig(OUT / "found.png", dpi=200)

    # chart: does the lead swap as the look-alike gets closer
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, noise in zip(axes, ("easy", "stock-like")):
        for k, (m, colour) in enumerate(COLOURS.items()):
            g = strength[(strength.noise == noise) & (strength.method == m)]
            ax.errorbar(g.lookalike + (k - 1.5) * 0.012, g.found, [g.found - g.low, g.high - g.found], fmt="-o",
                        color=colour, markersize=7, linewidth=2, elinewidth=1.5, label=m)
        ax.set_title(noise)
        ax.set_xticks(sorted(strength.lookalike.unique()))
        ax.set_xlabel("how alike A and D are (correlation)")
        ax.set_ylim(0, 104)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of runs where the broken feature came first")
    fig.suptitle("Do look-alikes change which method wins? (bars = 95% range)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center", frameon=False)
    fig.savefig(OUT / "lookalike_strength.png", dpi=200)

    print(twins[twins.broken == "all"].round(1).to_string())
    print(strength.round(1).to_string())
    print(trend.round(1).to_string())
    print("lowest share of counterfactuals that flipped:", df.flipped.min())
    print(scores.round(1).to_string())
    print(gaps.round(1).to_string())
    print(table["found"].round(0).to_string())
    print(floor.round(0).to_string())
    print(alarm.groupby(["setup", "broken"]).mean().groupby("setup").mean().round(2).to_string())
    print(alarm.groupby("size").mean().round(2).to_string())
