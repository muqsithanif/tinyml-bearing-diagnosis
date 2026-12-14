"""Tables and figures from results/runs/*.json (and results/system/*.json if present).

    python scripts/analyze.py      -> results/summary.md, results/figures/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bearing import config  # noqa: E402

RUNS = ROOT / "results" / "runs"
FIG = ROOT / "results" / "figures"
# Reference categorical palette, slots 1-3 (validated for up to three series); text inks.
C = {"feature_mlp": "#257de0", "raw_cnn": "#f47230", "third": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"feature_mlp": "Envelope features + MLP", "raw_cnn": "1-D CNN on raw signal"}
PLABEL = {"lessmeier": "Lessmeier split\n(by bearing)", "extended": "Extended split\n(by bearing)",
          "random": "Random window split\n(leaky)"}


def load():
    runs = {}
    for f in sorted(RUNS.glob("*.json")):
        r = json.loads(f.read_text())
        runs[(r["protocol"], r["model"], r["fs"])] = r
    return runs


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ci_range(r, key="float"):
    cis = [x[key].get("macro_f1_ci95_over_bearings") for x in r["runs"]]
    cis = [c for c in cis if c]
    return (min(c[0] for c in cis), max(c[1] for c in cis)) if cis else (None, None)


def stat(r, key="float", metric="macro_f1"):
    v = np.array([x[key][metric] for x in r["runs"]])
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0


def table(runs):
    rows = ["| Protocol | Model | Rate | Macro-F1 float (mean ± SD, 5 seeds) | Range of 95% CI over test bearings | "
            "Macro-F1 int8 | Drop | Recording-level F1 | Params | int8 model |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(runs, key=lambda k: (["lessmeier", "extended", "random"].index(k[0]), k[1], -k[2])):
        r = runs[key]
        m, s = stat(r)
        lo, hi = ci_range(r)
        ci = f"{lo:.2f}–{hi:.2f}" if lo is not None else "n/a"
        qi = f"{stat(r, 'int8')[0]:.3f}" if "int8" in r["runs"][0] else "–"
        drop = f"{r.get('int8_drop_mean', float('nan')):+.3f}" if "int8" in r["runs"][0] else "–"
        rec = np.mean([x["float"]["recording_macro_f1"] for x in r["runs"]])
        kb = r["runs"][0].get("tflite_bytes", 0) / 1024
        rows.append(f"| {key[0]} | {key[1]} | {key[2] // 1000} kHz | {m:.3f} ± {s:.3f} | {ci} | {qi} | {drop} | "
                    f"{rec:.3f} | {r['runs'][0]['params']:,} | {kb:.1f} KB |")
    return "\n".join(rows)


def per_bearing(r, key="float"):
    acc = {}
    for x in r["runs"]:
        for b, a in x[key]["per_bearing_accuracy"].items():
            acc.setdefault(b, []).append(a)
    return {b: float(np.mean(v)) for b, v in acc.items()}


def fig_leakage(runs, fs=16000):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    protos = [p for p in ("random", "extended", "lessmeier") if any((p, m, fs) in runs for m in LABEL)]
    x = np.arange(len(protos))
    for i, m in enumerate(LABEL):
        vals = [stat(runs[(p, m, fs)])[0] if (p, m, fs) in runs else np.nan for p in protos]
        sds = [stat(runs[(p, m, fs)])[1] if (p, m, fs) in runs else 0 for p in protos]
        bars = ax.bar(x + (i - 0.5) * 0.36, vals, 0.34, color=C[m], label=LABEL[m], yerr=sds,
                      error_kw={"ecolor": INK2, "lw": 1, "capsize": 3}, edgecolor="white", linewidth=1.5)
        for b, v, sd in zip(bars, vals, sds):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=8, color=INK)
    ax.set_xticks(x, [PLABEL[p] for p in protos], fontsize=9, color=INK)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro-F1 on test windows", fontsize=9, color=INK)
    ax.axhline(1 / 3, color=INK2, lw=0.8, ls=":", label="chance (3 classes)")
    ax.set_title(f"Same data, different split: macro-F1 at {fs // 1000} kHz (mean ± SD, 5 seeds)",
                 fontsize=10, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.02))
    fig.tight_layout()
    fig.savefig(FIG / "leakage.png")
    plt.close(fig)


def fig_rate(runs, protocol="extended"):
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    rates = [4000, 16000, 64000]
    for m in LABEL:
        pts = [(fs, *stat(runs[(protocol, m, fs)])) for fs in rates if (protocol, m, fs) in runs]
        if not pts:
            continue
        xs = [np.log2(p[0]) for p in pts]
        ax.errorbar(xs, [p[1] for p in pts], yerr=[p[2] for p in pts], color=C[m], marker="o", ms=6, lw=2,
                    capsize=3, label=LABEL[m])
    ax.set_xticks([np.log2(r) for r in rates], [f"{r // 1000} kHz" for r in rates], color=INK)
    ax.set_xlim(np.log2(4000) - 0.4, np.log2(64000) + 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Macro-F1, test bearings", fontsize=9, color=INK)
    ax.set_xlabel("Sampling rate after anti-aliased resampling (window 0.256 s)", fontsize=9, color=INK)
    ax.set_title("Accuracy vs. sampling rate, extended split (mean ± SD, 5 seeds)", fontsize=10, color=INK,
                 loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "sampling_rate.png")
    plt.close(fig)


def fig_per_bearing(r, name):
    acc = per_bearing(r)
    order = sorted(acc, key=lambda b: (config.label_of(b), b))
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    cls_color = {0: "#257de0", 1: "#f47230", 2: "#00b894"}
    x = np.arange(len(order))
    ax.bar(x, [acc[b] for b in order], 0.7, color=[cls_color[config.label_of(b)] for b in order],
           edgecolor="white", linewidth=1.5)
    ax.set_xticks(x, order, rotation=60, fontsize=8, color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Window accuracy", fontsize=9, color=INK)
    for c, lab in enumerate(config.CLASSES):
        ax.bar([np.nan], [np.nan], color=cls_color[c], label=lab.replace("_", " "))
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.set_title(f"Per test bearing (healthy and real damage), {name}", fontsize=10, color=INK, loc="left", pad=22)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "per_bearing.png")
    plt.close(fig)


def fig_confusion(r, name, key="int8"):
    cm = np.sum([np.array(x[key]["confusion"]) for x in r["runs"]], axis=0).astype(float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=200)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    labs = [c.replace("_", " ") for c in config.CLASSES]
    ax.set_xticks(range(3), labs, fontsize=8, color=INK)
    ax.set_yticks(range(3), labs, fontsize=8, color=INK)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.55 else INK)
    ax.set_xlabel("Predicted", fontsize=9, color=INK)
    ax.set_ylabel("True", fontsize=9, color=INK)
    ax.set_title(f"Row-normalized confusion, int8, 5 seeds pooled\n{name}", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "confusion.png")
    plt.close(fig)


def main(headline=None):
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load()
    md = ["# Results\n", "Generated by `scripts/analyze.py` from `results/runs/*.json`.\n", table(runs), ""]
    fig_leakage(runs)
    fig_rate(runs)
    if headline is None:
        cands = [k for k in runs if k[0] == "extended"]
        headline = max(cands, key=lambda k: stat(runs[k])[0]) if cands else None
    if headline:
        name = f"{LABEL[headline[1]]}, {headline[2] // 1000} kHz"
        fig_per_bearing(runs[headline], name)
        fig_confusion(runs[headline], name)
        md += [f"\nHeadline configuration: `{headline}`", "", "Per-bearing window accuracy (mean over seeds):", ""]
        md += [f"- {b}: {a:.2f}" for b, a in sorted(per_bearing(runs[headline]).items())]
    sysf = ROOT / "results" / "system" / "system_test.json"
    if sysf.exists():
        md += ["", "## System test (QEMU)", "", "```json", sysf.read_text(), "```"]
    (ROOT / "results" / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:3 + len(runs) + 2]))


if __name__ == "__main__":
    h = None
    if len(sys.argv) == 4:
        h = (sys.argv[1], sys.argv[2], int(sys.argv[3]))
    main(h)
