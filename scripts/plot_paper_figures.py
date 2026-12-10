#!/usr/bin/env python3
"""plot_paper_figures.py — publication PDF figures for the R-res low-budget audit.

Renders (idempotently) from the canonical result tables:

    results/canonical_tables/three_domain_full_reference.json      -> fig1
    results/canonical_tables/same_pixel_upscale_probe.json          -> fig2
    results/canonical_tables/roi_readout_160_and_auto_locator.json  -> fig3
    results/canonical_tables/screenspot_resolution_phase.json       -> fig4
        (produced by a later GPU run; the figure is skipped, not failed,
         while the file is absent)

into assets/figures/*.pdf.

Hard rules honoured here:
  * every number drawn in a figure is looked up from the canonical tables
    (only record_ids, display labels, palette hexes and layout constants are
    hard-coded);
  * pure matplotlib, Agg backend, vector PDF output at 7.0in double-column
    width, footers wrapped so the saved page stays inside the column width;
  * Okabe-Ito colour-blind-safe palette, fixed method->colour mapping;
  * text >= 6.5 pt throughout, serif (DejaVu Serif), uniform errorbar caps.

Run:  python3 scripts/plot_paper_figures.py
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TABLE_DIR = REPO / "results" / "canonical_tables"
OUTDIR = REPO / "assets" / "figures"
SAVE_FMT = "pdf"  # the QA driver may switch this to "png"
PNG_DPI = 300

# ---------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------
FIGSIZE = (7.0, 2.95)           # double-column width, two side-by-side panels
ECAP = 2.5                      # uniform errorbar capsize (points)
GRID_C, GRID_A = "#b0b0b0", 0.3  # light-grey grid, value axis only
INK = "#333333"

# Okabe-Ito colour-blind-safe palette, hard-coded hexes.
OI = {
    "black": "#000000",
    "gray": "#999999",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

# One colour per method, identical across all figures.
ARM_COLOR = {
    "full": OI["gray"],                       # Full reference
    "rres20": OI["green"],                    # native R-res (reference star)
    "native": OI["green"],                    # same method, oc160 panel
    "hawk20": OI["vermillion"],               # HAWK line (warm = token pruning)
    "hawk_entropy20": OI["orange"],
    "hawk_facility20": OI["skyblue"],
    "hawk_entropy_facility20": OI["purple"],
    "eadp20": OI["blue"],
    "question_uniform118": OI["yellow"],      # whole-image +18% anchors
    "uniform118": OI["black"],
    "context_lowcrop": OI["skyblue"],         # known-box crop of low-quality pixels
    "context_sourcecrop": OI["vermillion"],   # known-box crop of source pixels
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "savefig.pad_inches": 0.012,
})


# ---------------------------------------------------------------------------
# table access
# ---------------------------------------------------------------------------
def load_table(stem: str) -> dict:
    """Return {record_id: record} plus table-level metadata under '_table'."""
    path = TABLE_DIR / f"{stem}.json"
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    idx = {r["record_id"]: r for r in doc["records"]}
    idx["_table"] = doc
    return idx


def rid(t: dict, key: str) -> dict:
    if key not in t:
        raise KeyError(f"record_id '{key}' not found in table "
                       f"'{t['_table'].get('table_id', '?')}'")
    return t[key]


def get(t: dict, key: str, field: str, default=None):
    v = rid(t, key).get(field)
    return default if v is None else v


def est(t: dict, key: str) -> float:
    return float(rid(t, key)["estimate"])


def ci(t: dict, key: str):
    r = rid(t, key)
    lo, hi = r.get("ci95_low"), r.get("ci95_high")
    return (None, None) if lo is None or hi is None else (float(lo), float(hi))


def extra(t: dict, key: str) -> dict:
    return rid(t, key).get("extra") or {}


def fmt_ci(t: dict, key: str, nd: int = 2) -> str:
    lo, hi = ci(t, key)
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]" if lo is not None else "no CI"


# ---------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------
def grid_value_axis(ax, horizontal: bool = False):
    """Faint grid on the *value* axis only (y for bars, x for barh)."""
    ax.grid(axis="x" if horizontal else "y", color=GRID_C, alpha=GRID_A,
            linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)


def bracket(ax, x1, x2, y, text, color=INK, tick=1.8, fontsize=7.2):
    """Horizontal comparison bracket (ticks pointing down, label above)."""
    ax.plot([x1, x1], [y - tick, y], color=color, lw=0.7, zorder=6)
    ax.plot([x2, x2], [y - tick, y], color=color, lw=0.7, zorder=6)
    ax.plot([x1, x2], [y, y], color=color, lw=0.7, zorder=6)
    ax.text((x1 + x2) / 2.0, y + 0.7, text, ha="center", va="bottom",
            fontsize=fontsize, color=color, zorder=6)


def anchored_diff(ax, x, base, d, lo, hi, color=INK):
    """Draw a paired contrast (difference d, CI [lo, hi] pp) at true scale on a
    score axis by anchoring it on `base`: the marker sits at base+d and the
    whisker spans [base+lo, base+hi]."""
    ax.errorbar(x, base + d, yerr=[[d - lo], [hi - d]], fmt="o", ms=3.2,
                mfc=color, mec=color, ecolor=color, elinewidth=0.9,
                capsize=ECAP, capthick=0.9, zorder=6, clip_on=False)


def new_figure():
    return plt.figure(figsize=FIGSIZE)


def add_footer(fig, text: str, wrap_at: int = 128):
    """Wrap the source footnote into the 7in column so tight-bbox export stays
    within the double-column width. 128 chars at 6.5pt DejaVu Serif ≈ 6.7in."""
    lines = textwrap.wrap(text, wrap_at)
    y = 0.010 + (len(lines) - 1) * 0.041
    for ln in lines:
        fig.text(0.006, y, ln, fontsize=6.5, color="#555555", ha="left",
                 va="bottom")
        y -= 0.041


def save_fig(fig, name: str, footer: str):
    add_footer(fig, footer)
    path = (OUTDIR / name).with_suffix(f".{SAVE_FMT}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format=SAVE_FMT, bbox_inches="tight",
                **({"dpi": PNG_DPI} if SAVE_FMT == "png" else {}))
    plt.close(fig)
    try:
        shown = path.relative_to(REPO)
    except ValueError:
        shown = path
    print(f"  wrote {shown}")
    return path


# ---------------------------------------------------------------------------
# figure 1 — visual tokens vs wall clock
# ---------------------------------------------------------------------------
HAWK_ARMS = ["full", "hawk20", "hawk_entropy20", "hawk_facility20",
             "hawk_entropy_facility20", "eadp20", "rres20"]
ARM_DISP = {
    "full": "Full",
    "hawk20": "HAWK20",
    "hawk_entropy20": "HAWK+ent",
    "hawk_facility20": "HAWK+fac",
    "hawk_entropy_facility20": "HAWK+ent+fac",
    "eadp20": "EADP20",
    "rres20": "R-res",
    "question_uniform118": "Q-trig +18%",
    "uniform118": "all +18%",
}
DOMAINS = ["TextVQA_VAL", "ChartQA_TEST", "RealWorldQA"]
DOMAIN_LABEL = {"TextVQA_VAL": "TextVQA VAL", "ChartQA_TEST": "ChartQA TEST",
                "RealWorldQA": "RealWorldQA"}
DOMAIN_MARKER = {"TextVQA_VAL": "o", "ChartQA_TEST": "s", "RealWorldQA": "^"}
PRUNED_ORDER = ["hawk20", "hawk_entropy20", "hawk_facility20",
                "hawk_entropy_facility20", "eadp20"]
DODGE = 58.0      # horizontal offset (tokens) between same-budget arms in a stack
# points that carry an on-figure quality label (see README: the five
# same-budget pruned variants would otherwise overplot each other's labels)
F1_LABELED = {"full", "hawk20", "eadp20", "rres20"}
_STAR_SHIFT = {"TextVQA_VAL": -30.0, "ChartQA_TEST": 35.0, "RealWorldQA": 0.0}
_FULL_SHIFT = {"TextVQA_VAL": 0.0, "ChartQA_TEST": 110.0, "RealWorldQA": 0.0}


def _f1_x(t, arm, dom):
    """Scatter x: measured K (+ small dodge for legibility)."""
    x = float(extra(t, f"hawk.{arm}.{dom}")["mean_visual_k"])
    if arm in PRUNED_ORDER:
        x += (PRUNED_ORDER.index(arm) - 2) * DODGE
    elif arm == "rres20":
        x += _STAR_SHIFT[dom]
    elif arm == "full":
        x += _FULL_SHIFT[dom]
    return x


def _f1_label_offset(arm, dom):
    """Label (dx pt, dy pt, ha) tuned so quality numbers stay readable."""
    return {
        "full": {"TextVQA_VAL": (9, 4, "left"), "ChartQA_TEST": (-9, -4, "right"),
                 "RealWorldQA": (-9, 0, "right")},
        "hawk20": {"TextVQA_VAL": (0, -13, "center"),
                   "ChartQA_TEST": (0, -24, "center"),
                   "RealWorldQA": (0, -13, "center")},
        "eadp20": {"TextVQA_VAL": (0, -13, "center"),
                   "ChartQA_TEST": (0, -24, "center"),
                   "RealWorldQA": (0, -13, "center")},
        "rres20": {"TextVQA_VAL": (0, -11, "center"),
                   "ChartQA_TEST": (-9, 10, "right"),
                   "RealWorldQA": (9, -10, "left")},
    }[arm][dom]


def fig1():
    t = load_table("three_domain_full_reference")

    def ms(arm, dom):
        return est(t, f"hawk.lat.{arm}.{dom}")

    def q(arm, dom):
        return est(t, f"hawk.{arm}.{dom}")

    fig = new_figure()
    ax = fig.add_axes((0.068, 0.33, 0.475, 0.49))
    grid_value_axis(ax)

    pts = [(arm, dom, _f1_x(t, arm, dom), ms(arm, dom), q(arm, dom))
           for arm in HAWK_ARMS for dom in DOMAINS]
    anchors = [(arm, float(extra(t, f"anchors.lat.{arm}.TextVQA_VAL")["mean_visual_tokens"]),
                est(t, f"anchors.lat.{arm}.TextVQA_VAL"),
                est(t, f"anchors.{arm}.TextVQA_VAL"))
               for arm in ("question_uniform118", "uniform118")]

    for arm, dom, x, y, _ in pts:
        if arm == "rres20":                       # reference star, near true K
            ax.plot(x, y, marker="*", ms=12, color=ARM_COLOR[arm],
                    mec="white", mew=0.7, alpha=0.95, zorder=5)
        else:
            ax.plot(x, y, marker=DOMAIN_MARKER[dom], ms=4.3, color=ARM_COLOR[arm],
                    mec="white", mew=0.45, alpha=0.85, zorder=4)
    for arm, x, y, _ in anchors:
        ax.plot(x, y, marker="X", ms=5.6, color=ARM_COLOR[arm],
                mec="white", mew=0.5, alpha=0.95, zorder=6)

    # quality annotation: estimate of the *arm_quality* row of the point's own panel
    for arm, dom, x, y, qv in pts:
        if arm not in F1_LABELED:
            continue
        dx, dy, ha = _f1_label_offset(arm, dom)
        ax.annotate(f"{qv:.2f}", (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha=ha, va="center", fontsize=6.5, color=ARM_COLOR[arm])
    for arm, x, y, qv in anchors:
        dx, dy = (11, 16) if arm == "question_uniform118" else (11, -16)
        ax.annotate(f"{qv:.2f}", (x, y), textcoords="offset points", xytext=(dx, dy),
                    ha="left", va="center", fontsize=6.5, color=ARM_COLOR[arm])

    ax.set_xlim(55, 1900)
    ax.set_ylim(480, 2470)
    ax.set_xlabel("mean visual tokens delivered K (measured)")
    ax.set_ylabel("fixed-16-token end-to-end wall clock (ms)")
    ax.set_title("(a) realized token budget vs wall clock", loc="left")
    fig.suptitle("Measured K vs end-to-end wall clock: token savings ≠ latency parity",
                 fontsize=9, y=0.98)

    merged = []
    for arm in HAWK_ARMS + ["question_uniform118", "uniform118"]:
        marker = "*" if arm == "rres20" else ("X" if arm in
                 ("question_uniform118", "uniform118") else "o")
        merged.append(Line2D([], [], marker=marker, ms=10 if marker == "*" else 4.5,
                             color=ARM_COLOR[arm], mec="white", mew=0.5,
                             label=ARM_DISP[arm]))
    for d, m in DOMAIN_MARKER.items():
        merged.append(Line2D([], [], marker=m, ms=4.8, linestyle="none",
                             color="#333333", label=DOMAIN_LABEL[d]))
    ax.legend(handles=merged, loc="center", bbox_to_anchor=(0.56, 0.28),
              frameon=False, ncol=2, fontsize=6.5, handlelength=1.0,
              columnspacing=0.7, labelspacing=0.28)

    # ---- (b) speedup vs R-res, computed from the same hawk.lat rows
    ax2 = fig.add_axes((0.625, 0.33, 0.355, 0.49))
    grid_value_axis(ax2)
    w = 0.24
    for i, arm in enumerate(HAWK_ARMS):
        for j, dom in enumerate(DOMAINS):
            ratio = ms("rres20", dom) / ms(arm, dom)
            ax2.bar(i + (j - 1) * w, ratio, width=w * 0.92, color=ARM_COLOR[arm],
                    edgecolor="white", linewidth=0.4, alpha=[1.0, 0.72, 0.48][j],
                    zorder=3)
        qt = ms("rres20", "TextVQA_VAL") / ms(arm, "TextVQA_VAL")
        top = max(ms("rres20", d) / ms(arm, d) for d in DOMAINS)
        ax2.text(i + w, top + 0.02, f"{qt:.2f}", ha="center", va="bottom",
                 fontsize=6.5, color=INK)
    ax2.axhline(1.0, color=OI["green"], lw=0.9, ls=(0, (4, 2)), zorder=2)
    ax2.set_ylim(0, 1.3)
    ax2.set_xlim(-0.62, len(HAWK_ARMS) - 0.38)
    ax2.set_xticks(range(len(HAWK_ARMS)))
    # short group codes (full arm names live in the (a) legend); horizontal so
    # they never reach into the wrapped footer band
    ax2.set_xticklabels(["Full", "H20", "+ent", "+fac", "+e+f", "EADP", "R-res"],
                        fontsize=6.8)
    ax2.set_ylabel("speed vs R-res:  $t_{\\mathrm{R-res}}\\,/\\,t_{\\mathrm{arm}}$  "
                   "(line = parity)")
    ax2.set_title("(b) wall-clock ratio relative to R-res", loc="left")
    r_full = ms("full", "TextVQA_VAL") / ms("hawk20", "TextVQA_VAL")
    r_hawk = ms("rres20", "TextVQA_VAL") / ms("hawk20", "TextVQA_VAL")
    ax2.text(0.015, 0.985,
             f"HAWK20 keeps ~20% of K: only {r_full:.2f}× faster\n"
             f"than Full, and {1/r_hawk:.2f}× slower than R-res\n"
             "(TextVQA VAL; all three benchmarks agree)",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.5,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID_C, lw=0.5,
                       alpha=0.95))

    bnote = t["_table"].get("budget_note", "")
    ratio_txt = ""
    m = re.search(r"([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)%", bnote)
    if m:
        g = m.groups()
        ratio_txt = (f"realized/nominal 20% K ratio {g[0]}/{g[1]}/{g[2]}% "
                     "(table budget_note). ")
    n_par = int(get(t, "hawk.lat.full.TextVQA_VAL", "n"))
    n_req = int(get(t, "anchors.lat.rres20.TextVQA_VAL", "n"))
    footer = ("source: results/canonical_tables/three_domain_full_reference.json | "
              "two panels, not one pooled mean: HAWK points = per-parent median of "
              f"{n_par} parents × 3 repeats (hawk.lat.*); X anchors (Q-trig/all +18%) "
              f"= {n_req}-request mean, TextVQA VAL only (anchors.lat.*; "
              "x = mean_visual_tokens). " + ratio_txt +
              "Same-budget pruned arms share realized K; stacks dodged for legibility; "
              "+ent/+fac/+ent+fac points unlabeled (scores in table). Labels = arm "
              "accuracy (%) in that benchmark. (b) bars L→M→R: TextVQA / ChartQA / "
              "RealWorldQA.")
    save_fig(fig, "fig1_tokens_vs_wallclock.pdf", footer)


# ---------------------------------------------------------------------------
# figure 2 — same-pixel upscale readout decomposition
# ---------------------------------------------------------------------------
def fig2():
    t = load_table("same_pixel_upscale_probe")

    a, c = est(t, "u18.arm.A"), est(t, "u18.arm.C")
    dca = est(t, "u18.paired.C-A")
    lo, hi = ci(t, "u18.paired.C-A")
    n = int(get(t, "u18.arm.A", "n"))

    fig = new_figure()
    ax = fig.add_axes((0.065, 0.33, 0.385, 0.49))
    grid_value_axis(ax)
    for x, v, col in ((0, a, OI["green"]), (2, c, OI["yellow"])):
        ax.bar(x, v, width=0.62, color=col, edgecolor="black", linewidth=0.5, zorder=3)
        ax.text(x, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    # B: same-pixel upscale — accuracy not measured on the full run (strata only)
    ax.add_patch(Rectangle((0.69, 0), 0.62, 80.0, facecolor="none", hatch="////",
                           edgecolor=OI["gray"], lw=0.8, ls=(0, (3, 2)), zorder=2))
    ax.text(1.0, 40, "not measured\n(full VAL)\nstrata probe only", ha="center",
            va="center", fontsize=6.8, color="#555555", style="italic")
    bracket(ax, 0, 2, 90.0,
            f"paired C−A = +{dca:.3f} pp {fmt_ci(t, 'u18.paired.C-A')} (n={n})",
            fontsize=6.8)
    anchored_diff(ax, 0.5, a, dca, lo, hi)
    ax.set_xlim(-0.65, 2.65)
    ax.set_ylim(0, 102)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["A · native R-res", "B · same pixels,\nupscaled",
                        "C · whole-image\n+18% area"], fontsize=7.0)
    ax.set_ylabel("TextVQA VAL consensus score (%)")
    ax.set_title("(a) average readout of +18% same-pixel upscaling", loc="left")
    fig.suptitle("Same-pixel upscaling: a small average gain whose strict winners are "
                 "a historical-stratum ceiling", fontsize=9, y=0.98)

    # ---- (b) strict-gain stratum: counts straight from u18.strict.gain
    ax2 = fig.add_axes((0.575, 0.33, 0.405, 0.49))
    grid_value_axis(ax2)
    sg = rid(t, "u18.strict.gain")
    ex = extra(t, "u18.strict.gain")
    nsg = int(get(t, "u18.strict.gain", "n"))
    cats = [
        ("bicubic\nfull", float(sg["estimate"]), OI["blue"]),
        ("nearest\nfull", float(ex["nearest N full"]), OI["skyblue"]),
        ("both\nfull", float(ex["both full"]), OI["black"]),
        ("at least\none full", float(ex["at_least_one_full"]), OI["purple"]),
        ("both\nzero", float(ex["zero_zero"]), OI["gray"]),
    ]
    for i, (lab, v, col) in enumerate(cats):
        ax2.bar(i, v, width=0.62, color=col, edgecolor="white", linewidth=0.5,
                hatch="//" if "zero" in lab else None, zorder=3)
        ax2.text(i, v + 4, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_ylim(0, 242)
    ax2.set_xlim(-0.6, len(cats) - 0.4)
    ax2.set_xticks(range(len(cats)))
    ax2.set_xticklabels([lab for lab, _, _ in cats], fontsize=6.8)
    ax2.set_ylabel("questions")
    ax2.set_title(f"(b) strict gain stratum, N = {nsg} questions", loc="left")
    ax2.text(0.985, 0.965, "historical-stratum selection → mechanism ceiling",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.5, color=INK,
             bbox=dict(boxstyle="round,pad=0.28", fc="#F7F3E8", ec="#B8A67A", lw=0.5,
                       alpha=0.95))
    mp = re.search(r"(\d+) parents", str(rid(t, "u18.arm.A").get("notes", "")))
    parent_txt = f"ledger note: {mp.group(1)} parents behind" if mp else "ledger:"
    footer = ("source: results/canonical_tables/same_pixel_upscale_probe.json | "
              f"(a) u18.arm.A / u18.arm.C bars ({parent_txt} the n={n} panel); "
              "bracket u18.paired.C-A (published CI); whisker anchored on A's "
              "bar top at true scale; B full-VAL score never measured (u18.timing "
              f"notes) → dashed placeholder. (b) u18.strict.gain estimate + extra: "
              f"the N={nsg} questions were selected on historical A-zero→C-full "
              "outcomes, so the replication counts are a mechanism ceiling, not an "
              "unbiased estimate. U106/U112 arms exist but are not plotted.")
    save_fig(fig, "fig2_same_pixel_readout.pdf", footer)


# ---------------------------------------------------------------------------
# figure 3 — known-ROI readout -> auto-locator funnel
# ---------------------------------------------------------------------------
def fig3():
    t = load_table("roi_readout_160_and_auto_locator")

    arms = [
        ("oc160.arm.native", "native\nR-res"),
        ("oc160.arm.question_uniform118", "Q +18%"),
        ("oc160.arm.context_lowcrop", "known box\nlow-res px"),
        ("oc160.arm.context_sourcecrop", "known box\nsource px"),
    ]
    n160 = int(get(t, "oc160.arm.native", "n"))

    fig = new_figure()
    ax = fig.add_axes((0.068, 0.33, 0.375, 0.49))
    grid_value_axis(ax)
    for i, (key, lab) in enumerate(arms):
        v = est(t, key)
        lo, hi = ci(t, key)
        col = ARM_COLOR[key.split(".")[2]]
        ax.bar(i, v, width=0.6, color=col, edgecolor="black", linewidth=0.5, zorder=3)
        if lo is not None:
            ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK,
                        elinewidth=0.9, capsize=ECAP, capthick=0.9, zorder=5)
        if i == len(arms) - 1:          # tallest bar: label inside, keeps bracket lane free
            ax.text(i, v - 5.5, f"{v:.2f}", ha="center", va="top", fontsize=7.2,
                    color="white", fontweight="bold")
        else:
            ax.text(i, (hi if lo is not None else v) + 2.6, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.2)
        kmean = extra(t, key).get("visual_k_mean")
        if kmean is not None:
            ax.text(i, 3.2, f"K≈{kmean:.0f}", ha="center", va="bottom", fontsize=6.5,
                    color="#666666")
    b1 = "oc160.consensus.context_sourcecrop_minus_context_lowcrop"
    b2 = "oc160.consensus.context_sourcecrop_minus_question_uniform118"
    d1, l1, h1 = est(t, b1), *ci(t, b1)
    d2, l2, h2 = est(t, b2), *ci(t, b2)
    bracket(ax, 2, 3, 103.0, f"src−low +{d1:.2f} [{l1:.2f},{h1:.2f}]",
            tick=1.6, fontsize=6.5)
    bracket(ax, 1, 3, 114.0, f"src−Q18 +{d2:.2f} [{l2:.2f},{h2:.2f}]",
            tick=1.6, fontsize=6.5)
    ax.set_ylim(0, 127)
    ax.set_xlim(-0.62, 3.78)
    ax.set_xticks(range(4))
    ax.set_xticklabels([lab for _, lab in arms], fontsize=7.0)
    ax.set_ylabel("ten-vote consensus (%)")
    ax.set_title(f"(a) known-ROI readout, {n160} independent parents", loc="left")
    fig.suptitle("Known-ROI readout gains do not survive automatic localization",
                 fontsize=9, y=0.98)

    # ---- (b) automatic locator funnel
    ax2 = fig.add_axes((0.565, 0.33, 0.415, 0.49))
    grid_value_axis(ax2, horizontal=True)
    series = [
        ("locator.all160.384", "160-census @384 px", OI["skyblue"]),
        ("locator.pos15.384", "hist-gain-15 @384 px", OI["vermillion"]),
        ("locator.pos15.640", "hist-gain-15 @640 px", OI["purple"]),
    ]
    stages = ["pool_covers", "pool_usable", "top8_usable", "top1_usable",
              "selected_usable"]
    band = 2.2                                  # data-y units per stage band
    y_off = (0.42, 1.10, 1.78)                  # three series rows inside a band
    for st_i, st in enumerate(stages):
        for si, (key, lab, col) in enumerate(series):
            v = float(extra(t, key)[st])
            n = int(get(t, key, "n"))
            y = st_i * band + y_off[si]
            ax2.barh(y, v, height=0.52, color=col, edgecolor="white",
                     linewidth=0.4, zorder=3)
            zero = (v == 0 and "pos15" in key)
            ax2.text(v + 3.0, y, f"{v:.0f}/{n}", ha="left", va="center",
                     fontsize=6.5, color=OI["vermillion"] if zero else col,
                     fontweight="bold" if zero else "normal")
            if zero:
                ax2.text(v + 0.5, y, "×", ha="center", va="center", fontsize=8,
                         color=OI["vermillion"], fontweight="bold")
    # series key painted in the free right column beside the top band
    for si, (_, lab, col) in enumerate(series):
        ax2.text(68, y_off[si], lab, ha="left", va="center", fontsize=6.5,
                 color=col)
    ax2.set_yticks([i * band + band / 2 for i in range(len(stages))])
    ax2.set_yticklabels(stages, fontsize=7.0)
    ax2.set_ylim(len(stages) * band, 0)         # funnel flows top-down
    ax2.set_xlim(0, 96)
    ax2.set_xticks([0, 25, 50, 75])
    ax2.set_xlabel("questions reaching each stage (counts annotated n/N)")
    sel384 = float(extra(t, "locator.pos15.384")["selected_usable"])
    n384 = int(get(t, "locator.pos15.384", "n"))
    ax2.set_title(f"(b) auto-locator funnel: {sel384:.0f}/{n384} reach "
                  f"selection at 384 px", loc="left")
    hm = rid(t, "locator.pos15.heatmap.384")
    av = "autroi.val.auto-native"
    ax2.text(0.985, 0.02,
             f"note: {int(float(hm['estimate']))}/{int(hm['n'])} gold boxes\n"
             "have no above-threshold\n"
             "heatmap pixel at 384 px:\n"
             "miss starts in pixels.\n"
             "full VAL auto−native =\n"
             f"{est(t, av):.2f} pp {fmt_ci(t, av)}",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK,
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRID_C, lw=0.5,
                       alpha=0.95))
    footer = ("source: results/canonical_tables/roi_readout_160_and_auto_locator.json | "
              "(a) oc160.arm.* consensus bars with recomputed absolute 95% "
              "parent-bootstrap CIs; bracket labels are paired contrasts (pp) from "
              "oc160.consensus.* with published CI: lower src−low, upper src−Q18, "
              "where src = known-box source crop, low = known-box low-res crop, Q18 = "
              "Q +18%. All four arms stay within the native "
              "visual-token budget (K≈ row). (b) stage counts from extra of "
              "locator.all160.384 / locator.pos15.384 / locator.pos15.640; note box "
              "from locator.pos15.heatmap.384 and autroi.val.auto-native.")
    save_fig(fig, "fig3_roi_to_auto_funnel.pdf", footer)


# ---------------------------------------------------------------------------
# figure 4 — resolution phase transition (awaits the GPU run)
# ---------------------------------------------------------------------------
FIG4_STEM = "screenspot_resolution_phase"


def fig4():
    path = TABLE_DIR / f"{FIG4_STEM}.json"
    if not path.exists():
        print(f"  [skip] fig4: {path.relative_to(REPO)} not present yet — waiting for "
              "the ScreenSpot resolution-phase GPU run; re-run this script once "
              "tools/build_canonical_tables.py emits it (figs 1–3 above are always "
              "re-rendered idempotently).")
        return None
    try:
        t = load_table(FIG4_STEM)
        rows = [r for r in t.values() if isinstance(r, dict)]

        import re as _re
        _budget = _re.compile(r"(whole|roi)(\d{3,4})")

        def budget_of(r):
            m = _budget.search(str(r.get("record_id", "")))
            return int(m.group(2)) if m else None

        # x = realized tokens of the paired latency row (accuracy rows carry no K)
        tokens = {}
        for r in rows:
            if r.get("record_type") == "latency_arm":
                e = r.get("extra") or {}
                b = budget_of(r)
                if b is not None and e.get("mean_actual_tokens"):
                    kind = "whole" if str(r.get("record_id", "")).startswith("whole") else "roi"
                    tokens[(kind, b)] = float(e["mean_actual_tokens"])

        def k_of(r):
            kind = "whole" if str(r.get("record_id", "")).startswith("whole") else "roi"
            b = budget_of(r)
            if b is not None and (kind, b) in tokens:
                return tokens[(kind, b)]
            e = r.get("extra") or {}
            for key in ("mean_actual_tokens", "mean_visual_k", "K"):
                if e.get(key) is not None:
                    return float(e[key])
            return float(b) if b is not None else float("nan")

        def series(name_part):
            out = [r for r in rows
                   if _re.fullmatch(name_part + r"\d{3,4}\.accuracy", str(r.get("record_id", "")))
                   and r.get("record_type") in ("arm_quality", "accuracy_arm")
                   and r.get("estimate") is not None]
            return sorted(out, key=k_of)

        whole, roi = series("whole"), series("roi")
        lat = [r for r in rows if r.get("record_type") == "latency_arm"]
        if not whole or not roi:
            raise ValueError("expected whole-image and low-res+ROI arm_quality rows")

        fig = new_figure()
        ax = fig.add_axes((0.068, 0.33, 0.53, 0.49))
        grid_value_axis(ax)
        for rows_, lab, col in ((whole, "whole-image @ K", OI["skyblue"]),
                                (roi, "low-res global + known ROI (K−256)",
                                 OI["vermillion"])):
            xs = [k_of(r) for r in rows_]
            ys = [float(r["estimate"]) for r in rows_]
            los = [float(r.get("ci95_low", r["estimate"])) for r in rows_]
            his = [float(r.get("ci95_high", r["estimate"])) for r in rows_]
            ax.errorbar(xs, ys,
                        yerr=[[y - lo for y, lo in zip(ys, los)],
                              [hi - y for y, hi in zip(ys, his)]],
                        fmt="-o", ms=4.2, color=col, ecolor=col, elinewidth=0.9,
                        capsize=ECAP, capthick=0.9, mfc="white", mec=col, label=lab)
        cross = next((r for r in rows if r.get("record_id") == "crossover"), None)
        cross_k = None
        if cross:
            extra = cross.get("extra") or {}
            if extra.get("accuracy_crossing") is not None:
                cross_k = float(extra["accuracy_crossing"])
        if cross_k is not None:
            ax.axvline(cross_k, color=INK, lw=0.9, ls=(0, (4, 2)))
            ax.text(cross_k + 4, ax.get_ylim()[1] * 0.99,
                    " ROI >= whole\n (first scanned K)", rotation=90,
                    ha="left", va="top", fontsize=6.4, color=INK)
        ax.set_xlabel("mean visual tokens delivered K per request")
        ax.set_ylabel("accuracy (%)")
        ax.legend(loc="lower right", frameon=False, fontsize=6.8)
        ax.set_title("(a) accuracy vs realized token budget", loc="left")
        fig.suptitle("1K→4K resolution phase transition (ScreenSpot-Pro, known-ROI oracle): "
                     "whole-image budget vs low-res + local re-sharpening", fontsize=9, y=0.98)

        ax2 = fig.add_axes((0.672, 0.33, 0.308, 0.49))
        grid_value_axis(ax2)
        if lat:
            for part, lab, col in (("whole", "whole-image", OI["skyblue"]),
                                   ("roi", "low-res + ROI", OI["vermillion"])):
                pts_ = sorted((r for r in lat
                               if part in (str(r.get("record_id", "")) + " " +
                                           str(r.get("subject", ""))).lower()),
                              key=k_of)
                if pts_:
                    ax2.plot([k_of(r) for r in pts_],
                             [float(r["estimate"]) for r in pts_], "-s", ms=3.8,
                             color=col, mfc="white", mec=col, label=lab)
            ax2.set_ylabel("end-to-end wall clock (ms)")
            ax2.set_xlabel("mean visual tokens K")
            ax2.set_title("(b) latency vs budget", loc="left")
            ax2.legend(loc="upper left", frameon=False, fontsize=6.8)
        else:
            diffs = []
            for rw in whole:
                rr = min(roi, key=lambda r: abs(k_of(r) - k_of(rw)))
                if abs(k_of(rr) - k_of(rw)) / max(k_of(rw), 1.0) < 0.08:
                    diffs.append((k_of(rw), float(rr["estimate"]) - float(rw["estimate"])))
            diffs.sort()
            ax2.plot([d[0] for d in diffs], [d[1] for d in diffs], "-o", ms=4.2,
                     color=OI["green"], mfc="white", mec=OI["green"])
            ax2.axhline(0, color=OI["gray"], lw=0.8)
            ax2.set_ylabel("ROI arm − whole-image arm (pp)")
            ax2.set_xlabel("mean visual tokens K")
            ax2.set_title("(b) accuracy gap vs budget", loc="left")
        save_fig(fig, "fig4_resolution_phase.pdf",
                 f"source: results/canonical_tables/{FIG4_STEM}.json  |  "
                 "rendered by scripts/plot_paper_figures.py from the canonical table; "
                 "95% intervals as recorded per row; ROI arm is an oracle-localized ceiling "
                 "(gold box +15% margin, centered); marker at the first scanned budget "
                 "where the paired ROI advantage is significant (crossover record).")
        return path
    except Exception as exc:  # never break the other figures
        print(f"  [skip] fig4: {path.name} exists but could not be plotted ({exc}); "
              "adjust fig4() to the final schema and re-run.")
        plt.close("all")
        return None


# ---------------------------------------------------------------------------
def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print(f"plotting from {TABLE_DIR} -> {OUTDIR}")
    fig1()
    fig2()
    fig3()
    fig4()
    print("done.")


if __name__ == "__main__":
    sys.exit(main())
