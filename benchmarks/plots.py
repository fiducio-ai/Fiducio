"""Benchmark figures, drawn in a light and a dark variant for the documentation.

Library identity is colour (categorical slots 1-4, validated with the dataviz palette script)
plus marker shape, and every point is labelled, so colour is never the only cue. All plots use a
single axis scale per panel; the tables on the page carry the exact values.
"""

from __future__ import annotations

import csv
from pathlib import Path

import adapters
import data
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, ScalarFormatter
from matplotlib.transforms import Bbox

plt.switch_backend("Agg")  # figures are written to files, never shown

LIBS = {  # name: (light colour, dark colour, marker)
    "fiducio": ("#2a78d6", "#3987e5", "o"),
    "netcal": ("#eb6834", "#d95926", "s"),
    "torch-uncertainty": ("#1baf7a", "#199e70", "^"),
    "dirichletcal": ("#eda100", "#c98500", "D"),
}
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", grid="#e6e5e1"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", grid="#333331"),
}
METHODS = [m for m in adapters.ADAPTERS if m != "identity"]
LIB_OF = {m: cls.lib for m, (cls, _) in adapters.ADAPTERS.items()}
SCENARIO_TITLES = {
    "over": "over-confident",
    "under": "under-confident",
    "bias": "class bias",
    "rare": "rare class (~1%)",
}


def _colour(lib, mode):
    return LIBS[lib][0 if mode == "light" else 1]


def _setup(mode):
    t = THEMES[mode]
    plt.rcParams.update(
        {
            "figure.facecolor": t["surface"],
            "axes.facecolor": t["surface"],
            "savefig.facecolor": t["surface"],
            "text.color": t["ink"],
            "axes.labelcolor": t["ink2"],
            "xtick.color": t["ink2"],
            "ytick.color": t["ink2"],
            "axes.edgecolor": t["grid"],
            "font.size": 10,
        }
    )
    return t


def _clean(ax, t, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)


def _plain_log(axis, ticks):
    """Log axis with a few plain-number ticks (matplotlib's default 3x10^2 labels collide)."""
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(ScalarFormatter())
    axis.set_minor_formatter(NullFormatter())


def _legend_handles(mode):
    return [
        Line2D([], [], marker=m, color=_colour(lib, mode), linestyle="", markersize=9, label=lib)
        for lib, (_c, _d, m) in LIBS.items()
    ]


def calibration(ok, mode, path):
    """NLL excess over the oracle and ECE for 4 classes, one column per scenario."""
    t = _setup(mode)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4), sharex="row", sharey=True)
    rows = [("NLL − oracle NLL (lower is better)", "nll"), ("ECE (lower is better)", "ece")]
    ypos = {m: i for i, m in enumerate(reversed(METHODS))}
    for j, scenario in enumerate(data.SCENARIOS):
        d = ok[(ok.scenario == scenario) & (ok.C == 4)]
        oracle = d[d.method == "oracle"].set_index("seed")
        for i, (label, col) in enumerate(rows):
            ax = axes[i, j]
            _clean(ax, t)
            for m in METHODS:
                g = d[d.method == m].set_index("seed")
                v = (g[col] - oracle[col]) if col == "nll" else g[col]
                if v.empty:
                    continue
                ci = 1.96 * v.std() / len(v) ** 0.5
                lib = LIB_OF[m]
                ax.errorbar(
                    v.mean(),
                    ypos[m],
                    xerr=ci,
                    fmt=LIBS[lib][2],
                    color=_colour(lib, mode),
                    markersize=7,
                    capsize=2,
                    linewidth=1.2,
                )
            if col == "ece":
                ax.axvline(oracle[col].mean(), color=t["ink2"], linestyle=":", linewidth=1)
            if j == 0:
                ax.xaxis.set_major_locator(MaxNLocator(4))
            if i == 0:
                ax.set_title(SCENARIO_TITLES[scenario], color=t["ink"], fontsize=11)
            if j == 0:
                ax.set_ylabel(label, color=t["ink2"], fontsize=9)
    for row in axes:
        row[0].set_xlim(left=0)
    axes[0, 0].set_yticks(list(ypos.values()), list(ypos))
    fig.suptitle(
        f"Calibration quality, 4 classes (mean ± 95% CI over {int(ok.seed.nunique())} seeds; "
        "dotted line: oracle ECE)",
        color=t["ink"],
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.legend(
        handles=_legend_handles(mode),
        loc="lower center",
        ncol=4,
        frameon=False,
        labelcolor=t["ink2"],
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def scaling(sc, mode, path):
    """Fit time and peak memory from 100k to 1M voxels (log axes): hollow = 100k, filled = 1M."""
    t = _setup(mode)
    sc = sc[(sc.status == "ok") & (sc.method != "identity")]
    if sc.empty:
        Path(path).unlink(missing_ok=True)
        return
    sizes = sorted(sc.n.unique())
    lo, hi = sizes[0], sizes[-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    ypos = {m: i for i, m in enumerate(reversed(METHODS))}
    for ax, (col, label) in zip(
        axes,
        [("fit_s", "fit time (s, log scale)"), ("peak_rss_mb", "peak memory (MB, log scale)")],
        strict=True,
    ):
        _clean(ax, t)
        ax.set_xscale("log")
        for m in METHODS:
            a = sc[(sc.method == m) & (sc.n == lo)]
            b = sc[(sc.method == m) & (sc.n == hi)]
            if a.empty or b.empty:
                continue
            lib = LIB_OF[m]
            c, y = _colour(lib, mode), ypos[m]
            x0, x1 = a[col].iloc[0], b[col].iloc[0]
            ax.plot([x0, x1], [y, y], color=c, linewidth=1.5, zorder=1)
            ax.plot(
                x0,
                y,
                LIBS[lib][2],
                color=t["surface"],
                markeredgecolor=c,
                markeredgewidth=1.8,
                markersize=9,
                zorder=2,
            )
            ax.plot(
                x1,
                y,
                LIBS[lib][2],
                color=c,
                markeredgecolor=t["surface"],
                markeredgewidth=1.2,
                markersize=10,
                zorder=3,
            )
        ax.set_xlabel(label)
    _plain_log(axes[0].xaxis, [0.1, 1, 10])
    _plain_log(axes[1].xaxis, [300, 500, 1000, 2000, 5000])
    axes[0].set_yticks(list(ypos.values()), list(ypos))
    fig.suptitle(
        f"Scaling: hollow = {lo:,} voxels, filled = {hi:,} voxels "
        f"(4 classes, {int(sc.threads.iloc[0])} threads)",
        color=t["ink"],
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.legend(
        handles=_legend_handles(mode),
        loc="lower center",
        ncol=4,
        frameon=False,
        labelcolor=t["ink2"],
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _label_points(fig, ax, entries):
    """Annotate each ``(x, y, label, colour)`` point, trying offsets until labels do not collide."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = 7 * fig.dpi / 72  # marker radius plus edge, in display pixels
    occupied = []
    for x, y, _label, _colour in entries:
        px, py = ax.transData.transform((x, y))
        occupied.append(Bbox.from_extents(px - pad, py - pad, px + pad, py + pad))
    axes_box = ax.get_window_extent(renderer)
    offsets = [
        (8, 6),
        (8, -12),
        (-8, 6),
        (-8, -12),
        (8, 16),
        (-8, 16),
        (8, -22),
        (-8, -22),
        (14, 0),
        (-14, 0),
        (18, 10),
        (-18, 10),
        (18, -16),
        (-18, -16),
        (0, 14),
        (0, -18),
        (24, 18),
        (-24, 18),
        (24, -24),
        (-24, -24),
    ]
    for x, y, label, colour in entries:
        placed = None
        for dx, dy in offsets:
            ha = "center" if dx == 0 else ("left" if dx > 0 else "right")
            va = "center" if dy == 0 else ("bottom" if dy > 0 else "top")
            text = ax.annotate(
                label,
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                va=va,
                color=colour,
                fontsize=9,
                zorder=5,
            )
            box = text.get_window_extent(renderer).expanded(1.08, 1.12)
            if (
                any(box.overlaps(other) for other in occupied)
                or not axes_box.contains(box.x0, box.y0)
                or not axes_box.contains(box.x1, box.y1)
            ):
                text.remove()
                continue
            placed = box
            break
        if placed is None:
            dx, dy = offsets[0]
            text = ax.annotate(
                label,
                (x, y),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="left",
                va="bottom",
                color=colour,
                fontsize=9,
                zorder=5,
            )
            placed = text.get_window_extent(renderer)
        occupied.append(placed)


def tradeoff(sc, mode, path):
    """Fit time against peak memory at the largest size; lower left is better."""
    t = _setup(mode)
    sc = sc[(sc.status == "ok") & (sc.method != "identity")]
    if sc.empty:
        Path(path).unlink(missing_ok=True)
        return
    sc = sc[sc.n == sc.n.max()]
    fig, ax = plt.subplots(figsize=(8, 5.8))
    _clean(ax, t, grid="both")
    ax.set_xscale("log")
    ax.set_yscale("log")
    entries = []
    # Draw Fiducio last so its marker sits above netcal's where the two TS points overlap.
    for lib in reversed(list(LIBS)):
        g = sc[sc.lib == lib]
        if g.empty:
            continue
        c = _colour(lib, mode)
        ax.plot(
            g.fit_s,
            g.peak_rss_mb,
            LIBS[lib][2],
            color=c,
            markeredgecolor=t["surface"],
            markeredgewidth=1.2,
            markersize=11,
            linestyle="",
        )
        for r in g.itertuples():
            entries.append((r.fit_s, r.peak_rss_mb, r.method.split(" ")[-1], c))
    entries.sort(key=lambda item: (item[0], item[1]))
    ax.set_xlim(ax.get_xlim()[0] * 0.7, ax.get_xlim()[1] * 2.2)
    ax.set_ylim(ax.get_ylim()[0] * 0.7, ax.get_ylim()[1] * 1.6)
    _plain_log(ax.xaxis, [0.5, 1, 2, 5, 10, 20])
    _plain_log(ax.yaxis, [400, 600, 1000, 2000, 5000, 10000])
    ax.set_xlabel("fit time (s, log scale)")
    ax.set_ylabel("peak memory (MB, log scale)")
    ax.set_title(
        f"Cost of fitting {int(sc.n.max()):,} voxels, 4 classes: lower left is better",
        color=t["ink"],
        fontsize=12,
        loc="left",
    )
    _label_points(fig, ax, entries)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(
        handles=_legend_handles(mode),
        loc="lower center",
        ncol=4,
        frameon=False,
        labelcolor=t["ink2"],
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def scaling_gpu(rows, mode, path):
    """CUDA fit time, transform time and allocated VRAM across input sizes."""
    rows = [r for r in rows if r["device"] == "cuda" and r["status"] == "ok"]
    if not rows:
        Path(path).unlink(missing_ok=True)
        return
    t = _setup(mode)
    sizes = sorted({int(r["n"]) for r in rows})
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    markers = dict(zip(methods, ("o", "s", "^", "D", "v", "P", "X"), strict=False))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True)
    columns = (
        ("fit_s", "Median fit time (s)"),
        ("transform_s", "Median transform time (s)"),
        ("peak_vram_mb", "Peak allocated VRAM (MB)"),
    )
    handles = []
    for method in methods:
        method_rows = sorted((r for r in rows if r["method"] == method), key=lambda r: int(r["n"]))
        lib = LIB_OF[method]
        color, marker = _colour(lib, mode), markers[method]
        handles.append(
            Line2D([], [], color=color, marker=marker, linewidth=1.2, markersize=7, label=method)
        )
        xs = [int(r["n"]) for r in method_rows]
        for ax, (column, label) in zip(axes, columns, strict=True):
            ys = [float(r[column]) for r in method_rows]
            ax.plot(xs, ys, color=color, linewidth=1.2, zorder=1)
            for x, y in zip(xs, ys, strict=True):
                ax.plot(
                    x,
                    y,
                    marker,
                    color=color,
                    markerfacecolor=t["surface"] if x == sizes[0] else color,
                    markeredgecolor=color,
                    markeredgewidth=1.5,
                    markersize=8,
                    zorder=2,
                )
            _clean(ax, t, grid="both")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("voxels (hollow = smaller input)", color=t["ink2"])
            ax.set_ylabel(label, color=t["ink2"])
            ax.set_xticks(
                sizes,
                [f"{n / 1_000_000:g}M" if n >= 1_000_000 else f"{n / 1_000:g}k" for n in sizes],
            )
    gpu = next((r.get("gpu") for r in rows if r.get("gpu")), "CUDA device")
    fig.suptitle(
        f"GPU scaling on {gpu}: CUDA methods only (filled = larger input)",
        color=t["ink"],
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.16, 1, 0.92))
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        labelcolor=t["ink2"],
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_all(ok, sc, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in THEMES:
        calibration(ok, mode, out_dir / f"calibration-{mode}.png")
        scaling(sc, mode, out_dir / f"scaling-{mode}.png")
        tradeoff(sc, mode, out_dir / f"tradeoff-{mode}.png")
    gpu_path = Path(__file__).parent / "results" / "scaling-gpu.csv"
    if gpu_path.exists():
        with gpu_path.open(newline="") as f:
            gpu = list(csv.DictReader(f))
        for mode in THEMES:
            scaling_gpu(gpu, mode, out_dir / f"scaling-gpu-{mode}.png")
