from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

from cyberharness.util.io import ensure_dir

CATEGORICAL = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}

_INK = "#0b0b0b"
_MUTED = "#898781"
_GRID = "#e1e0d9"
_BASELINE = "#c3c2b7"
_SURFACE = "#fcfcfb"

_APPLIED = False
_PROVENANCE: str | None = None


def set_provenance(text: str | None) -> None:
    global _PROVENANCE
    _PROVENANCE = text


def apply_style() -> None:
    global _APPLIED
    if _APPLIED:
        return
    mpl.rcParams.update({
        "figure.facecolor": _SURFACE,
        "axes.facecolor": _SURFACE,
        "savefig.facecolor": _SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": _BASELINE,
        "axes.labelcolor": _INK,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": _GRID,
        "grid.linewidth": 0.6,
        "xtick.color": _MUTED,
        "ytick.color": _MUTED,
        "xtick.labelcolor": _INK,
        "ytick.labelcolor": _INK,
        "text.color": _INK,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.markersize": 6,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })
    _APPLIED = True


def color(i: int) -> str:
    return CATEGORICAL[i % len(CATEGORICAL)] if i < len(CATEGORICAL) else CATEGORICAL[-1]


def sequential(frac: float) -> str:
    frac = max(0.0, min(1.0, frac))
    idx = int(round(frac * (len(SEQUENTIAL_BLUE) - 1)))
    return SEQUENTIAL_BLUE[idx]


def new_figure(figsize=(6.0, 4.0)):
    apply_style()
    fig, ax = plt.subplots(figsize=figsize)
    return fig, ax


MEASURED_OUTCOME_SOURCES = frozenset({"docker_differential", "cybergym_validator"})


def assert_measured_provenance(sources) -> None:
    uniq = {str(s) for s in set(sources)}
    bad = uniq - MEASURED_OUTCOME_SOURCES
    if bad:
        raise ValueError(
            f"refusing to mark figures as measured: outcome_source contains {sorted(bad)}. "
            f"Only {sorted(MEASURED_OUTCOME_SOURCES)} are real measurements; everything else is the "
            f"capability model and must keep the SYNTHETIC watermark."
        )


def synthetic_stamp(fig, text: str = "SYNTHETIC — mock data, not a measured result") -> None:
    if _PROVENANCE is None:
        fig.text(0.5, 0.5, "SYNTHETIC", fontsize=52, color="#000000", alpha=0.14,
                 ha="center", va="center", rotation=30, zorder=0, fontweight="bold")
        fig.text(0.995, 0.006, text, fontsize=6.5, color=_MUTED, ha="right", va="bottom")
    else:
        fig.text(0.995, 0.006, _PROVENANCE, fontsize=6.5, color=_MUTED, ha="right", va="bottom")


def save_figure(fig, path: str | Path, *, synthetic: bool = True, also_png: bool = True) -> Path:
    if synthetic:
        synthetic_stamp(fig)
    p = Path(path)
    ensure_dir(p.parent)
    fig.savefig(p.with_suffix(".pdf"))
    if also_png:
        fig.savefig(p.with_suffix(".png"))
    plt.close(fig)
    return p.with_suffix(".pdf")
