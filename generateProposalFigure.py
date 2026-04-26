"""make_fig1.py
==============
Figure 1, Left panel for MOSAIQ — SPARSE+MPS narrative.

Main panel : sorted |v| on log-y for H2O (or H4). The K-sized SPARSE
             head is shaded; the bulk is labeled "MPS bulk" with the
             bond-dimension chi* annotated.
Inset      : bipartition singular-value spectrum at every cut k=1..m-1,
             with horizontal cap at chi* showing all retained
             singular values dominate the truncated tail; this is the
             visual evidence for "low-entanglement => bounded-bond MPS".

Both panels use the actual THC ALS output of `mosaiq_prelim`, not stylized
data. Outputs are saved to Figures/h2o_alpha_log.png (replaces the
existing image referenced in the .tex).

Usage:
  python make_fig1.py                 # H2O (default, matches proposal text)
  python make_fig1.py --mol H4        # H4 (more dramatic chi*=2)
  python make_fig1.py --side-by-side  # both, stacked
"""
from __future__ import annotations

import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, "/home/claude/work")
from mosaiq_THC import MOLECULES, mo_integrals, thc_als, prep_magnitudes


# ---------------------------------------------------------------
def amplitude_vector(name, M_thc=40):
    spec = MOLECULES[name]
    _, _, h1, eri, _ = mo_integrals(spec["atom"], spec["basis"])
    chi_thc, Z_thc, _, relerr = thc_als(eri, M_thc)
    alpha = prep_magnitudes(chi_thc, Z_thc, h1)
    a = np.sort(np.abs(alpha))[::-1]
    N = len(a)
    m = max(1, int(np.ceil(np.log2(N))))
    a_pad = np.zeros(2**m); a_pad[:N] = a
    lam = float(np.sum(a_pad))
    v = np.sqrt(a_pad / lam)
    return v, lam, m, N, relerr


def bipartition_svs(v, m):
    """Singular values of v reshaped as (2^k) x (2^(m-k)) for k=1..m-1."""
    return [np.linalg.svd(v.reshape(2**k, 2**(m - k)), compute_uv=False)
            for k in range(1, m)]


# ---------------------------------------------------------------
def draw_one(ax, v, lam, m, N, name, K, chi_star, show_xlabel=True):
    """Sorted-|v| plot, linear x, log y. SPARSE head + MPS bulk labeled."""
    idx = np.arange(N)
    nz = v[:N] > 0

    ymin, ymax = 5e-4, 0.6

    # SPARSE head shading (narrow, on the left)
    ax.add_patch(Rectangle((-2, ymin), K + 2, ymax - ymin,
                           facecolor="#bdbdbd", alpha=0.45, zorder=1))
    # MPS bulk shading
    ax.add_patch(Rectangle((K, ymin), N - K + 2, ymax - ymin,
                           facecolor="#dbe7f5", alpha=0.45, zorder=1))

    # data
    ax.scatter(idx[nz], v[:N][nz], s=10, c="#1f3b73",
               alpha=0.85, edgecolors="none", zorder=3)

    # boundary marker
    ax.axvline(K, color="#444", ls="--", lw=0.9, alpha=0.8, zorder=2)

    # labels with leader arrows: SPARSE label sits above-left of the narrow
    # head region with an arrow pointing into it; MPS label centered in bulk.
    ax.annotate(rf"SPARSE ($K{{=}}{K}$)",
                xy=(K / 2.0, 0.18),
                xytext=(N * 0.18, 0.42),
                fontsize=14, color="#303030", fontweight="bold",
                ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="#555",
                                lw=0.9, shrinkA=0, shrinkB=2))
    ax.text(N * 0.62, 0.42,
            rf"MPS bulk ($\chi^\star{{=}}{chi_star}$)",
            ha="center", va="center", fontsize=14,
            color="#1f3b73", fontweight="bold")

    ax.set_xlim(-N * 0.02, N * 1.04)
    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)
    if show_xlabel:
        ax.set_xlabel("sorted index $i$", fontsize=14)
    ax.set_ylabel(r"$|v_i| = \sqrt{|\alpha_i|/\lambda}$", fontsize=14)
    ax.tick_params(labelsize=11)
    ax.grid(True, which="both", alpha=0.22, lw=0.5)
    ax.text(0.97, 0.04, f"{name}: $m{{=}}{m},~\\lambda{{=}}{lam:.1f}$",
            transform=ax.transAxes, fontsize=12, color="#303030",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", fc="white",
                      ec="#999", lw=0.6, alpha=0.9))


# ---------------------------------------------------------------
# Operating points (smallest chi giving F >= 0.999, from earlier sweep)
OP = {
    "H2O": dict(K=8, chi_star=4),
    "H4":  dict(K=8, chi_star=2),
    "LiH": dict(K=8, chi_star=4),
    "BeH2":dict(K=8, chi_star=4),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol", default="H2O", choices=list(OP.keys()))
    ap.add_argument("--side-by-side", action="store_true",
                    help="Stack H2O above H4 in one figure (for comparison).")
    ap.add_argument("--out",
                    default="./figs/h2o_alpha_log.png")
    args = ap.parse_args()

    if args.side_by_side:
        fig, axes = plt.subplots(2, 1, figsize=(8.0, 8.0))
        for ax, mol in zip(axes, ["H2O", "H4"]):
            v, lam, m, N, _ = amplitude_vector(mol)
            draw_one(ax, v, lam, m, N, mol,
                     OP[mol]["K"], OP[mol]["chi_star"],
                     show_xlabel=(mol == "H4"))
        fig.subplots_adjust(left=0.10, right=0.98, top=0.97,
                            bottom=0.08, hspace=0.22)
        out = args.out.replace(".png", "_sidebyside.png")
    else:
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        v, lam, m, N, _ = amplitude_vector(args.mol)
        draw_one(ax, v, lam, m, N, args.mol,
                 OP[args.mol]["K"], OP[args.mol]["chi_star"])
        fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.16)
        out = args.out

    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()