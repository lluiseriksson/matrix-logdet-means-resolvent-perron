"""Generate publication-quality vector figures for Track BI (ARR-2026-5YYY4EJ9RR8XNRWF)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def make_figures() -> None:
    res = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # ------------------------------------------------------------------
    # Figure 1: (a) Thm 3.1 Fourth-order Gauss-AGM Loewner gap vs classical AM-HM
    #           (b) Thm 4.1 Maclaurin-Schur resolvent ceiling vs Gil and Henrici
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    r31 = res["theorem_31"]["rows"]
    labels = [r"Mild ($\kappa=3.4$)", r"Moderate ($\kappa=15.4$)", r"Steep ($\kappa=61.0$)"]
    x = np.arange(3)
    w = 0.25
    ax1.bar(x - w, [r["tr_classical_gap"] for r in r31], width=w, color="#B91C1C", label=r"Classical gap $\mathrm{Tr}(A\nabla B - A!B)$")
    ax1.bar(x,     [r["tr_AM_err"] for r in r31], width=w, color="#D97706", label=r"AM excess $\mathrm{Tr}(A\nabla B - A\sharp B)$")
    ax1.bar(x + w, [r["tr_agm_gap"] for r in r31], width=w, color="#0B5394", label=r"Thm. 3.1 4th-order AHM gap ($57\times$ tighter)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Trace enclosure width (log scale)")
    ax1.set_title(r"(a) Fourth-order Loewner enclosure of $A \sharp B$ ($n=8$)")
    ax1.set_ylim(2e-3, 18.0)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, axis="y", which="both", alpha=0.22)

    # Panel (b): Resolvent bounds on Jordan block J_n (d(z)=1.5) vs n = 4..14
    ns = np.arange(4, 15)
    d_z = 1.5
    hen, gil, mac, ex_r = [], [], [], []
    for n_val in ns:
        N = np.diag(np.ones(n_val - 1), 1)
        ex_r.append(float(np.linalg.norm(np.linalg.inv(d_z * np.eye(n_val) - N), 2)))
        nf = math.sqrt(n_val - 1.0)
        hen.append(sum((nf / d_z) ** k for k in range(n_val)) / d_z)
        gil.append(sum(((nf / d_z) ** k) / math.sqrt(math.factorial(k)) for k in range(n_val)) / d_z)
        mac.append(sum(math.sqrt(math.comb(n_val - 1, k)) * ((nf / (d_z * math.sqrt(n_val - 1))) ** k) for k in range(n_val)) / d_z)

    ax2.semilogy(ns, hen, color="#B91C1C", lw=1.8, ls="--", label="Henrici (1962) Frobenius ceiling")
    ax2.semilogy(ns, gil, color="#D97706", lw=1.8, ls="-.", label=r"Gil $1/\sqrt{k!}$ ceiling")
    ax2.semilogy(ns, mac, color="#0B5394", lw=2.2, marker="o", ms=4.0, label="Thm. 4.1 Maclaurin–Schur ceiling")
    ax2.semilogy(ns, ex_r, color="#111827", lw=1.6, ls=":", label=r"Exact $\|(zI - J_n)^{-1}\|_2$")
    ax2.set_xlabel(r"Jordan block dimension $n$ ($d(z) = 1.5$)")
    ax2.set_ylabel(r"Resolvent norm $\|(zI - J_n)^{-1}\|_2$")
    ax2.set_title(r"(b) Resolvent tightening on $J_n$ ($551\times$ at $n=12$)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax2.grid(True, which="both", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_means_and_resolvent.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) Thm 2.1 Log-det 2-moment Stieltjes sandwich vs [ln a, ln m_1]
    #           (b) Thm 5.1 Geometric-mean rebalanced Perron-root brackets
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    r21 = res["theorem_21"]["rows"]
    cats21 = ["Bimodal\n" + r"($\kappa=10^2$)", "Geometric\n" + r"($\kappa=10^2$)", "Power-law\n" + r"($\kappa=10^4$)", "Spiked\n" + r"($\kappa=500$)"]
    y_pos = np.arange(len(cats21))
    for i, r in enumerate(r21):
        ax1.plot([r["crude_lb"], r["jensen_ub"]], [i + 0.14, i + 0.14], color="#B45309", lw=3.0, alpha=0.65,
                 label=r"Classical $[\ln a, \ln m_1]$" if i == 0 else None)
        ax1.plot([r["lb_ours"], r["ub_ours"]], [i - 0.14, i - 0.14], color="#0B5394", lw=3.5,
                 label="Thm. 2.1 2-moment Stieltjes" if i == 0 else None)
        ax1.plot(r["exact"], i, "ko", ms=5.5, zorder=5, label=r"Exact $\frac{1}{n}\ln\det A$" if i == 0 else None)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(cats21)
    ax1.set_xlabel(r"Normalized log-determinant $\frac{1}{n}\ln\det A$")
    ax1.set_title("(a) Two-moment Stieltjes log-det enclosures ($n=50$)")
    ax1.set_ylim(-0.55, 4.15)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)
    ax1.grid(True, axis="x", alpha=0.25)

    r51 = res["theorem_51"]["rows"]
    cats51 = ["Hub-periph.\n(n=12)", "Leslie\n(n=8)", "Log-normal\n(n=15)"]
    x51 = np.arange(3)
    w51 = 0.25
    ax2.bar(x51 - w51, [r["frob_ub"] - r["frob_lb"] for r in r51], width=w51, color="#B91C1C", label=r"Frobenius width $\max R - \min R$")
    ax2.bar(x51,       [r["cw1_ub"] - r["cw1_lb"] for r in r51], width=w51, color="#D97706", label=r"1-step $A\mathbf{1}$ width")
    ax2.bar(x51 + w51, [r["ub_ours"] - r["lb_ours"] for r in r51], width=w51, color="#0B5394", label=r"Thm. 5.1 $\sqrt{R}$-rebalanced (4–5.2$\times$)")
    ax2.set_xticks(x51)
    ax2.set_xticklabels(cats51)
    ax2.set_ylabel(r"Perron-root enclosure width $\rho_{\mathrm{ub}} - \rho_{\mathrm{lb}}$")
    ax2.set_title("(b) Rebalanced Collatz–Wielandt Perron-root width")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)
    ax2.grid(True, axis="y", alpha=0.25)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_logdet_and_perron.pdf", bbox_inches="tight")
    plt.close(fig)
    print("GENERATED BOTH VECTOR PDF FIGURES FOR TRACK BI!")


if __name__ == "__main__":
    make_figures()
