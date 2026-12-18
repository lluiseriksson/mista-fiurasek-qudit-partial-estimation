#!/usr/bin/env python3
"""
Generate publication-grade 300-DPI vector/PDF figures for the Mista-Fiurasek (2006)
resolution using 60-digit mpmath evaluation for all plotted curves.
"""
import os
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

mp.mp.dps = 60

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
})

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def ellipse_boundary_mp(a, N, d, npts=300):
    """Upper and lower curves of block ellipse E_a in (G, F) coordinates via mpmath."""
    b = N + d - 1 - a
    gs, f_up, f_lo = [], [], []
    for k in range(npts + 1):
        # z = alpha^2 in [0, 1] using cosine clustering for smooth endpoints
        th = mp.pi * k / npts
        z = (1 - mp.cos(th)) / 2
        g = (mp.mpf(a) + z) / (N + d)
        t1 = mp.sqrt(mp.mpf(a) * z)
        t2 = mp.sqrt(mp.mpf(b) * (1 - z))
        fu = (1 + (t1 + t2) ** 2) / (N + d)
        fl = (1 + (t1 - t2) ** 2) / (N + d)
        gs.append(float(g))
        f_up.append(float(fu))
        f_lo.append(float(fl))
    return np.array(gs), np.array(f_up), np.array(f_lo)


def make_fig1():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=300)
    configs = [(2, 3, "(a) Two qutrits ($N=2, d=3$)"), (3, 4, "(b) Three ququarts ($N=3, d=4$)")]
    colors_mid = ["#8da0cb", "#a6d854", "#ffd92f"]

    for ax, (N, d, title) in zip(axes, configs):
        G_low = float(mp.mpf(1) / (N + d))
        G_anti = float(mp.mpf(1) / (N + d - 1))
        G_min = float(mp.mpf(N) / (N + d - 1))
        G_max = float(mp.mpf(N + 1) / (N + d))

        # Plot intermediate ellipses E_a
        for a in range(1, N + 1):
            gs, fu, fl = ellipse_boundary_mp(a, N, d, 240)
            if a == 1:
                ax.fill_between(gs, fl, fu, color="#fc8d62", alpha=0.18, zorder=1)
                ax.plot(gs, fu, color="#d95f02", ls="--", lw=1.1, label=r"Block $E_1$ (anti-est. arc)" if a == 1 else None)
                ax.plot(gs, fl, color="#d95f02", ls=":", lw=0.8, alpha=0.7)
            elif a == N:
                ax.fill_between(gs, fl, fu, color="#66c2a5", alpha=0.22, zorder=2)
                ax.plot(gs, fu, color="#1b9e77", ls="-", lw=1.2, alpha=0.6)
                ax.plot(gs, fl, color="#1b9e77", ls=":", lw=0.8, alpha=0.7)
            else:
                ax.fill_between(gs, fl, fu, color=colors_mid[(a - 2) % len(colors_mid)], alpha=0.18, zorder=1)
                ax.plot(gs, fu, color="#7570b3", ls="-.", lw=1.0, label=rf"Interior block $E_{{{a}}}$")
                ax.plot(gs, fl, color="#7570b3", ls=":", lw=0.7, alpha=0.7)

        # Highlight exact outer boundary of R(N, d):
        # 1. Left anti-estimation arc (a=1, G in [G_low, G_anti])
        g1, fu1, _ = ellipse_boundary_mp(1, N, d, 300)
        m1 = g1 <= G_anti + 1e-12
        ax.plot(g1[m1], fu1[m1], color="#d95f02", lw=2.2, zorder=5)

        # 2. Disturbance-free plateau F = 1 for G in [G_anti, G_min]
        ax.plot([G_anti, G_min], [1.0, 1.0], color="#1f78b4", lw=2.3, label=r"Plateau $F_{\max}=1$", zorder=5)

        # 3. Mista-Fiurasek Pareto frontier (a=N, G in [G_min, G_max])
        gN, fuN, _ = ellipse_boundary_mp(N, N, d, 300)
        mN = gN >= G_min - 1e-12
        ax.plot(gN[mN], fuN[mN], color="#0b5345", lw=2.5, label=r"Optimal frontier $F_{\max}(G)$", zorder=6)

        # 4. Incoherent mixing chord
        ax.plot([G_min, G_max], [1.0, G_max], color="#e31a1c", ls="--", lw=1.3, label="Incoherent mixture", zorder=5)

        # 5. Bottom floor & vertical sides of R(N, d)
        ax.plot([G_low, G_max], [G_low, G_low], color="#333333", lw=1.5, label=r"Floor $F_{\min}=\frac{1}{N+d}$", zorder=4)
        ax.plot([G_low, G_low], [G_low, float(mp.mpf(N + d - 1) / (N + d))], color="#333333", lw=1.3, zorder=4)
        ax.plot([G_max, G_max], [G_low, G_max], color="#333333", lw=1.3, zorder=4)

        # Mark key vertices
        pts_x = [G_low, G_anti, G_min, G_max, G_max]
        pts_y = [G_low, 1.0, 1.0, G_max, G_low]
        ax.scatter(pts_x, pts_y, color="#111111", s=22, zorder=7)

        ax.set_title(title)
        ax.set_xlabel(r"Mean estimation fidelity $G$")
        ax.set_ylabel(r"Mean output fidelity $F$")
        ax.set_xlim(G_low - 0.04, G_max + 0.04)
        ax.set_ylim(G_low - 0.05, 1.05)
        ax.grid(True, ls=":", alpha=0.4)
        ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_tradeoff_region.pdf"), bbox_inches="tight")
    plt.close(fig)


def mu_plus(a, N, d, p):
    q = mp.mpf(1) - p
    return q * a + (1 + p * (N + d) + mp.sqrt((1 - p * (N + d)) ** 2 + 4 * p * q * a)) / 2


def make_fig2():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=300)

    # Panel (a): Top eigenvalues of T_p for (N=3, d=3) showing crossover at p_* = 2/9
    ax = axes[0]
    N, d = 3, 3
    ps = [mp.mpf(k) / 400 for k in range(401)]
    pf = np.array([float(p) for p in ps])
    mu1 = np.array([float(mu_plus(N, N, d, p)) for p in ps])
    mu_nm1 = np.array([float(mu_plus(N - 1, N, d, p)) for p in ps])
    mu_1d = np.array([float((1 - p) * N + 1) for p in ps])
    mu_nm2 = np.array([float(mu_plus(1, N, d, p)) for p in ps])
    p_star = float(mp.mpf(2) / (2 * N + d))
    y_star = float((1 - mp.mpf(2) / (2 * N + d)) * N + 1)

    ax.plot(pf, mu1, color="#0b5345", lw=2.3, label=r"$\mu_+(N)$ (unique top, $a=3$)")
    ax.plot(pf, mu_nm1, color="#1f78b4", lw=1.7, ls="--", label=r"$\mu_+(N-1)$ (interior $a=2$)")
    ax.plot(pf, mu_1d, color="#d95f02", lw=1.7, ls="-.", label=r"$\mu_{\mathrm{1D}}^{\max}=(1-p)N+1$")
    ax.plot(pf, mu_nm2, color="#7570b3", lw=1.2, ls=":", label=r"$\mu_+(1)$ (interior $a=1$)")
    ax.axvline(p_star, color="#444444", ls=":", lw=1.1)
    ax.scatter([p_star], [y_star], color="#e31a1c", s=38, zorder=6, label=rf"Crossover $p_* = \frac{{2}}{{9}}$")
    ax.set_title(r"(a) Leading spectrum of $T_p$ ($N=3, d=3$)")
    ax.set_xlabel(r"Weight parameter $p \in [0, 1]$")
    ax.set_ylabel(r"Scaled eigenvalue of $T_p$")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    # Panel (b): Strict spectral gap Delta(N, d, p) across several (N, d)
    ax = axes[1]
    styles = [
        (2, 3, "#1b9e77", "-"),
        (3, 3, "#1f78b4", "--"),
        (3, 5, "#d95f02", "-."),
        (5, 4, "#7570b3", ":"),
    ]
    for Nv, dv, col, ls in styles:
        gaps = []
        for p in ps:
            m1 = mu_plus(Nv, Nv, dv, p)
            m2 = max((1 - p) * Nv + 1, mu_plus(Nv - 1, Nv, dv, p))
            gaps.append(float(m1 - m2))
        ax.plot(pf, gaps, color=col, ls=ls, lw=1.9, label=rf"$N={Nv}, d={dv}$ ($p_*=\frac{{2}}{{{2*Nv+dv}}}$)")
        p_st = mp.mpf(2) / (2 * Nv + dv)
        g_st = float(mu_plus(Nv, Nv, dv, p_st) - ((1 - p_st) * Nv + 1))
        ax.scatter([float(p_st)], [g_st], color=col, s=26, zorder=5)

    ax.set_title(r"(b) Exact spectral gap $\Delta(N, d, p) = \mu_+(N) - \mu_{(2)}$")
    ax.set_xlabel(r"Weight parameter $p \in [0, 1]$")
    ax.set_ylabel(r"Spectral gap $\Delta(N, d, p)$")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_spectral_gap.pdf"), bbox_inches="tight")
    plt.close(fig)


def dist_exact_mp(x, N, d):
    G_min = mp.mpf(N) / (N + d - 1)
    G_max = mp.mpf(N + 1) / (N + d)
    G = G_min + x * (G_max - G_min)
    F = mp.mpf(1) / (N + d) + (
        mp.sqrt((d - 1) * (G_max - G)) + mp.sqrt(N * (G - mp.mpf(N) / (N + d)))
    ) ** 2
    return mp.mpf(1) - F


def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=300)
    xs = [mp.mpf(k) / 300 for k in range(301)]
    xf = np.array([float(x) for x in xs])

    # Panel (a): Large-N scaling N*(1 - F_max(x)) / (d - 1) -> (1 - sqrt(1 - x))^2
    ax = axes[0]
    d = 4
    univ = np.array([float((1 - mp.sqrt(1 - x)) ** 2) for x in xs])
    ax.plot(xf, univ, color="#111111", lw=2.3, label=r"Limit $(1-\sqrt{1-x})^2$")
    for Nv, col, ls in [(2, "#d95f02", ":"), (5, "#7570b3", "-."), (20, "#1f78b4", "--"), (100, "#1b9e77", "-")]:
        vals = np.array([float(Nv * dist_exact_mp(x, Nv, d) / (d - 1)) for x in xs])
        ax.plot(xf, vals, color=col, ls=ls, lw=1.6, label=rf"$N={Nv}, d={d}$")
    ax.set_title(r"(a) Universal large-$N$ disturbance law ($d=4$)")
    ax.set_xlabel(r"Normalized information gain $x = (G - G_{\min})/(G_{\max} - G_{\min})$")
    ax.set_ylabel(r"Rescaled disturbance $\frac{N}{d-1}(1 - F_{\max})$")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    # Panel (b): Large-d limit 1 - F_max(x) -> x with O(d^{-1/2}) quantum coherent advantage
    ax = axes[1]
    N = 3
    ax.plot(xf, xf, color="#111111", lw=2.1, ls="--", label=r"Classical limit $1 - F_{\max} = x$")
    for dv, col, ls in [(3, "#1b9e77", "-"), (10, "#1f78b4", "-."), (50, "#7570b3", ":"), (400, "#d95f02", "-")]:
        vals = np.array([float(dist_exact_mp(x, N, dv)) for x in xs])
        ax.plot(xf, vals, color=col, ls=ls, lw=1.6, label=rf"$d={dv}$ ($N={N}$)")
    ax.set_title(r"(b) High-dimensional convergence ($N=3$)")
    ax.set_xlabel(r"Normalized information gain $x$")
    ax.set_ylabel(r"Minimum disturbance $1 - F_{\max}(x)$")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_asymptotics.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("FIGURES_ALL_GENERATED")