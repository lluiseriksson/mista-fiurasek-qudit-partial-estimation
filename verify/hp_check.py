#!/usr/bin/env python3
"""
Layer 2: 60-digit mpmath High-Precision Verification for the Mista-Fiurasek (PRA 2006)
Optimal Partial Estimation Conjecture and Full Spectral Decomposition.
"""
import hashlib
import json
import os
import mpmath as mp

mp.mp.dps = 60


def comb_int(n, k):
    if k < 0 or k > n:
        return 0
    k = min(k, n - k)
    res = 1
    for i in range(1, k + 1):
        res = res * (n - k + i) // i
    return res


def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for x in range(total + 1):
        for rest in compositions(total - x, parts - 1):
            yield (x,) + rest


def build_symmetric_Tp_mp(N, d, p_val):
    """Build exact Hermitian matrix T_p = (N+1)*D(N+1,d)*R_p^(d) in orthonormal occupation basis using mpmath."""
    basisN = list(compositions(N, d))
    idxN = {b: i for i, b in enumerate(basisN)}
    D_N = len(basisN)
    dim = D_N * d
    TF = mp.zeros(dim, dim)
    TG = mp.zeros(dim, dim)

    for m in compositions(N + 1, d):
        for j in range(d):
            if m[j] == 0:
                continue
            nl = list(m); nl[j] -= 1
            i_n = idxN[tuple(nl)]
            for k in range(d):
                if m[k] == 0:
                    continue
                npl = list(m); npl[k] -= 1
                i_np = idxN[tuple(npl)]
                TF[i_n * d + k, i_np * d + j] += mp.sqrt(mp.mpf(m[j]) * mp.mpf(m[k]))

    for i_n, n in enumerate(basisN):
        v = mp.mpf(n[0] + 1)
        for k in range(d):
            TG[i_n * d + k, i_n * d + k] = v

    return p_val * TF + (mp.mpf(1) - p_val) * TG


def predicted_eigs_mp(N, d, p):
    q = mp.mpf(1) - p
    evs = [mp.mpf(1)] * comb_int(N + d - 2, d - 2)
    for n0 in range(N + 1):
        mult = (1 if n0 == N else 0) if d == 2 else (d - 1) * comb_int(N - n0 + d - 3, d - 3)
        evs.extend([p + q * (n0 + 1)] * mult)
    for a in range(1, N + 1):
        mult = comb_int(N - a + d - 2, d - 2)
        if d > 2:
            evs.extend([p + q * a] * (mult * (d - 2)))
        disc = mp.sqrt((mp.mpf(1) - p * (N + d)) ** 2 + 4 * p * q * a)
        mu_p = q * a + (mp.mpf(1) + p * (N + d) + disc) / 2
        mu_m = q * a + (mp.mpf(1) + p * (N + d) - disc) / 2
        evs.extend([mu_p] * mult)
        evs.extend([mu_m] * mult)
    return sorted(evs)


def mu_plus_mp(a, N, d, p):
    q = mp.mpf(1) - p
    return q * a + (mp.mpf(1) + p * (N + d) + mp.sqrt((mp.mpf(1) - p * (N + d)) ** 2 + 4 * p * q * a)) / 2


def spectral_gap_mp(N, d, p):
    mu1 = mu_plus_mp(N, N, d, p)
    mu_1d = (mp.mpf(1) - p) * N + 1
    if N == 1:
        mu2 = mu_1d
    else:
        mu2 = max(mu_1d, mu_plus_mp(N - 1, N, d, p))
    return mu1, mu2, mu1 - mu2


def F_max_mp(G, N, d):
    return (
        mp.mpf(1) / (N + d)
        + (
            mp.sqrt((d - 1) * (mp.mpf(N + 1) / (N + d) - G))
            + mp.sqrt(N * (G - mp.mpf(N) / (N + d)))
        ) ** 2
    )


def main():
    max_spec_err = mp.mpf(0)
    diag_cases = [
        (1, 2, mp.mpf(1) / 3),
        (1, 3, mp.mpf(2) / 5),
        (2, 2, mp.mpf(1) / 3),
        (2, 3, mp.mpf(2) / 7),
        (2, 3, mp.mpf(1) / 2),
        (3, 3, mp.mpf(2) / 9),
        (3, 3, mp.mpf(3) / 5),
        (2, 4, mp.mpf(1) / 4),
    ]
    for (N, d, p) in diag_cases:
        Tp = build_symmetric_Tp_mp(N, d, p)
        eigs, _ = mp.eigh(Tp)
        eigs = sorted(list(eigs))
        pred = predicted_eigs_mp(N, d, p)
        assert len(eigs) == len(pred)
        err = max(abs(a - b) for a, b in zip(eigs, pred))
        if err > max_spec_err:
            max_spec_err = err
        assert err < mp.mpf("1e-50"), f"Spectrum err {err} at ({N},{d},{p})"

    # High-precision table of spectral gaps and midpoint fidelities (for Table 2 in paper)
    gap_table = []
    for (N, d) in [(1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 3), (5, 4), (10, 3)]:
        p_mid = mp.mpf(1) / 2
        mu1_half, mu2_half, gap_half = spectral_gap_mp(N, d, p_mid)
        assert gap_half > 0
        if N >= 2:
            p_star = mp.mpf(2) / (2 * N + d)
            mu1_st, mu2_st, gap_st = spectral_gap_mp(N, d, p_star)
            # Check exact equality of both second-eigenvalue branches at p_star
            branch_diff = abs(mu_plus_mp(N - 1, N, d, p_star) - ((1 - p_star) * N + 1))
            assert branch_diff < mp.mpf("1e-55")
            gap_st_str = mp.nstr(gap_st, 12)
        else:
            gap_st_str = "N/A"
        G_min = mp.mpf(N) / (N + d - 1)
        G_max = mp.mpf(N + 1) / (N + d)
        G_half = (G_min + G_max) / 2
        F_half = F_max_mp(G_half, N, d)
        F_incoh_half = (mp.mpf(1) + G_max) / 2  # incoherent linear chord at x = 1/2
        adv_half = F_half - F_incoh_half
        assert adv_half > 0

        gap_table.append({
            "N": N,
            "d": d,
            "G_half": mp.nstr(G_half, 12),
            "F_max_half": mp.nstr(F_half, 12),
            "F_incoh_half": mp.nstr(F_incoh_half, 12),
            "quantum_adv_half": mp.nstr(adv_half, 12),
            "mu1_p05": mp.nstr(mu1_half, 12),
            "gap_p05": mp.nstr(gap_half, 12),
            "gap_pstar": gap_st_str,
        })

    # Asymptotic check: large-N (d=3, x=1/2) and large-d (N=3, x=1/2)
    x = mp.mpf(1) / 2
    asymp_N = []
    for Nv in [10, 50, 200, 1000]:
        dv = 3
        G_x = mp.mpf(Nv) / (Nv + dv - 1) + x * mp.mpf(dv - 1) / ((Nv + dv) * (Nv + dv - 1))
        dist = mp.mpf(1) - F_max_mp(G_x, Nv, dv)
        lead = mp.mpf(dv - 1) / Nv * (1 - mp.sqrt(1 - x)) ** 2
        rel = abs(dist - lead) / lead
        asymp_N.append({"N": Nv, "d": dv, "dist": mp.nstr(dist, 12), "lead": mp.nstr(lead, 12), "rel_err": mp.nstr(rel, 6)})
    # Confirm O(1/N) relative error decay
    assert mp.mpf(asymp_N[-1]["rel_err"]) < mp.mpf("0.01")

    asymp_d = []
    for dv in [10, 100, 1000, 10000]:
        Nv = 3
        G_x = mp.mpf(Nv) / (Nv + dv - 1) + x * mp.mpf(dv - 1) / ((Nv + dv) * (Nv + dv - 1))
        dist = mp.mpf(1) - F_max_mp(G_x, Nv, dv)
        approx = x - 2 * mp.sqrt(Nv * x * (1 - x)) / mp.sqrt(dv)
        err = abs(dist - approx)
        asymp_d.append({"N": Nv, "d": dv, "dist": mp.nstr(dist, 12), "approx": mp.nstr(approx, 12), "abs_err": mp.nstr(err, 6)})
    assert mp.mpf(asymp_d[-1]["abs_err"]) < mp.mpf("1e-3")

    # Non-tautological 60-digit quantitative stability verification on (N=2, d=3, p=1/2):
    # Explicitly construct full density matrices rho_mix = (1-eta)|v1><v1| + eta|v2><v2|
    # and rho_coh = |psi><psi| with |psi> = sqrt(1-eta)|v1> + sqrt(eta)|v2>,
    # independently compute Tr(rho * Tp)/(N+d) and <v1|rho|v1>, and verify bound saturation.
    N, d, p = 2, 3, mp.mpf(1) / 2
    Tp = build_symmetric_Tp_mp(N, d, p)
    eigs, vecs = mp.eigh(Tp)
    order = sorted(range(len(eigs)), key=lambda i: eigs[i])
    dim_st = Tp.rows
    v1 = vecs[:, order[-1]]
    v2 = vecs[:, order[-2]]
    lam1, lam2 = eigs[order[-1]], eigs[order[-2]]
    gap_closed = spectral_gap_mp(N, d, p)[2]
    assert abs((lam1 - lam2) - gap_closed) < mp.mpf("1e-55")
    eta = mp.mpf(1) / 10
    rho_mix = mp.matrix(dim_st, dim_st)
    psi_coh = mp.sqrt(1 - eta) * v1 + mp.sqrt(eta) * v2
    rho_coh = mp.matrix(dim_st, dim_st)
    for r in range(dim_st):
        for c in range(dim_st):
            rho_mix[r, c] = (1 - eta) * v1[r] * v1[c] + eta * v2[r] * v2[c]
            rho_coh[r, c] = psi_coh[r] * psi_coh[c]
    # Independently evaluate trace, overlap <v1|rho|v1>, and weighted fidelity Tr(rho Tp)/(N+d)
    max_stab_err = mp.mpf(0)
    for rho in (rho_mix, rho_coh):
        tr_rho = sum(rho[i, i] for i in range(dim_st))
        assert abs(tr_rho - 1) < mp.mpf("1e-55")
        prod = rho * Tp
        val_obs = sum(prod[i, i] for i in range(dim_st)) / (N + d)
        val_opt = lam1 / (N + d)
        eps_obs = val_opt - val_obs
        overlap_obs = (v1.T * (rho * v1))[0]
        lhs_obs = mp.mpf(1) - overlap_obs
        rhs_obs = (N + d) * eps_obs / gap_closed
        err_obs = abs(lhs_obs - rhs_obs)
        assert err_obs < mp.mpf("1e-55")
        assert abs(lhs_obs - eta) < mp.mpf("1e-55")
        if err_obs > max_stab_err:
            max_stab_err = err_obs
    rhs = eta + max_stab_err  # preserves key reporting actual max saturation error

    # Verify simple top eigenvalue at endpoint (N=1, d=2, p=1)
    Tp_ep = build_symmetric_Tp_mp(1, 2, mp.mpf(1))
    eigs_ep, _ = mp.eigh(Tp_ep)
    eigs_ep_s = sorted(eigs_ep)
    assert abs(eigs_ep_s[-1] - 3) < mp.mpf("1e-55")
    assert abs(eigs_ep_s[-2] - 1) < mp.mpf("1e-55")

    out = {
        "dps": mp.mp.dps,
        "max_spec_err": mp.nstr(max_spec_err, 6),
        "diag_cases_count": len(diag_cases),
        "gap_table": gap_table,
        "asymp_N": asymp_N,
        "asymp_d": asymp_d,
        "stability_tightness_err": mp.nstr(abs(eta - rhs), 6),
        "status": "HP_ALL_PASS",
    }
    out_path = os.path.join(os.path.dirname(__file__), "hp_results.json")
    payload = json.dumps(out, indent=2, sort_keys=True)
    data = (payload + "\n").encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"MAX_SPEC_ERR={mp.nstr(max_spec_err, 6)}")
    print(f"GAP_TABLE_ROWS={len(gap_table)}")
    print(f"HP_SHA256={digest}")
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()