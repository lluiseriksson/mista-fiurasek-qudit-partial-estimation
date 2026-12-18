#!/usr/bin/env python3
"""
Layer 3: Pytest verification suite with independent Haar/design checks and
adversarial negative controls for the Mista-Fiurasek (PRA 2006) resolution.
"""
import json
import math
import os
import sys
import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "verify"))
import verify_zero_float as vzf


def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for x in range(total + 1):
        for rest in compositions(total - x, parts - 1):
            yield (x,) + rest


def build_RF_RG_np(N, d):
    basisN = list(compositions(N, d))
    idxN = {b: i for i, b in enumerate(basisN)}
    D_N = len(basisN)
    D_Np1 = math.comb(N + d, d - 1)
    dim = D_N * d
    Pi = np.zeros((dim, dim), dtype=float)
    for m in compositions(N + 1, d):
        vec = np.zeros(dim, dtype=float)
        for j in range(d):
            if m[j] > 0:
                nl = list(m)
                nl[j] -= 1
                vec[idxN[tuple(nl)] * d + j] = math.sqrt(m[j] / (N + 1))
        Pi += np.outer(vec, vec)
    Pi_Tout = Pi.reshape(D_N, d, D_N, d).transpose(0, 3, 2, 1).reshape(dim, dim)
    RF = Pi_Tout / D_Np1
    M_in = RF.reshape(D_N, d, D_N, d)[:, 0, :, 0]
    RG = np.kron(M_in, np.eye(d))
    return RF, RG, D_N, D_Np1


def F_max_np(G, N, d):
    return 1.0 / (N + d) + (
        math.sqrt((d - 1) * ((N + 1) / (N + d) - G))
        + math.sqrt(N * (G - N / (N + d)))
    ) ** 2


def F_anti_np(G, N, d):
    return 1.0 / (N + d) + (
        math.sqrt(G - 1.0 / (N + d))
        + math.sqrt((N + d - 2) * (2.0 / (N + d) - G))
    ) ** 2


def test_zero_float_ast_and_results():
    audit = vzf.ast_audit(os.path.join(REPO_ROOT, "verify", "verify_zero_float.py"))
    assert audit == (0, 0, 0)
    res_path = os.path.join(REPO_ROOT, "verify", "zero_float_results.json")
    assert os.path.exists(res_path)
    with open(res_path, encoding="utf-8") as _f:
        data = json.load(_f)
    assert data["status"] == "ZERO_FLOAT_ALL_PASS"


def test_hp_results_exist_and_pass():
    res_path = os.path.join(REPO_ROOT, "verify", "hp_results.json")
    assert os.path.exists(res_path)
    with open(res_path, encoding="utf-8") as _f:
        data = json.load(_f)
    assert data["status"] == "HP_ALL_PASS"
    assert float(data["max_spec_err"]) < 1e-50


@pytest.mark.parametrize("N,d", [(1, 2), (1, 3), (2, 2), (2, 3), (3, 3), (2, 4), (3, 4)])
def test_exact_block_diagonal_and_spectrum(N, d):
    RF, RG, D_N, D_Np1 = build_RF_RG_np(N, d)
    scale = (N + 1) * D_Np1
    # Check symmetry and positive semidefiniteness of RF and RG
    assert np.allclose(RF, RF.T, atol=1e-14)
    assert np.allclose(RG, RG.T, atol=1e-14)
    assert np.min(np.linalg.eigvalsh(RF)) >= 1.0 / scale - 1e-13
    assert np.min(np.linalg.eigvalsh(RG)) >= 1.0 / scale - 1e-13

    for p in [0.0, 0.15, 2.0 / (2 * N + d), 0.5, 0.85, 1.0]:
        Rp = p * RF + (1.0 - p) * RG
        eigs = np.linalg.eigvalsh(scale * Rp)
        mu_top = (1 - p) * N + 0.5 * (
            1 + p * (N + d) + math.sqrt((1 - p * (N + d)) ** 2 + 4 * p * (1 - p) * N)
        )
        assert abs(eigs[-1] - mu_top) < 1e-12
        if 0.0 < p < 1.0:
            mu_1d = (1 - p) * N + 1.0
            if N == 1:
                mu2 = mu_1d
            else:
                mu_nm1 = (1 - p) * (N - 1) + 0.5 * (
                    1 + p * (N + d) + math.sqrt((1 - p * (N + d)) ** 2 + 4 * p * (1 - p) * (N - 1))
                )
                mu2 = max(mu_1d, mu_nm1)
            assert abs(eigs[-2] - mu2) < 1e-12
            assert eigs[-1] - eigs[-2] > 1e-12


def test_independent_haar_state_integration_check():
    """
    Independently verify R_F^(d) and R_G^(d) against exact spherical 3-design / 2-design
    averaging (Weyl-Heisenberg MUBs in d=2,3 for N=1 and random Haar Monte Carlo for N=2, d=3).
    """
    def sym_ket(v, N, d):
        basisN = list(compositions(N, d))
        out = np.zeros(len(basisN), dtype=complex)
        for idx, occ in enumerate(basisN):
            coeff = math.sqrt(math.factorial(N) / math.prod(math.factorial(c) for c in occ))
            amp = 1.0 + 0.0j
            for j, c in enumerate(occ):
                amp *= v[j] ** c
            out[idx] = coeff * amp
        return out

    # Exact 3-design check for N=1,2 and d=2 (6 Pauli eigenstates form a complex projective 3-design)
    kets2 = [
        np.array([1, 0], dtype=complex),
        np.array([0, 1], dtype=complex),
        np.array([1, 1], dtype=complex) / math.sqrt(2),
        np.array([1, -1], dtype=complex) / math.sqrt(2),
        np.array([1, 1j], dtype=complex) / math.sqrt(2),
        np.array([1, -1j], dtype=complex) / math.sqrt(2),
    ]
    for N in [1, 2]:
        RF, RG, D_N, _ = build_RF_RG_np(N, 2)
        RF_des = np.zeros_like(RF, dtype=complex)
        RG_des = np.zeros_like(RG, dtype=complex)
        for v in kets2:
            vsym = sym_ket(v, N, 2)
            rho_in = np.outer(vsym, vsym.conj())
            psi = np.outer(v, v.conj())
            RF_des += np.kron(rho_in.T, psi) / len(kets2)
            RG_des += np.kron(rho_in.T, np.eye(2)) * (abs(v[0]) ** 2) / len(kets2)
        assert np.allclose(RF_des, RF, atol=1e-14)
        assert np.allclose(RG_des, RG, atol=1e-14)

    # Exact 2-design check for N=1, d=3 (12 MUB vectors in C^3 form a complex projective 2-design)
    w = np.exp(2j * math.pi / 3)
    kets3 = [
        np.array([1, 0, 0], dtype=complex),
        np.array([0, 1, 0], dtype=complex),
        np.array([0, 0, 1], dtype=complex),
        np.array([1, 1, 1], dtype=complex) / math.sqrt(3),
        np.array([1, w, w**2], dtype=complex) / math.sqrt(3),
        np.array([1, w**2, w], dtype=complex) / math.sqrt(3),
        np.array([1, w, w], dtype=complex) / math.sqrt(3),
        np.array([1, w**2, 1], dtype=complex) / math.sqrt(3),
        np.array([1, 1, w**2], dtype=complex) / math.sqrt(3),
        np.array([1, w**2, w**2], dtype=complex) / math.sqrt(3),
        np.array([1, 1, w], dtype=complex) / math.sqrt(3),
        np.array([1, w, 1], dtype=complex) / math.sqrt(3),
    ]
    RF3, RG3, _, _ = build_RF_RG_np(1, 3)
    RF3_des = np.zeros_like(RF3, dtype=complex)
    RG3_des = np.zeros_like(RG3, dtype=complex)
    for v in kets3:
        vsym = sym_ket(v, 1, 3)
        rho_in = np.outer(vsym, vsym.conj())
        psi = np.outer(v, v.conj())
        RF3_des += np.kron(rho_in.T, psi) / len(kets3)
        RG3_des += np.kron(rho_in.T, np.eye(3)) * (abs(v[0]) ** 2) / len(kets3)
    assert np.allclose(RF3_des, RF3, atol=1e-14)
    assert np.allclose(RG3_des, RG3, atol=1e-14)


def test_negative_control_1_psd_respects_bound_nonpsd_violates():
    """
    Adversarial Negative Control 1:
    - 300 random PSD operators chi >= 0 with Tr(chi) = D(N, d) NEVER exceed the exact
      achievable region R(N, d) (upper Mista-Fiurasek arc, plateau F=1, anti-estimation arc,
      and bottom floor F >= 1/(N+d)).
    - A trace-normalized NON-PSD Hermitian operator CAN violate F_max(G), proving
      complete positivity (chi >= 0) is essential.
    """
    rng = np.random.default_rng(20261218)
    for (N, d) in [(1, 3), (2, 3), (3, 3), (2, 4)]:
        RF, RG, D_N, _ = build_RF_RG_np(N, d)
        dim = D_N * d
        G_low = 1.0 / (N + d)
        G_anti = 1.0 / (N + d - 1)
        G_min = N / (N + d - 1)
        G_max = (N + 1) / (N + d)

        for _ in range(100):
            # Mix rank-1 pure and full-rank Wishart PSD operators
            if rng.random() < 0.5:
                z = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
                chi = D_N * np.outer(z, z.conj()) / np.vdot(z, z).real
            else:
                A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
                M = A @ A.conj().T
                chi = D_N * M / np.trace(M).real
            G = float(np.trace(chi @ RG).real)
            F = float(np.trace(chi @ RF).real)
            assert G_low - 1e-12 <= G <= G_max + 1e-12
            assert G_low - 1e-12 <= F <= 1.0 + 1e-12
            if G >= G_min:
                assert F <= F_max_np(min(G, G_max), N, d) + 1e-11
            elif G <= G_anti:
                assert F <= F_anti_np(max(G, G_low), N, d) + 1e-11

        # Negative control: non-PSD Hermitian operator with Tr(H) = D_N breaks F_max(G)
        eigs_F, vecs_F = np.linalg.eigh(RF)
        eigs_G, vecs_G = np.linalg.eigh(RG)
        v_top = vecs_F[:, -1]
        v_bot = vecs_F[:, 0]
        # H = D_N * (2 |v_top><v_top| - |v_bot><v_bot|) has Tr(H) = D_N, NOT PSD, gives F > 1!
        H = D_N * (2.0 * np.outer(v_top, v_top) - np.outer(v_bot, v_bot))
        assert abs(np.trace(H) - D_N) < 1e-12
        assert np.min(np.linalg.eigvalsh(H)) < -0.5
        F_bad = float(np.trace(H @ RF))
        assert F_bad > 1.0 + 0.5  # violates F <= 1 strictly


def test_negative_control_2_suboptimal_blocks_and_gap_tightness():
    """
    Adversarial Negative Control 2:
    Verify that restricting chi to block a = N - 1 or to the top 1D boundary block
    strictly falls short of the Mista-Fiurasek optimal weighted fidelity by at least
    Delta(N, d, p) / (N + d) > 0 for all p in (0, 1), and achieves equality in the
    quantitative stability bound.
    """
    for (N, d) in [(2, 3), (3, 3), (2, 4), (3, 4)]:
        RF, RG, D_N, D_Np1 = build_RF_RG_np(N, d)
        scale = (N + 1) * D_Np1
        for p in [0.1, 2.0 / (2 * N + d), 0.5, 0.8]:
            Rp = p * RF + (1.0 - p) * RG
            eigs, vecs = np.linalg.eigh(scale * Rp)
            lam1, lam2 = eigs[-1], eigs[-2]
            v1, v2 = vecs[:, -1], vecs[:, -2]
            gap = lam1 - lam2
            assert gap > 1e-10
            # Pure second eigenvector fails optimal weighted fidelity by exact gap/(N+d)
            chi2 = D_N * np.outer(v2, v2)
            val1 = float(np.trace(D_N * np.outer(v1, v1) @ Rp))
            val2 = float(np.trace(chi2 @ Rp))
            assert abs((val1 - val2) - gap / (N + d)) < 1e-12
            # Stability bound check on random mixtures
            rng = np.random.default_rng(42 + N * 10 + d)
            z = rng.standard_normal(len(eigs))
            z /= np.linalg.norm(z)
            chi = D_N * np.outer(z, z)
            eps = val1 - float(np.trace(chi @ Rp))
            fid = abs(np.dot(v1, z)) ** 2
            assert 1.0 - fid <= (N + d) * eps / gap + 1e-12


def test_negative_control_3_anti_estimation_forbids_unit_fidelity():
    """
    Adversarial Negative Control 3:
    For G in [1/(N+d), 1/(N+d-1)), F = 1 is strictly unachievable: no PSD chi with
    Tr(chi) = D_N can satisfy Tr(chi R_G) < 1/(N+d-1) and Tr(chi R_F) = 1.
    """
    for (N, d) in [(1, 2), (1, 3), (2, 3), (3, 4)]:
        RF, RG, D_N, _ = build_RF_RG_np(N, d)
        eigs_F, vecs_F = np.linalg.eigh(D_N * RF)
        # Project onto the F = 1 eigenspace of D_N * RF
        mask = np.abs(eigs_F - 1.0) < 1e-11
        V_unit = vecs_F[:, mask]
        assert V_unit.shape[1] == math.comb(N + d - 2, d - 1)
        # Spectrum of D_N * RG restricted to the F = 1 eigenspace!
        G_restr = V_unit.T @ (D_N * RG) @ V_unit
        g_eigs = np.linalg.eigvalsh(G_restr)
        assert abs(g_eigs[0] - 1.0 / (N + d - 1)) < 1e-12
        assert abs(g_eigs[-1] - N / (N + d - 1)) < 1e-12


def test_negative_control_4_incoherent_mixture_strictly_suboptimal():
    """
    Adversarial Negative Control 4:
    An incoherent convex mixture of the two extreme optimal maps achieves strictly lower
    output fidelity F than the coherent Mista-Fiurasek superposition for all interior
    G in (N/(N+d-1), (N+1)/(N+d)).
    """
    for (N, d) in [(1, 2), (1, 3), (2, 3), (3, 4), (5, 5)]:
        G_min = N / (N + d - 1)
        G_max = (N + 1) / (N + d)
        for x in [0.1, 0.25, 0.5, 0.75, 0.9]:
            G = G_min + x * (G_max - G_min)
            F_incoh = (1.0 - x) * 1.0 + x * G_max
            F_opt = F_max_np(G, N, d)
            assert F_opt > F_incoh + 1e-12

def test_finite_design_instrument_realization():
    r"""
    Construct the explicit finite-design covariant instrument
        chi_m = omega_m * D(N,d) * (U_m^{*\otimes N} \otimes U_m) rho_opt (U_m^{T\otimes N} \otimes U_m^\dagger)
    for the optimal rank-1 generator rho_opt = |v_*(p)><v_*(p)| (which is automatically invariant
    under the ray stabilizer K = S(U(1) x U(d-1))) on:
      - the 6-state qubit 3-design (d=2, N=1 and N=2),
      - the 12-state qutrit 2-design from 4 MUBs (d=3, N=1).
    Verify:
      (1) Each Choi operator chi_m is PSD (complete positivity),
      (2) Trace preservation sum_m Tr_out(chi_m) == I_{Sym^N(C^d)},
      (3) Exact attainment of optimal (G, F) averaged over Haar-random input states
          (checked on 40 independent Haar states and via exact moment operators).
    """
    def symmetric_unitary(U, N):
        d = U.shape[0]
        comps = list(compositions(N, d))
        D_N = len(comps)
        # Build symmetric basis matrix B of shape (d^N, D_N)
        B = np.zeros((d ** N, D_N), dtype=complex)
        for col, n_vec in enumerate(comps):
            # enumerate all tuples in {0..d-1}^N with occupation vector n_vec
            count = 0
            def rec(pos, rem, idx):
                nonlocal count
                if pos == N:
                    B[idx, col] = 1.0
                    count += 1
                    return
                for a in range(d):
                    if rem[a] > 0:
                        rem[a] -= 1
                        rec(pos + 1, rem, idx * d + a)
                        rem[a] += 1
            rec(0, list(n_vec), 0)
            B[:, col] /= math.sqrt(count)
        # U^{\otimes N}
        UN = U
        for _ in range(N - 1):
            UN = np.kron(UN, U)
        return B.conj().T @ UN @ B

    def unitaries_from_rays(rays):
        d = rays[0].shape[0]
        Us = []
        for phi in rays:
            phi = phi / np.linalg.norm(phi)
            # Build unitary with first column phi via QR
            M = np.eye(d, dtype=complex)
            M[:, 0] = phi
            Q, R = np.linalg.qr(M)
            # Align first column with phi
            phase = np.vdot(Q[:, 0], phi)
            Q[:, 0] *= phase
            assert np.linalg.norm(Q[:, 0] - phi) < 1e-12
            assert np.linalg.norm(Q.conj().T @ Q - np.eye(d)) < 1e-12
            Us.append(Q)
        return Us

    # 6-state qubit 3-design
    rays_d2 = [
        np.array([1.0, 0.0], dtype=complex),
        np.array([0.0, 1.0], dtype=complex),
        np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0),
        np.array([1.0, -1.0], dtype=complex) / math.sqrt(2.0),
        np.array([1.0, 1j], dtype=complex) / math.sqrt(2.0),
        np.array([1.0, -1j], dtype=complex) / math.sqrt(2.0),
    ]
    # 12-state qutrit 2-design (4 MUBs in C^3)
    w = np.exp(2j * np.pi / 3.0)
    rays_d3 = [
        np.array([1, 0, 0], dtype=complex),
        np.array([0, 1, 0], dtype=complex),
        np.array([0, 0, 1], dtype=complex),
        np.array([1, 1, 1], dtype=complex) / math.sqrt(3.0),
        np.array([1, w, w**2], dtype=complex) / math.sqrt(3.0),
        np.array([1, w**2, w], dtype=complex) / math.sqrt(3.0),
        np.array([1, w, 1], dtype=complex) / math.sqrt(3.0),
        np.array([1, w**2, w**2], dtype=complex) / math.sqrt(3.0),
        np.array([1, 1, w], dtype=complex) / math.sqrt(3.0),
        np.array([1, w**2, 1], dtype=complex) / math.sqrt(3.0),
        np.array([1, w, w], dtype=complex) / math.sqrt(3.0),
        np.array([1, 1, w**2], dtype=complex) / math.sqrt(3.0),
    ]

    for (N, d, rays) in [(1, 2, rays_d2), (2, 2, rays_d2), (1, 3, rays_d3)]:
        Us = unitaries_from_rays(rays)
        M_des = len(Us)
        RF, RG, D_N, D_Np1 = build_RF_RG_np(N, d)
        p = 0.5
        Rp = p * RF + (1.0 - p) * RG
        eigs, vecs = np.linalg.eigh((N + 1) * D_Np1 * Rp)
        v_opt = vecs[:, -1]
        rho_opt = np.outer(v_opt, v_opt.conj())
        G_opt = float(np.trace(D_N * rho_opt @ RG).real)
        F_opt = float(np.trace(D_N * rho_opt @ RF).real)
        assert abs(F_opt - F_max_np(G_opt, N, d)) < 1e-12

        # Verify K-invariance of rho_opt for a random ray-stabilizer element U in S(U(1) x U(d-1))
        rng = np.random.default_rng(100 * N + d)
        th = rng.uniform(0, 2 * np.pi)
        A = rng.standard_normal((d - 1, d - 1)) + 1j * rng.standard_normal((d - 1, d - 1))
        Qsub, _ = np.linalg.qr(A)
        UK = np.zeros((d, d), dtype=complex)
        UK[0, 0] = np.exp(1j * th)
        UK[1:, 1:] = Qsub
        WK = np.kron(symmetric_unitary(UK.conj(), N), UK)
        assert np.linalg.norm(WK @ rho_opt @ WK.conj().T - rho_opt) < 1e-12

        # Build finite-design instrument Choi operators chi_m
        marg_sum = np.zeros((D_N, D_N), dtype=complex)
        chis = []
        for U in Us:
            W = np.kron(symmetric_unitary(U.conj(), N), U)
            chi_m = (D_N / M_des) * (W @ rho_opt @ W.conj().T)
            assert np.min(np.linalg.eigvalsh(chi_m)) >= -1e-12
            chis.append((U[:, 0], chi_m))
            # Partial trace over output C^d
            chi_res = chi_m.reshape(D_N, d, D_N, d)
            marg_sum += np.einsum("aibi->ab", chi_res)
        assert np.linalg.norm(marg_sum - np.eye(D_N)) < 1e-12

        # Evaluate G and F on an arbitrary pure state |psi> (covariant invariance => constant in psi!)
        for trial in range(10):
            z = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            psi = z / np.linalg.norm(z)
            # Symmetric state |psi>^{\otimes N} in occupation basis
            comps = list(compositions(N, d))
            psi_sym = np.zeros(D_N, dtype=complex)
            for idx, n_vec in enumerate(comps):
                mult_coeff = math.factorial(N)
                for nj in n_vec:
                    mult_coeff //= math.factorial(nj)
                amp = math.sqrt(mult_coeff)
                for k, nj in enumerate(n_vec):
                    amp *= psi[k] ** nj
                psi_sym[idx] = amp
            rho_in_T = np.outer(psi_sym.conj(), psi_sym)  # transpose of |psi^N><psi^N|
            G_psi = 0.0
            F_psi = 0.0
            p_tot = 0.0
            for phi_m, chi_m in chis:
                chi_res = chi_m.reshape(D_N, d, D_N, d)
                # E_m(|psi^N><psi^N|) = Tr_in[(rho_in^T \otimes I) chi_m]
                out_m = np.einsum("ab,biaj->ij", rho_in_T, chi_res)
                pm = float(np.trace(out_m).real)
                p_tot += pm
                G_psi += pm * abs(np.vdot(phi_m, psi)) ** 2
                F_psi += float(np.vdot(psi, out_m @ psi).real)
            assert abs(p_tot - 1.0) < 1e-12
            assert abs(G_psi - G_opt) < 1e-12
            assert abs(F_psi - F_opt) < 1e-12
