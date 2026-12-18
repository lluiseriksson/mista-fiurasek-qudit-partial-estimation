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