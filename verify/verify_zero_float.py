#!/usr/bin/env python3
"""
Layer 1: Zero-Float Exact Rational Verification of the Mista-Fiurasek (PRA 2006)
Optimal Partial Estimation Conjecture and Full Occupation-Difference Spectral Decomposition.

AST-enforced zero-float invariant: no float(), no float literals, no math/numpy/scipy/sympy imports.
All computations use exact Python integers and fractions.Fraction.
"""
import ast
import hashlib
import json
import os
import sys
from fractions import Fraction


def ast_audit(path):
    """Return (float_calls, float_literals, forbidden_imports) tuple; must be (0, 0, 0)."""
    with open(path, "r", encoding="utf-8") as _f:
        src = _f.read()
    tree = ast.parse(src)
    float_calls = 0
    float_literals = 0
    forbidden_imports = 0
    forbidden = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "sympy", "statistics"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "float":
                float_calls += 1
        elif isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    forbidden_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden:
                forbidden_imports += 1
    return (float_calls, float_literals, forbidden_imports)


def comb_exact(n, k):
    if k < 0 or k > n:
        return 0
    if k == 0 or k == n:
        return 1
    k = min(k, n - k)
    num = 1
    den = 1
    for i in range(1, k + 1):
        num *= (n - k + i)
        den *= i
    return num // den


def sym_dim(N, d):
    return comb_exact(N + d - 1, d - 1)


def compositions(total, parts):
    """All tuples of length `parts` of nonnegative integers summing to `total`."""
    if parts == 1:
        yield (total,)
        return
    for x in range(total + 1):
        for rest in compositions(total - x, parts - 1):
            yield (x,) + rest


def poly_mul(a, b):
    res = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb != 0:
                res[i + j] += ca * cb
    return res


def poly_pow(p, e):
    res = [Fraction(1)]
    base = p
    while e > 0:
        if e & 1:
            res = poly_mul(res, base)
        base = poly_mul(base, base)
        e >>= 1
    return res


def poly_eval(p, x):
    val = Fraction(0)
    for c in reversed(p):
        val = val * x + c
    return val


def det_exact(M):
    """Exact Gaussian elimination determinant over Q (Fraction)."""
    n = len(M)
    A = [[Fraction(M[i][j]) for j in range(n)] for i in range(n)]
    det = Fraction(1)
    for col in range(n):
        piv = -1
        for row in range(col, n):
            if A[row][col] != 0:
                piv = row
                break
        if piv == -1:
            return Fraction(0)
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        pv = A[col][col]
        det *= pv
        for row in range(col + 1, n):
            if A[row][col] != 0:
                fac = A[row][col] / pv
                for k in range(col + 1, n):
                    A[row][k] -= fac * A[col][k]
    return det


def build_exact_rational_Tp(N, d, p):
    """
    Build the exact matrix representation of T_p = (N+1)*D(N+1, d)*R_p^(d)
    in the unnormalized occupation basis |tilde{n}; N>|k>, where
    |tilde{n}; N> = sqrt(N! / prod(n_i!)) |n; N>.

    In this basis, ALL entries of T_F and T_G are exact integers (hence T_p is exact in Q):
      - (T_F)_{(n,k),(n',j)} = (c_k + 1 + delta_{kj}) * 1_{n - e_k = n' - e_j = c}
      - (T_G)_{(n,k),(n',j)} = (n_0 + 1) * delta_{n,n'} * delta_{k,j}
    Since this is a diagonal similarity transform of the orthonormal-basis symmetric matrix,
    it has the EXACT SAME characteristic polynomial and spectrum.
    """
    basisN = list(compositions(N, d))
    idxN = {b: i for i, b in enumerate(basisN)}
    D_N = len(basisN)
    dim = D_N * d

    # Verify T_F directly from Pi_{+,N+1} partial transpose in unnormalized basis:
    # |tilde{m}; N+1> = sum_{j: m_j>=1} |tilde{m - e_j}; N>|j>
    # Gram norm^2: g(n) = N! / prod(n_i!), g(m) = (N+1)! / prod(m_i!).
    # <tilde{n}, j | Pi_{+,N+1} | tilde{n}', k> = sum_m (1/g(m)) <tilde{n}, j | tilde{m}> <tilde{m} | tilde{n}', k>
    # Since <tilde{n}, j | tilde{m}> = g(n) * 1_{n + e_j = m}, dividing by g(n) gives:
    # (T_F)_{(n,k),(n',j)} = (N+1) * (g(n') / g(m)) * 1_{n + e_j = n' + e_k = m}.
    # Note (N+1) * g(n') / g(m) = (N+1) * (N!/prod(n'_i!)) / ((N+1)!/prod(m_i!)) = prod(m_i!)/prod(n'_i!) = m_k!
    TF = [[Fraction(0)] * dim for _ in range(dim)]
    TG = [[Fraction(0)] * dim for _ in range(dim)]

    for m in compositions(N + 1, d):
        # Pairs (j, k) with m_j >= 1 and m_k >= 1
        for j in range(d):
            if m[j] == 0:
                continue
            n_list = list(m)
            n_list[j] -= 1
            n = tuple(n_list)
            i_n = idxN[n]
            for k in range(d):
                if m[k] == 0:
                    continue
                np_list = list(m)
                np_list[k] -= 1
                np_t = tuple(np_list)
                i_np = idxN[np_t]
                # Partial transpose on output maps |n, j><n', k| -> |n, k><n', j|
                # Matrix entry in unnormalized basis: m_k
                TF[i_n * d + k][i_np * d + j] += Fraction(m[k])

    for i_n, n in enumerate(basisN):
        val_g = Fraction(n[0] + 1)
        for k in range(d):
            TG[i_n * d + k][i_n * d + k] = val_g

    # Verify exact block conservation c = n - e_k directly on TF and TG!
    for r in range(dim):
        n_r = basisN[r // d]
        k_r = r % d
        c_r = tuple(n_r[t] - (1 if t == k_r else 0) for t in range(d))
        for col in range(dim):
            n_c = basisN[col // d]
            k_c = col % d
            c_c = tuple(n_c[t] - (1 if t == k_c else 0) for t in range(d))
            if c_r != c_c:
                assert TF[r][col] == 0 and TG[r][col] == 0
            else:
                expected_tf = Fraction(c_r[k_r] + 1 + (1 if k_r == k_c else 0))
                assert TF[r][col] == expected_tf

    Tp = [[p * TF[r][c] + (Fraction(1) - p) * TG[r][c] for c in range(dim)] for r in range(dim)]
    return Tp, TF, TG, dim


def predicted_charpoly(N, d, p):
    """
    Exact closed-form characteristic polynomial det(lam*I - T_p) in Q[lam]
    (returned as list of Fraction coefficients [c_0, c_1, ..., c_dim]).
    """
    one = Fraction(1)
    q_p = one - p
    poly = [one]

    # 1. 1D boundary blocks with r = 0 (n_0 = 0): eigenvalue 1, mult = comb(N+d-2, d-2)
    m_r0 = comb_exact(N + d - 2, d - 2)
    poly = poly_mul(poly, poly_pow([-one, one], m_r0))

    # 2. 1D boundary blocks with r != 0 (d-1 choices), n_0 in 0..N:
    # eigenvalue = p + (1-p)*(n_0 + 1)
    for n0 in range(N + 1):
        if d == 2:
            mult = 1 if n0 == N else 0
        else:
            mult = (d - 1) * comb_exact(N - n0 + d - 3, d - 3)
        if mult > 0:
            ev = p + q_p * (n0 + 1)
            poly = poly_mul(poly, poly_pow([-ev, one], mult))

    # 3. d-dimensional interior blocks labeled by c >= 0, sum c = N - 1, a = c_0 + 1 in 1..N:
    # mult = comb(N - a + d - 2, d - 2)
    for a in range(1, N + 1):
        mult = comb_exact(N - a + d - 2, d - 2)
        if mult == 0:
            continue
        # (d - 2) degenerate eigenvalues: p + (1-p)*a
        if d > 2:
            ev_deg = p + q_p * a
            poly = poly_mul(poly, poly_pow([-ev_deg, one], mult * (d - 2)))
        # 2x2 active block M(a):
        # M11 = a + 1, M22 = (1-p)*a + p*(N + d - a), M12^2 = p^2 * a * (N + d - 1 - a)
        tr_a = Fraction(a + 1) + q_p * a + p * (N + d - a)
        det_a = Fraction(a + 1) * (q_p * a + p * (N + d - a)) - p * p * a * (N + d - 1 - a)
        quad = [det_a, -tr_a, one]
        poly = poly_mul(poly, poly_pow(quad, mult))

    return poly


def verify_charpoly_exact(N, d, p):
    """
    Verify det(lam*I - T_p) == predicted_charpoly(N, d, p) identically in Q[lam]
    by checking at dim + 1 distinct rational evaluation points (Lagrange uniqueness).
    """
    Tp, _, _, dim = build_exact_rational_Tp(N, d, p)
    pred = predicted_charpoly(N, d, p)
    assert len(pred) == dim + 1, f"degree mismatch: {len(pred)-1} vs {dim}"
    # Also check sum of multiplicities / Pascal identity
    dim_1d = comb_exact(N + d - 2, d - 2) * d
    dim_int = comb_exact(N + d - 2, d - 1) * d
    assert dim_1d + dim_int == dim

    # Evaluate det(x*I - Tp) at dim + 1 distinct rational points x = -1, 0, 1, ..., dim - 1
    for t in range(-1, dim):
        x = Fraction(t)
        shifted = [
            [(x - Tp[i][j]) if i == j else -Tp[i][j] for j in range(dim)]
            for i in range(dim)
        ]
        val_det = det_exact(shifted)
        val_pred = poly_eval(pred, x)
        assert val_det == val_pred, f"Charpoly mismatch at (N={N}, d={d}, p={p}, x={x})"
    return dim


def verify_spectral_gap_and_crossover_exact():
    """
    Verify over exact Q (using squared-discriminant comparisons, ZERO floats):
    1. Discriminant identity: (1 + 2pa - p(N+d))^2 + 4p^2 a(N+d-1-a) == (1 - p(N+d))^2 + 4p(1-p)a
    2. Strict dominance mu_+(N) > mu_+(a) for all 1 <= a < N, p in (0, 1)
    3. Strict dominance mu_+(N) > (1-p)*N + 1 for all p in (0, 1)
    4. Exact crossover identity at p_* = 2 / (2N + d) for all N >= 2, d >= 2:
       mu_+(N-1) == (1-p_*)*N + 1, and mu_+(N-1) < mu_1D for p < p_*, mu_+(N-1) > mu_1D for p > p_*
    """
    checked = 0
    for d in range(2, 12):
        for N in range(1, 12):
            # Binomial cancellation identity: D(N, d) / ((N+1)*D(N+1, d)) == 1 / (N+d)
            assert Fraction(sym_dim(N, d), (N + 1) * sym_dim(N + 1, d)) == Fraction(1, N + d)
            # Check Pascal dimension identity
            assert d * comb_exact(N + d - 2, d - 2) + d * comb_exact(N + d - 2, d - 1) == d * sym_dim(N, d)

            # Test rational p values including exact crossover p_*
            p_list = [Fraction(1, 10), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10)]
            if N >= 2:
                p_star = Fraction(2, 2 * N + d)
                p_list.extend([p_star, p_star / 2, (p_star + 1) / 2])

            for p in p_list:
                q_p = Fraction(1) - p
                disc_N = (Fraction(1) - p * (N + d)) ** 2 + 4 * p * q_p * N
                # Strict dominance over 1D boundary:
                # mu_+(N) > (1-p)*N + 1 <=> sqrt(disc_N) > 1 - p*(N+d)
                # Since disc_N - (1 - p*(N+d))^2 = 4*p*(1-p)*N > 0, ALWAYS strictly holds!
                assert disc_N - (Fraction(1) - p * (N + d)) ** 2 == 4 * p * q_p * N
                assert 4 * p * q_p * N > 0

                # Strict dominance over all a < N:
                for a in range(1, N):
                    disc_a = (Fraction(1) - p * (N + d)) ** 2 + 4 * p * q_p * a
                    assert (Fraction(1) + 2 * p * a - p * (N + d)) ** 2 + 4 * p * p * a * (N + d - 1 - a) == disc_a
                    assert q_p * N > q_p * a
                    assert disc_N > disc_a
                    checked += 1

                # Crossover check for N >= 2:
                if N >= 2:
                    p_star = Fraction(2, 2 * N + d)
                    disc_Nm1 = (Fraction(1) - p * (N + d)) ** 2 + 4 * p * q_p * (N - 1)
                    rhs_lin = Fraction(3) - p * (N + d + 2)
                    diff_sq = disc_Nm1 - rhs_lin ** 2
                    factored = 4 * q_p * ((2 * N + d) * p - Fraction(2))
                    assert diff_sq == factored
                    if p == p_star:
                        assert rhs_lin == Fraction(4 * N + d - 4, 2 * N + d) > 0
                        assert diff_sq == 0
                    elif p < p_star:
                        assert rhs_lin > 0 and diff_sq < 0
                    else:
                        # Either rhs_lin <= 0 (so sqrt(disc_Nm1) > 0 >= rhs_lin) or diff_sq > 0
                        assert (rhs_lin <= 0) or (diff_sq > 0)
    return checked


def verify_tradeoff_and_region_exact():
    """
    Verify exact rational identities for:
    1. Mista-Fiurasek frontier at exact rational points where alpha^2 = r in Q,
       including endpoints G_min = N/(N+d-1) -> F=1 and G_max = (N+1)/(N+d) -> F=(N+1)/(N+d).
    2. Anti-estimation arc (a = 1) endpoints G = 1/(N+d) -> F=(N+d-1)/(N+d) and G = 1/(N+d-1) -> F=1.
    3. Region separation: g_top(1) < 2 and g_top(N) > N for all N >= 2, d >= 2.
    4. Exact Pythagorean/rational interior points where sqrt(N*z) and sqrt((d-1)*(1-z)) are BOTH rational!
    """
    exact_table = []
    for (N, d) in [(1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 3), (4, 4), (5, 3)]:
        D_N = sym_dim(N, d)
        D_Np1 = sym_dim(N + 1, d)
        G_low = Fraction(1, N + d)
        G_anti = Fraction(1, N + d - 1)
        G_min = Fraction(N, N + d - 1)
        G_max = Fraction(N + 1, N + d)
        F_anti_left = Fraction(N + d - 1, N + d)
        F_opt_est = Fraction(N + 1, N + d)
        p_star = Fraction(2, 2 * N + d) if N >= 2 else None

        # Verify region separation for N >= 2:
        if N >= 2:
            g_top_1 = Fraction(N + d, N + d - 1)
            g_top_N = Fraction(N * (N + d), N + d - 1)
            assert g_top_1 < 2
            assert g_top_N > N
            assert G_low < G_anti < G_min < G_max
        else:
            assert G_anti == G_min == Fraction(1, d)
            assert G_low < G_min < G_max

        # Verify Mista-Fiurasek squared identity at G = G_min and G = G_max:
        # (F - 1/(N+d) - (d-1)*(G_max - G) - N*(G - N/(N+d)))^2 == 4*N*(d-1)*(G_max - G)*(G - N/(N+d))
        for (Gv, Fv) in [(G_min, Fraction(1)), (G_max, F_opt_est)]:
            lhs = Fv - Fraction(1, N + d) - (d - 1) * (G_max - Gv) - N * (Gv - Fraction(N, N + d))
            rhs_sq = 4 * N * (d - 1) * (G_max - Gv) * (Gv - Fraction(N, N + d))
            assert lhs >= 0 and lhs * lhs == rhs_sq

        # Verify anti-estimation squared identity at G = G_low and G = G_anti:
        for (Gv, Fv) in [(G_low, F_anti_left), (G_anti, Fraction(1))]:
            lhs = Fv - Fraction(1, N + d) - (Gv - Fraction(1, N + d)) - (N + d - 2) * (Fraction(2, N + d) - Gv)
            rhs_sq = 4 * (N + d - 2) * (Gv - Fraction(1, N + d)) * (Fraction(2, N + d) - Gv)
            assert lhs >= 0 and lhs * lhs == rhs_sq

        # Exact rational interior point via rational parametrization:
        # Choose z = alpha^2 = (N * u^2) / (N * u^2 + (d-1) * v^2) with integers u > v > 0
        # Wait: need z in (N/(N+d-1), 1) <=> u > v > 0!
        # Take u = 2, v = 1 -> alpha^2 = 4N / (4N + d - 1), beta^2 = (d-1) / (4N + d - 1)
        # Then sqrt(N)*alpha + sqrt(d-1)*beta = (2N + d - 1) / sqrt(4N + d - 1) => F is EXACT RATIONAL!!
        z_rat = Fraction(4 * N, 4 * N + d - 1)
        G_rat = (Fraction(N) + z_rat) / (N + d)
        F_rat = (Fraction(1) + Fraction((2 * N + d - 1) ** 2, 4 * N + d - 1)) / (N + d)
        assert G_min < G_rat < G_max
        assert F_opt_est < F_rat < 1
        # Verify Mista-Fiurasek exact squared identity at (G_rat, F_rat):
        lhs = F_rat - Fraction(1, N + d) - (d - 1) * (G_max - G_rat) - N * (G_rat - Fraction(N, N + d))
        rhs_sq = 4 * N * (d - 1) * (G_max - G_rat) * (G_rat - Fraction(N, N + d))
        assert lhs > 0 and lhs * lhs == rhs_sq

        # Verify Legendre-Fenchel tangent slope at (G_rat, F_rat):
        # At alpha/beta = 2*sqrt(N/(d-1)), the tangent slope is -(1-p)/p.
        # Compute exact p where (alpha, beta) is the top eigenvector of M(N):
        # M11*al + M12*be = mu*al, M12*al + M22*be = mu*be
        # Using t = al/be = 2*sqrt(N/(d-1)): M12*(t - 1/t) = (M22 - M11) ... wait:
        # (M11 - M22) = p*(N - d) + 1; M12 = p*sqrt(N*(d-1))
        # Divide M11*t + M12 = mu*t and M12*t + M22 = mu => M12*t^2 + (M22 - M11)*t - M12 = 0
        # Wait: (al/be) = sqrt(4N/(d-1)) => M12*(1/t - t) = M22 - M11
        # Wait: M11*al + M12*be = mu*al => M11 + M12/t = mu; M12*t + M22 = mu
        # => M11 - M22 = M12*(t - 1/t)
        # => 1 + p*(N - d) = p*sqrt(N*(d-1)) * (2*sqrt(N/(d-1)) - (1/2)*sqrt((d-1)/N))
        #                  = p * (2N - (d-1)/2)
        # => 1 = p * (N + (d+1)/2) => p = 2 / (2N + d + 1)!!
        p_tan = Fraction(2, 2 * N + d + 1)
        mu_tan = (N + d) * (p_tan * F_rat + (Fraction(1) - p_tan) * G_rat)
        # Verify mu_tan is an exact root of the characteristic quadratic q_N(lam) at p = p_tan!
        q_p = Fraction(1) - p_tan
        tr_N = Fraction(N + 1) + q_p * N + p_tan * d
        det_N = Fraction(N + 1) * (q_p * N + p_tan * d) - p_tan * p_tan * N * (d - 1)
        assert mu_tan * mu_tan - tr_N * mu_tan + det_N == 0
        assert 2 * mu_tan > tr_N  # larger root mu_+(N)

        exact_table.append({
            "N": N,
            "d": d,
            "D_N": D_N,
            "D_Np1": D_Np1,
            "dim_total": D_N * d,
            "G_low": str(G_low),
            "G_anti": str(G_anti),
            "G_min": str(G_min),
            "G_max": str(G_max),
            "p_star": str(p_star) if p_star is not None else "N/A",
            "G_rat": str(G_rat),
            "F_rat": str(F_rat),
            "p_tan": str(p_tan),
            "mu_tan": str(mu_tan),
        })
    return exact_table


def main():
    audit = ast_audit(__file__)
    assert audit == (0, 0, 0), f"AST_AUDIT FAILED: {audit}"

    # 1. Full-space exact characteristic polynomial verification over Q[lam]
    charpoly_cases = [
        (1, 2, Fraction(1, 3)),
        (1, 3, Fraction(2, 5)),
        (1, 4, Fraction(3, 7)),
        (2, 2, Fraction(1, 4)),
        (2, 2, Fraction(1, 3)),  # exact crossover p_* = 2/6 = 1/3
        (2, 3, Fraction(1, 5)),
        (2, 3, Fraction(2, 7)),  # exact crossover p_* = 2/7
        (2, 3, Fraction(3, 5)),
        (2, 4, Fraction(1, 4)),  # exact crossover p_* = 2/8 = 1/4
        (3, 2, Fraction(1, 4)),  # exact crossover p_* = 2/8 = 1/4
        (3, 3, Fraction(2, 9)),  # exact crossover p_* = 2/9
        (3, 3, Fraction(1, 2)),
        (4, 2, Fraction(1, 5)),  # exact crossover p_* = 2/10 = 1/5
        (4, 3, Fraction(2, 11)), # exact crossover p_* = 2/11
        # Endpoint weights p = 0 and p = 1 (including simple top eigenvalue at N=1, p=1)
        (1, 2, Fraction(0, 1)),
        (1, 2, Fraction(1, 1)),
        (1, 3, Fraction(0, 1)),
        (1, 3, Fraction(1, 1)),
        (2, 2, Fraction(0, 1)),
        (2, 2, Fraction(1, 1)),
        (2, 3, Fraction(0, 1)),
        (2, 3, Fraction(1, 1)),
        (3, 2, Fraction(0, 1)),
        (3, 2, Fraction(1, 1)),
    ]
    verified_charpolys = []
    for (N, d, p) in charpoly_cases:
        dim = verify_charpoly_exact(N, d, p)
        # Also verify explicit endpoint closed-form spectra at p = 0 and p = 1
        if p == Fraction(0):
            pred = predicted_charpoly(N, d, p)
            ep = [Fraction(1)]
            for j in range(N + 1):
                mult = d * comb_exact(N - j + d - 2, d - 2)
                ep = poly_mul(ep, poly_pow([-Fraction(j + 1), Fraction(1)], mult))
            assert pred == ep, f"p=0 endpoint spectrum mismatch at (N={N}, d={d})"
        elif p == Fraction(1):
            pred = predicted_charpoly(N, d, p)
            m_top = comb_exact(N + d - 2, d - 1)
            m_one = dim - m_top
            if N == 1:
                assert m_top == 1, f"Expected simple top eigenvalue at N=1, p=1, got {m_top}"
            ep = poly_mul(
                poly_pow([-Fraction(N + d), Fraction(1)], m_top),
                poly_pow([-Fraction(1), Fraction(1)], m_one),
            )
            assert pred == ep, f"p=1 endpoint spectrum mismatch at (N={N}, d={d})"
        verified_charpolys.append({"N": N, "d": d, "p": str(p), "dim": dim})

    # 2. Exact spectral gap & crossover verification over Q
    gap_checks = verify_spectral_gap_and_crossover_exact()

    # 3. Exact trade-off, anti-estimation arc, region separation, and rational witness points
    exact_table = verify_tradeoff_and_region_exact()

    summary = {
        "ast_audit": list(audit),
        "charpoly_cases_verified": len(verified_charpolys),
        "charpoly_cases": verified_charpolys,
        "spectral_gap_checks": gap_checks,
        "exact_table": exact_table,
        "status": "ZERO_FLOAT_ALL_PASS",
    }
    out_path = os.path.join(os.path.dirname(__file__), "zero_float_results.json")
    payload = json.dumps(summary, indent=2, sort_keys=True)
    data = (payload + "\n").encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(data)
    digest = hashlib.sha256(data).hexdigest()
    print(f"AST_AUDIT={audit}")
    print(f"CHARPOLY_EXACT_Q_CASES={len(verified_charpolys)} (max dim={max(c['dim'] for c in verified_charpolys)})")
    print(f"SPECTRAL_GAP_EXACT_Q_CHECKS={gap_checks}")
    print(f"EXACT_TABLE_ROWS={len(exact_table)}")
    print(f"RESULTS_SHA256={digest}")
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()