/-
  MistaFiurasek.lean
  Pure-Init Lean 4.36.0 formalization of the universal algebraic, combinatorial,
  spectral-gap, region-separation, and stability theorems resolving the
  Mista-Fiurasek (Phys. Rev. A 74, 022316, 2006) optimal partial estimation
  conjecture for all N >= 1 copies and all Hilbert space dimensions d >= 2.

  Author: Lluis Eriksson
  Toolchain: Lean 4.36.0 (Init-only, zero external dependencies, -DwarningAsError=true)
-/

namespace MistaFiurasek

/-- Binomial coefficient defined recursively by Pascal's rule. -/
def binom : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => binom n k + binom n (k + 1)

/-- Pascal's identity (definitional). -/
theorem binom_pascal (n k : Nat) :
    binom (n + 1) (k + 1) = binom n k + binom n (k + 1) := rfl

/-- Dimension of the N-copy symmetric subspace H_{+,N}^{(d)}. -/
def symDim (N d : Nat) : Nat := binom (N + d - 1) (d - 1)

/-- Universal dimension decomposition identity:
    1D boundary blocks + d-dimensional interior blocks = d * D(N, d) for all N >= 1, d >= 2. -/
theorem pascal_dim_decomposition (N d : Nat) (hN : 1 ≤ N) (hd : 2 ≤ d) :
    d * binom (N + d - 2) (d - 2) + d * binom (N + d - 2) (d - 1) =
    d * symDim N d := by
  have h1 : N + d - 1 = (N + d - 2) + 1 := by omega
  have h2 : d - 1 = (d - 2) + 1 := by omega
  unfold symDim
  rw [h1, h2, binom_pascal, Nat.mul_add]

private theorem binom_one : ∀ m : Nat, binom m 1 = m
  | 0 => rfl
  | m + 1 => by
    simp [binom, binom_one m]
    omega

/-- Absorption identity for binomial coefficients: (k + 1) * C(n + 1, k + 1) = (n + 1) * C(n, k). -/
theorem binom_absorption : ∀ n k : Nat,
    (k + 1) * binom (n + 1) (k + 1) = (n + 1) * binom n k
  | 0, 0 => by decide
  | 0, _ + 1 => by simp [binom]
  | n + 1, 0 => by
    simp [binom, binom_one]
    omega
  | n + 1, k + 1 => by
    have ih1 := binom_absorption n k
    have ih2 := binom_absorption n (k + 1)
    rw [binom_pascal (n + 1) (k + 1), Nat.mul_add]
    have hsplit : (k + 1 + 1) * binom (n + 1) (k + 1)
                  = (k + 1) * binom (n + 1) (k + 1) + binom (n + 1) (k + 1) := by
      rw [Nat.add_mul, Nat.one_mul]
    rw [hsplit, ih1, ih2, binom_pascal n k]
    have ha1 : (n + 1 + 1) * binom n k = (n + 1) * binom n k + binom n k := by
      rw [Nat.add_mul, Nat.one_mul]
    have ha2 : (n + 1 + 1) * binom n (k + 1) = (n + 1) * binom n (k + 1) + binom n (k + 1) := by
      rw [Nat.add_mul, Nat.one_mul]
    have hrhs : (n + 1 + 1) * (binom n k + binom n (k + 1))
                = (n + 1) * binom n k + binom n k +
                  (n + 1) * binom n (k + 1) + binom n (k + 1) := by
      rw [Nat.mul_add, ha1, ha2]
      omega
    omega

/-- Complementary absorption identity:
    (n + 1 - k) * C(n + 1, k) = (n + 1) * C(n, k) for k <= n. -/
theorem binom_upper_absorption : ∀ n k : Nat, k ≤ n →
    (n + 1 - k) * binom (n + 1) k = (n + 1) * binom n k
  | _, 0, _ => by simp [binom]
  | 0, _ + 1, hk => by omega
  | n + 1, k + 1, hk => by
    have h1 := binom_absorption (n + 1) k
    have hpas := binom_pascal (n + 1) k
    have hsum : (n + 1 + 1 - (k + 1)) * binom (n + 1 + 1) (k + 1)
                + (k + 1) * binom (n + 1 + 1) (k + 1)
                = (n + 1 + 1) * binom (n + 1 + 1) (k + 1) := by
      rw [← Nat.add_mul]
      have hsub : n + 1 + 1 - (k + 1) + (k + 1) = n + 1 + 1 := by omega
      rw [hsub]
    have hr : (n + 1 + 1) * binom (n + 1 + 1) (k + 1)
              = (n + 1 + 1) * binom (n + 1) k + (n + 1 + 1) * binom (n + 1) (k + 1) := by
      rw [hpas, Nat.mul_add]
    omega

/-- Universal binomial cancellation law:
    (N + d) * D(N, d) = (N + 1) * D(N + 1, d) for all N >= 1, d >= 2.
    Equivalently D(N, d) / ((N + 1) * D(N + 1, d)) = 1 / (N + d). -/
theorem binomial_ratio_cancellation (N d : Nat) (hN : 1 ≤ N) (hd : 2 ≤ d) :
    (N + d) * symDim N d = (N + 1) * symDim (N + 1) d := by
  unfold symDim
  have h1 : N + 1 + d - 1 = (N + d - 1) + 1 := by omega
  have h2 : d - 1 ≤ N + d - 1 := by omega
  have h3 : (N + d - 1) + 1 - (d - 1) = N + 1 := by omega
  have h4 : (N + d - 1) + 1 = N + d := by omega
  have habs := binom_upper_absorption (N + d - 1) (d - 1) h2
  rw [h3, h4] at habs
  rw [h1, h4]
  exact habs.symm

/-- Integer-scaled discriminant of the 2x2 active block M(a) at p = r / q:
    discInt N d a r q = (q - r*(N+d))^2 + 4*r*(q-r)*a. -/
def discInt (N d a r q : Int) : Int :=
  (q - r * (N + d)) * (q - r * (N + d)) + 4 * r * (q - r) * a

private theorem int_sq_add (X Y : Int) :
    (X + Y) * (X + Y) = X * X + 2 * (X * Y) + Y * Y := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm Y X]
  omega

/-- Universal discriminant factorization identity over Z:
    (q + 2*r*a - r*(N+d))^2 + 4*r^2*a*(N + d - 1 - a) = (q - r*(N+d))^2 + 4*r*(q-r)*a. -/
theorem discriminant_identity (N d a r q : Int) :
    (q + 2 * r * a - r * (N + d)) * (q + 2 * r * a - r * (N + d))
      + 4 * r * r * a * (N + d - 1 - a)
    = discInt N d a r q := by
  unfold discInt
  have h1 : q + 2 * r * a - r * (N + d) = (q - r * (N + d)) + 2 * r * a := by omega
  rw [h1, int_sq_add]
  have t1 : 2 * ((q - r * (N + d)) * (2 * r * a))
            = 4 * r * q * a - 4 * r * r * a * (N + d) := by
    rw [Int.sub_mul, Int.mul_sub]
    have c1 : 2 * (q * (2 * r * a)) = 4 * r * q * a := by
      have : 2 * (q * (2 * r * a)) = (2 * 2) * (r * q * a) := by
        simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
      rw [this]; simp [Int.mul_assoc]
    have c2 : 2 * (r * (N + d) * (2 * r * a)) = 4 * r * r * a * (N + d) := by
      have : 2 * (r * (N + d) * (2 * r * a)) = (2 * 2) * (r * r * a * (N + d)) := by
        simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
      rw [this]; simp [Int.mul_assoc]
    rw [c1, c2]
  have t2 : (2 * r * a) * (2 * r * a) = 4 * r * r * a * a := by
    have : (2 * r * a) * (2 * r * a) = (2 * 2) * (r * r * a * a) := by
      simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    rw [this]; simp [Int.mul_assoc]
  have t3 : 4 * r * r * a * (N + d - 1 - a)
            = 4 * r * r * a * (N + d) - 4 * r * r * a - 4 * r * r * a * a := by
    rw [Int.mul_sub, Int.mul_sub, Int.mul_one]
  have t4 : 4 * r * (q - r) * a = 4 * r * q * a - 4 * r * r * a := by
    rw [Int.mul_sub, Int.sub_mul]
  rw [t1, t2, t3, t4]
  omega

/-- Strict monotonicity of both terms of mu_+(a) in a for all a < N and 0 < r < q. -/
theorem mu_plus_strict_mono (N d a r q : Int) (ha : a < N) (hr : 0 < r) (hrq : r < q) :
    (q - r) * a < (q - r) * N ∧ discInt N d a r q < discInt N d N r q := by
  have hqr : 0 < q - r := by omega
  have hdiff : 0 < N - a := by omega
  have hlin : (q - r) * a < (q - r) * N := by
    have hpos : 0 < (q - r) * (N - a) := Int.mul_pos hqr hdiff
    rw [Int.mul_sub] at hpos
    omega
  have hdisc : discInt N d a r q < discInt N d N r q := by
    unfold discInt
    have h4r : 0 < 4 * r := by omega
    have h4rqr : 0 < 4 * r * (q - r) := Int.mul_pos h4r hqr
    have hpos : 0 < 4 * r * (q - r) * (N - a) := Int.mul_pos h4rqr hdiff
    rw [Int.mul_sub] at hpos
    omega
  exact ⟨hlin, hdisc⟩

/-- Universal strict dominance of top interior block over all 1D boundary blocks
    for all N >= 1, d >= 2, and 0 < r < q (i.e. p in (0, 1)). -/
theorem top_block_strict_gt_1d (N d r q : Int) (hN : 1 ≤ N) (hr : 0 < r) (hrq : r < q) :
    (q - r * (N + d)) * (q - r * (N + d)) < discInt N d N r q := by
  unfold discInt
  have hqr : 0 < q - r := by omega
  have h4r : 0 < 4 * r := by omega
  have h4rqr : 0 < 4 * r * (q - r) := Int.mul_pos h4r hqr
  have hNpos : 0 < N := by omega
  have hpos : 0 < 4 * r * (q - r) * N := Int.mul_pos h4rqr hNpos
  omega

/-- Exact crossover factorization identity over Z for the second-largest eigenvalue:
    discInt N d (N - 1) r q - (3*q - r*(N + d + 2))^2 = 4*(q - r)*((2*N + d)*r - 2*q). -/
theorem crossover_factorization (N d r q : Int) :
    discInt N d (N - 1) r q - (3 * q - r * (N + d + 2)) * (3 * q - r * (N + d + 2))
    = 4 * (q - r) * ((2 * N + d) * r - 2 * q) := by
  unfold discInt
  have hsub : 3 * q - r * (N + d + 2) = (q - r * (N + d)) + 2 * (q - r) := by
    have : r * (N + d + 2) = r * (N + d) + 2 * r := by
      rw [Int.mul_add, Int.mul_comm r 2]
    omega
  rw [hsub, int_sq_add]
  have e1 : 4 * r * (q - r) * (N - 1) = (4 * (q - r)) * (r * (N - 1)) := by
    simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have e2 : 2 * ((q - r * (N + d)) * (2 * (q - r))) = (4 * (q - r)) * (q - r * (N + d)) := by
    have : 2 * ((q - r * (N + d)) * (2 * (q - r))) = (2 * 2) * ((q - r) * (q - r * (N + d))) := by
      simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    rw [this]; simp [Int.mul_assoc]
  have e3 : (2 * (q - r)) * (2 * (q - r)) = (4 * (q - r)) * (q - r) := by
    have : (2 * (q - r)) * (2 * (q - r)) = (2 * 2) * ((q - r) * (q - r)) := by
      simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
    rw [this]; simp [Int.mul_assoc]
  rw [e1, e2, e3]
  have hcomb : ∀ A C x y z : Int,
      A + C * x - (A + C * y + C * z) = C * (x - y - z) := by
    intro A C x y z
    rw [Int.mul_sub, Int.mul_sub]
    omega
  rw [hcomb]
  have hinner : r * (N - 1) - (q - r * (N + d)) - (q - r) = (2 * N + d) * r - 2 * q := by
    rw [Int.mul_sub, Int.mul_one, Int.mul_add, Int.add_mul]
    have c1 : r * N = N * r := Int.mul_comm r N
    have c2 : r * d = d * r := Int.mul_comm r d
    have c3 : 2 * N * r = 2 * (N * r) := Int.mul_assoc 2 N r
    omega
  rw [hinner]

/-- Exact crossover sign theorem for N >= 2, d >= 2 at p_* = 2 / (2N + d). -/
theorem crossover_exact_at_pstar (N d : Int) (hN : 2 ≤ N) (hd : 2 ≤ d) :
    3 * (2 * N + d) - 2 * (N + d + 2) = 4 * N + d - 4 ∧
    0 < 4 * N + d - 4 ∧
    discInt N d (N - 1) 2 (2 * N + d) =
      (3 * (2 * N + d) - 2 * (N + d + 2)) * (3 * (2 * N + d) - 2 * (N + d + 2)) := by
  have hcf := crossover_factorization N d 2 (2 * N + d)
  have hzero : (2 * N + d) * 2 - 2 * (2 * N + d) = 0 := by omega
  rw [hzero, Int.mul_zero] at hcf
  refine ⟨by omega, by omega, by omega⟩

theorem crossover_regime_below (N d r q : Int) (hN : 2 ≤ N) (hd : 2 ≤ d)
    (hr : 0 < r) (hrq : r < q) (hbelow : (2 * N + d) * r < 2 * q) :
    0 < 3 * q - r * (N + d + 2) ∧
    discInt N d (N - 1) r q < (3 * q - r * (N + d + 2)) * (3 * q - r * (N + d + 2)) := by
  have hcf := crossover_factorization N d r q
  have hprod : 4 * (q - r) * ((2 * N + d) * r - 2 * q) < 0 := by
    have hp : 0 < 4 * (q - r) * (2 * q - (2 * N + d) * r) :=
      Int.mul_pos (by omega) (by omega)
    have heq : 4 * (q - r) * ((2 * N + d) * r - 2 * q)
               = -(4 * (q - r) * (2 * q - (2 * N + d) * r)) := by
      rw [← Int.mul_neg]
      congr 1
      omega
    omega
  have hlin : 0 < 3 * q - r * (N + d + 2) := by
    have h4 : 0 < (4 * N + d - 4) * r := Int.mul_pos (by omega) hr
    have h6 : 3 * (2 * q) - 2 * (r * (N + d + 2))
              = 3 * (2 * q - (2 * N + d) * r) + (4 * N + d - 4) * r := by
      have c1 : r * (N + d + 2) = N * r + d * r + 2 * r := by
        rw [Int.mul_add, Int.mul_add, Int.mul_comm r N, Int.mul_comm r d, Int.mul_comm r 2]
      have c2 : (2 * N + d) * r = 2 * (N * r) + d * r := by
        rw [Int.add_mul, Int.mul_assoc]
      have c3 : (4 * N + d - 4) * r = 4 * (N * r) + d * r - 4 * r := by
        rw [Int.sub_mul, Int.add_mul, Int.mul_assoc]
      rw [c1, c2, c3]
      omega
    omega
  exact ⟨hlin, by omega⟩

theorem crossover_regime_above (N d r q : Int)
    (hrq : r < q) (habove : 2 * q < (2 * N + d) * r) :
    (3 * q - r * (N + d + 2)) * (3 * q - r * (N + d + 2)) < discInt N d (N - 1) r q := by
  have hcf := crossover_factorization N d r q
  have hpos : 0 < 4 * (q - r) * ((2 * N + d) * r - 2 * q) :=
    Int.mul_pos (by omega) (by omega)
  omega

/-- Universal region-separation inequalities for all N >= 2, d >= 2:
    1. g_top(1) = (N+d)/(N+d-1) < 2,
    2. g_top(N) = N*(N+d)/(N+d-1) > N,
    3. Strict ordering 1/(N+d) < 1/(N+d-1) < N/(N+d-1) < (N+1)/(N+d). -/
theorem region_separation_bounds (N d : Int) (hN : 2 ≤ N) (hd : 2 ≤ d) :
    N + d < 2 * (N + d - 1) ∧
    N * (N + d - 1) < N * (N + d) ∧
    N * (N + d) < (N + 1) * (N + d - 1) := by
  refine ⟨by omega, ?_, ?_⟩
  · have : N * (N + d) - N * (N + d - 1) = N := by
      rw [← Int.mul_sub]
      have h1 : N + d - (N + d - 1) = 1 := by omega
      rw [h1, Int.mul_one]
    omega
  · have : (N + 1) * (N + d - 1) - N * (N + d) = d - 1 := by
      rw [Int.add_mul, Int.one_mul, Int.mul_sub, Int.mul_one]
      omega
    omega

/-- Cleared-denominator endpoint identity for Mista-Fiurasek frontier at G_min = N/(N+d-1), F = 1. -/
theorem mista_fiurasek_endpoint_Gmin (N d : Int) :
    let lhs := (N + d - 1) * (N + d - 1) - (d - 1) * (d - 1) - N * N
    lhs = 2 * (N * (d - 1)) ∧
    lhs * lhs = 4 * N * (d - 1) * (d - 1) * N := by
  dsimp only
  have h1 : (N + d - 1) * (N + d - 1) - (d - 1) * (d - 1) - N * N = 2 * (N * (d - 1)) := by
    have hsplit : N + d - 1 = N + (d - 1) := by omega
    rw [hsplit, int_sq_add]
    omega
  refine ⟨h1, ?_⟩
  rw [h1]
  have : (2 * (N * (d - 1))) * (2 * (N * (d - 1)))
         = (2 * 2) * (N * (d - 1) * (d - 1) * N) := by
    simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  rw [this]; simp [Int.mul_assoc]

/-- Universal family of exact rational interior witness points on the Mista-Fiurasek frontier. -/
theorem rational_interior_witness_tradeoff (N d : Int) :
    let lhs := (2 * N + d - 1) * (2 * N + d - 1) - (d - 1) * (d - 1) - N * (4 * N)
    lhs = 4 * (N * (d - 1)) ∧
    lhs * lhs = 4 * N * (d - 1) * (d - 1) * (4 * N) := by
  dsimp only
  have h1 : (2 * N + d - 1) * (2 * N + d - 1) - (d - 1) * (d - 1) - N * (4 * N)
            = 4 * (N * (d - 1)) := by
    have hs : 2 * N + d - 1 = 2 * N + (d - 1) := by omega
    rw [hs, int_sq_add]
    have c1 : 2 * (2 * N * (d - 1)) = 4 * (N * (d - 1)) := by
      have h22 : (2 : Int) * 2 = 4 := rfl
      rw [Int.mul_assoc 2 N (d - 1), ← Int.mul_assoc 2 2 (N * (d - 1)), h22]
    have c2 : (2 * N) * (2 * N) = N * (4 * N) := by
      have : (2 * N) * (2 * N) = (2 * 2) * (N * N) := by
        simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
      have : N * (4 * N) = 4 * (N * N) := by
        simp [Int.mul_assoc, Int.mul_comm]
      omega
    omega
  refine ⟨h1, ?_⟩
  rw [h1]
  have : (4 * (N * (d - 1))) * (4 * (N * (d - 1)))
         = (4 * 4) * (N * (d - 1) * (d - 1) * N) := by
    simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  have : 4 * N * (d - 1) * (d - 1) * (4 * N)
         = (4 * 4) * (N * (d - 1) * (d - 1) * N) := by
    simp [Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]
  omega

/-- Universal anti-estimation left-peak endpoint identity (a = 1 at G = 1/(N+d-1), F = 1). -/
theorem anti_estimation_peak_identity (N d : Int) :
    let K := N + d - 2
    (K + 1) * (K + 1) - 1 - K * K = 2 * K ∧
    (2 * K) * (2 * K) = 4 * K * 1 * K := by
  dsimp only
  have h1 : (N + d - 2 + 1) * (N + d - 2 + 1) - 1 - (N + d - 2) * (N + d - 2)
            = 2 * (N + d - 2) := by
    rw [int_sq_add, Int.mul_one]
    omega
  refine ⟨h1, ?_⟩
  have hL : (2 * (N + d - 2)) * (2 * (N + d - 2))
            = 4 * ((N + d - 2) * (N + d - 2)) := by
    have h22 : (2 : Int) * 2 = 4 := rfl
    rw [Int.mul_assoc 2 (N + d - 2), Int.mul_left_comm (N + d - 2) 2 (N + d - 2),
        ← Int.mul_assoc 2 2, h22]
  have hR : 4 * (N + d - 2) * 1 * (N + d - 2)
            = 4 * ((N + d - 2) * (N + d - 2)) := by
    rw [Int.mul_one, Int.mul_assoc]
  rw [hL, hR]

/-- Universal discrete spectral stability inequality (basis for Theorem 4). -/
def sumWeights : List (Int × Int) → Int
  | [] => 0
  | (w, _) :: xs => w + sumWeights xs

def sumWeightedEigs : List (Int × Int) → Int
  | [] => 0
  | (w, l) :: xs => w * l + sumWeightedEigs xs

/-- Constructive predicate asserting every (weight, eigenvalue) pair satisfies 0 <= w and l <= lam1. -/
def AllBounded (lam1 : Int) : List (Int × Int) → Prop
  | [] => True
  | (w, l) :: xs => (0 ≤ w ∧ l ≤ lam1) ∧ AllBounded lam1 xs

private theorem int_mul_nonneg_constructive (a b : Int) (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := by
  cases a with
  | ofNat m =>
    cases b with
    | ofNat n => exact Int.natCast_nonneg (m * n)
    | negSucc _ => omega
  | negSucc _ => omega

theorem spectral_stability_rest (lam1 : Int) :
    ∀ xs : List (Int × Int),
      AllBounded lam1 xs →
      sumWeightedEigs xs ≤ sumWeights xs * lam1
  | [], _ => by
    change 0 ≤ 0 * lam1
    rw [Int.zero_mul]
    exact Int.le_refl 0
  | (w, l) :: xs, ⟨hhead, htail⟩ => by
    have ih := spectral_stability_rest lam1 xs htail
    change w * l + sumWeightedEigs xs ≤ (w + sumWeights xs) * lam1
    rw [Int.add_mul]
    have hwl : w * l ≤ w * lam1 := by
      have hdiff : 0 ≤ lam1 - l := by omega
      have hprod : 0 ≤ w * (lam1 - l) := int_mul_nonneg_constructive w (lam1 - l) hhead.1 hdiff
      rw [Int.mul_sub] at hprod
      omega
    omega

theorem spectral_stability_gap_bound (lam0 lam1 w0 : Int) (xs : List (Int × Int))
    (h : AllBounded lam1 xs) :
    sumWeights xs * (lam0 - lam1) ≤
      (w0 + sumWeights xs) * lam0 - (w0 * lam0 + sumWeightedEigs xs) := by
  have hrest := spectral_stability_rest lam1 xs h
  rw [Int.mul_sub, Int.add_mul]
  omega

/-- Universal cleared-denominator quadratic-form identity for the top 2x2 block M(N):
    For any scaled weights (r, q) representing p = r/q and real-integer amplitudes (al2, be2, cross)
    with al2 = alpha^2, be2 = beta^2, cross = sqrt(N*(d-1))*alpha*beta:
      r * ((al2 + be2) + N*al2 + (d-1)*be2 + 2*cross) + (q - r) * (N*(al2 + be2) + al2)
      = q*(N + 1)*al2 + 2*r*cross + ((q - r)*N + r*d)*be2. -/
theorem top_quadratic_form_identity (N d r q al2 be2 cross : Int) :
    r * ((al2 + be2) + N * al2 + (d - 1) * be2 + 2 * cross)
      + (q - r) * (N * (al2 + be2) + al2)
    = q * (N + 1) * al2 + 2 * r * cross + ((q - r) * N + r * d) * be2 := by
  have h1 : (al2 + be2) + N * al2 + (d - 1) * be2 + 2 * cross
            = (N + 1) * al2 + d * be2 + 2 * cross := by
    rw [Int.add_mul, Int.sub_mul, Int.one_mul]
    omega
  have h2 : N * (al2 + be2) + al2 = (N + 1) * al2 + N * be2 := by
    rw [Int.mul_add, Int.add_mul, Int.one_mul]
    omega
  rw [h1, h2]
  rw [Int.mul_add, Int.mul_add, Int.mul_add]
  rw [Int.add_mul ((q - r) * N) (r * d) be2]
  have eA : r * ((N + 1) * al2) + (q - r) * ((N + 1) * al2) = q * (N + 1) * al2 := by
    rw [← Int.add_mul r (q - r), Int.mul_assoc]
    have : r + (q - r) = q := by omega
    rw [this]
  have eB : r * (d * be2) = r * d * be2 := by rw [Int.mul_assoc]
  have eC : (q - r) * (N * be2) = (q - r) * N * be2 := by rw [Int.mul_assoc]
  have eD : r * (2 * cross) = 2 * r * cross := by
    rw [← Int.mul_assoc, Int.mul_comm r 2]
  rw [eB, eC, eD]
  omega

end MistaFiurasek