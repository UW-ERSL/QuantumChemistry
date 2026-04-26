"""
lattice_prep_analysis.py
=========================
Landscape analysis: What structure do Pauli coefficient vectors
of lattice model Hamiltonians actually have?

Covers analytically constructed model Hamiltonians only:
Fermi-Hubbard, Heisenberg XXZ, and transverse-field Ising (TFIM).
These are built directly from Pauli operators in numpy — no PySCF
or OpenFermion required. For molecular (ab initio) Hamiltonians,
see molecular_prep_landscape.py and molecular_lcu_decomposition.py.

For each Hamiltonian family, we analyze the PREP amplitude vector
|alpha> proportional to sum_j sqrt(|alpha_j|) |j> and characterize:
  1. Sorted coefficient profile (decay rate, sparsity)
  2. Number of distinct values (Walsh/Step exploitability)
  3. DFT sparsity (Fourier exploitability)
  4. Geometric decay fit (Geometric exploitability)
  5. How structure changes with parameters
  6. PREP cost as fraction of total LCU cost
"""

import numpy as np
import itertools
from functools import reduce
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================
# Pauli decomposition
# ============================================================
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = [I2, X, Y, Z]
PAULI_LABELS = ['I', 'X', 'Y', 'Z']


def pauli_decompose(H):
    n = int(np.log2(H.shape[0]))
    N = 2 ** n
    terms = []
    for idx in itertools.product(range(4), repeat=n):
        P = reduce(np.kron, [PAULIS[i] for i in idx])
        coeff = np.trace(P @ H).real / N
        if abs(coeff) > 1e-12:
            label = ''.join(PAULI_LABELS[i] for i in idx)
            terms.append((label, coeff))
    return terms


# ============================================================
# Hamiltonian builders
# ============================================================
def _op(gate, site, n_q):
    ops = [I2] * n_q
    ops[site] = gate
    return reduce(np.kron, ops)


def hubbard_1d(L, t_hop=1.0, U_val=4.0):
    n_q = 2 * L
    N = 2 ** n_q
    H = np.zeros((N, N), dtype=complex)
    for sigma in range(2):
        for i in range(L - 1):
            si, sj = 2*i + sigma, 2*(i+1) + sigma
            zs = np.eye(N, dtype=complex)
            for k in range(si+1, sj):
                zs = zs @ _op(Z, k, n_q)
            xx = _op(X, si, n_q) @ zs @ _op(X, sj, n_q)
            yy = _op(Y, si, n_q) @ zs @ _op(Y, sj, n_q)
            H += -t_hop * 0.5 * (xx + yy)
    for i in range(L):
        n_up = (np.eye(N) - _op(Z, 2*i, n_q)) / 2
        n_dn = (np.eye(N) - _op(Z, 2*i+1, n_q)) / 2
        H += U_val * n_up @ n_dn
    return np.real(H)


def heisenberg_xxz(L, J=1.0, delta=1.0):
    N = 2 ** L
    H = np.zeros((N, N), dtype=complex)
    for i in range(L - 1):
        for P in [X, Y]:
            H += J * (_op(P, i, L) @ _op(P, i+1, L))
        H += J * delta * (_op(Z, i, L) @ _op(Z, i+1, L))
    return np.real(H)


def tfim(L, g=1.0):
    N = 2 ** L
    H = np.zeros((N, N), dtype=complex)
    for i in range(L - 1):
        H -= _op(Z, i, L) @ _op(Z, i+1, L)
    for i in range(L):
        H -= g * _op(X, i, L)
    return np.real(H)


def heisenberg_with_field(L, J=1.0, delta=1.0, h_z=0.5):
    """Heisenberg XXZ + longitudinal field h_z * sum Z_i"""
    H = heisenberg_xxz(L, J, delta)
    N = 2 ** L
    for i in range(L):
        H += h_z * np.real(_op(Z, i, L))
    return H


def hubbard_inhomogeneous(L, t_hop=1.0, U_vals=None):
    """Hubbard with site-dependent U: breaks translational invariance."""
    if U_vals is None:
        U_vals = np.linspace(2.0, 6.0, L)  # varying U across sites
    n_q = 2 * L
    N = 2 ** n_q
    H = np.zeros((N, N), dtype=complex)
    for sigma in range(2):
        for i in range(L - 1):
            si, sj = 2*i + sigma, 2*(i+1) + sigma
            zs = np.eye(N, dtype=complex)
            for k in range(si+1, sj):
                zs = zs @ _op(Z, k, n_q)
            xx = _op(X, si, n_q) @ zs @ _op(X, sj, n_q)
            yy = _op(Y, si, n_q) @ zs @ _op(Y, sj, n_q)
            H += -t_hop * 0.5 * (xx + yy)
    for i in range(L):
        n_up = (np.eye(N) - _op(Z, 2*i, n_q)) / 2
        n_dn = (np.eye(N) - _op(Z, 2*i+1, n_q)) / 2
        H += U_vals[i] * n_up @ n_dn
    return np.real(H)


# ============================================================
# Analysis functions
# ============================================================
def analyze_coefficients(terms, label=""):
    """Comprehensive structural analysis of Pauli coefficient vector."""
    coeffs = np.array([abs(t[1]) for t in terms])
    coeffs_sorted = np.sort(coeffs)[::-1]  # descending
    N = len(coeffs)

    # Basic stats
    n_nonzero = np.sum(coeffs > 1e-12)
    unique_vals = np.unique(np.round(coeffs[coeffs > 1e-12], 8))
    n_distinct = len(unique_vals)

    # Sparsity: what fraction of possible terms are nonzero?
    # For n qubits, there are 4^n possible Pauli terms
    n_qubits = len(terms[0][0])
    n_possible = 4 ** n_qubits
    sparsity = n_nonzero / n_possible

    # Geometric decay fit: fit log(sorted coeffs) to a line
    nonzero_sorted = coeffs_sorted[coeffs_sorted > 1e-12]
    if len(nonzero_sorted) > 2:
        x_fit = np.arange(len(nonzero_sorted))
        log_coeffs = np.log(nonzero_sorted + 1e-15)
        slope, intercept = np.polyfit(x_fit, log_coeffs, 1)
        geo_ratio = np.exp(slope)
        residual = np.std(log_coeffs - (slope * x_fit + intercept))
        geo_fit_quality = 1.0 - residual / (np.std(log_coeffs) + 1e-15)
    else:
        geo_ratio = 0
        geo_fit_quality = 0

    # Walsh exploitability: how many distinct values?
    # Walsh works perfectly with 2 distinct values
    walsh_score = 1.0 if n_distinct <= 2 else 2.0 / n_distinct

    # LCU groupability: how many groups of equal-coefficient terms?
    value_counts = {}
    for c in coeffs[coeffs > 1e-12]:
        key = round(c, 8)
        value_counts[key] = value_counts.get(key, 0) + 1

    # Concentration: what fraction of 1-norm is in top K terms?
    total_norm = np.sum(coeffs)
    top_k_fracs = {}
    for k in [1, 2, 5, 10]:
        if k <= len(coeffs_sorted):
            top_k_fracs[k] = np.sum(coeffs_sorted[:k]) / total_norm

    return {
        'label': label,
        'n_qubits': n_qubits,
        'n_terms': N,
        'n_nonzero': n_nonzero,
        'n_possible': n_possible,
        'sparsity': sparsity,
        'n_distinct': n_distinct,
        'unique_vals': unique_vals,
        'value_counts': value_counts,
        'geo_ratio': geo_ratio,
        'geo_fit_quality': geo_fit_quality,
        'walsh_score': walsh_score,
        'top_k_fracs': top_k_fracs,
        'coeffs_sorted': coeffs_sorted,
        '1_norm': total_norm,
    }


def print_analysis(a):
    """Pretty-print the analysis results."""
    print(f"\n  {a['label']}")
    print(f"    Qubits: {a['n_qubits']},  Pauli terms: {a['n_nonzero']}/{a['n_possible']} "
          f"({a['sparsity']:.1%} dense)")
    print(f"    Distinct |coeff| values: {a['n_distinct']}")
    if a['n_distinct'] <= 8:
        for val, count in sorted(a['value_counts'].items(), reverse=True):
            print(f"      |alpha| = {val:8.4f}  x {count} terms")
    else:
        print(f"      (too many to list, showing top 5)")
        for val, count in sorted(a['value_counts'].items(),
                                  key=lambda x: -x[0])[:5]:
            print(f"      |alpha| = {val:8.4f}  x {count} terms")
    print(f"    1-norm: {a['1_norm']:.4f}")
    print(f"    Concentration: ", end="")
    for k, frac in a['top_k_fracs'].items():
        print(f"top-{k}={frac:.0%}  ", end="")
    print()
    print(f"    Geometric fit: ratio={a['geo_ratio']:.4f}, "
          f"R²={a['geo_fit_quality']:.3f}")
    print(f"    Walsh score: {a['walsh_score']:.2f} "
          f"({'exploitable' if a['walsh_score'] >= 0.5 else 'not exploitable'})")

    # Verdict
    if a['n_distinct'] <= 2:
        verdict = "WALSH/STEP: O(m) gates"
    elif a['n_distinct'] <= 4 and a['n_nonzero'] <= 2 * a['n_qubits']:
        verdict = "SPARSE: O(sm) gates"
    elif a['geo_fit_quality'] > 0.95:
        verdict = "GEOMETRIC: O(m) gates"
    elif a['n_distinct'] <= 6:
        verdict = f"LCU of {a['n_distinct']} patterns: O({a['n_distinct']}*poly(m)) gates"
    else:
        verdict = f"GENERAL: O(2^m) gates — {a['n_distinct']} distinct values"
    print(f"    ** Verdict: {verdict}")


# ============================================================
# Experiments
# ============================================================
def experiment_model_hamiltonians():
    """Analyze coefficient structure for standard model Hamiltonians."""
    print("=" * 72)
    print("EXPERIMENT 1: Model Hamiltonian coefficient structure")
    print("=" * 72)

    configs = [
        ("Hubbard L=2, U/t=4", lambda: hubbard_1d(2, U_val=4.0)),
        ("Hubbard L=2, U/t=2", lambda: hubbard_1d(2, U_val=2.0)),
        ("Hubbard L=3, U/t=4", lambda: hubbard_1d(3, U_val=4.0)),
        ("Heisenberg L=3, D=1 (XXX)", lambda: heisenberg_xxz(3, delta=1.0)),
        ("Heisenberg L=4, D=1 (XXX)", lambda: heisenberg_xxz(4, delta=1.0)),
        ("Heisenberg L=3, D=0.5 (XXZ)", lambda: heisenberg_xxz(3, delta=0.5)),
        ("TFIM L=3, g=1.0", lambda: tfim(3, g=1.0)),
        ("TFIM L=4, g=1.0", lambda: tfim(4, g=1.0)),
        ("Heisenberg+field L=3", lambda: heisenberg_with_field(3, h_z=0.5)),
        ("Hubbard inhomogeneous L=2", lambda: hubbard_inhomogeneous(2)),
    ]

    results = []
    for label, H_fn in configs:
        H = H_fn()
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, label)
        print_analysis(a)
        results.append(a)

    return results


def experiment_parameter_sweep():
    """How does coefficient structure change with parameters?"""
    print("\n" + "=" * 72)
    print("EXPERIMENT 2: Structure vs parameters")
    print("=" * 72)

    # Hubbard: sweep U/t
    print("\n  Hubbard L=2: U/t sweep")
    print(f"  {'U/t':>6s}  {'#terms':>6s}  {'#distinct':>9s}  {'groups':>40s}")
    print(f"  {'-'*70}")
    for U in [0.5, 1.0, 2.0, 4.0, 6.0, 8.0]:
        H = hubbard_1d(2, U_val=U)
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, f"U/t={U}")
        groups = "  ".join(f"{v:.3f}x{c}" for v, c in
                          sorted(a['value_counts'].items(), reverse=True))
        print(f"  {U:6.1f}  {a['n_nonzero']:6d}  {a['n_distinct']:9d}  {groups}")

    # Heisenberg: sweep delta
    print(f"\n  Heisenberg L=3: Delta sweep")
    print(f"  {'Delta':>6s}  {'#terms':>6s}  {'#distinct':>9s}  {'groups':>40s}")
    print(f"  {'-'*70}")
    for delta in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        H = heisenberg_xxz(3, delta=delta)
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, f"delta={delta}")
        groups = "  ".join(f"{v:.3f}x{c}" for v, c in
                          sorted(a['value_counts'].items(), reverse=True))
        print(f"  {delta:6.1f}  {a['n_nonzero']:6d}  {a['n_distinct']:9d}  {groups}")

    # Inhomogeneous Hubbard: sweep disorder
    print(f"\n  Inhomogeneous Hubbard L=2: disorder sweep")
    print(f"  {'disorder':>8s}  {'#terms':>6s}  {'#distinct':>9s}  {'verdict':>30s}")
    print(f"  {'-'*60}")
    for disorder in [0.0, 0.1, 0.5, 1.0, 2.0]:
        np.random.seed(42)
        U_base = 4.0
        U_vals = U_base + disorder * np.random.randn(2)
        U_vals = np.maximum(U_vals, 0.1)
        H = hubbard_inhomogeneous(2, U_vals=U_vals)
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, f"disorder={disorder}")
        if a['n_distinct'] <= 2:
            v = "WALSH"
        elif a['n_distinct'] <= 4:
            v = f"LCU({a['n_distinct']} groups)"
        else:
            v = f"GENERAL({a['n_distinct']} distinct)"
        print(f"  {disorder:8.1f}  {a['n_nonzero']:6d}  {a['n_distinct']:9d}  {v:>30s}")


def experiment_scaling():
    """How does the number of distinct coefficient values scale with L?"""
    print("\n" + "=" * 72)
    print("EXPERIMENT 3: Scaling with system size")
    print("=" * 72)

    print(f"\n  {'Model':<25s}  {'L':>3s}  {'n_q':>4s}  {'#terms':>7s}  "
          f"{'#distinct':>9s}  {'sparsity':>9s}  {'verdict':>20s}")
    print(f"  {'-'*85}")

    # Heisenberg (tractable up to L=6 or so for Pauli decomp)
    for L in [2, 3, 4, 5]:
        H = heisenberg_xxz(L, delta=1.0)
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, f"Heis L={L}")
        v = "WALSH" if a['n_distinct'] <= 2 else f"{a['n_distinct']} distinct"
        print(f"  {'Heisenberg XXX':<25s}  {L:3d}  {L:4d}  {a['n_nonzero']:7d}  "
              f"{a['n_distinct']:9d}  {a['sparsity']:9.1%}  {v:>20s}")

    # TFIM
    for L in [2, 3, 4, 5]:
        H = tfim(L, g=1.0)
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, f"TFIM L={L}")
        v = "WALSH" if a['n_distinct'] <= 2 else f"{a['n_distinct']} distinct"
        print(f"  {'TFIM g=1':<25s}  {L:3d}  {L:4d}  {a['n_nonzero']:7d}  "
              f"{a['n_distinct']:9d}  {a['sparsity']:9.1%}  {v:>20s}")

    # Hubbard (expensive: 2L qubits)
    for L in [2, 3]:
        H = hubbard_1d(L, U_val=4.0)
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, f"Hubbard L={L}")
        v = f"{a['n_distinct']} distinct"
        print(f"  {'Hubbard U/t=4':<25s}  {L:3d}  {2*L:4d}  {a['n_nonzero']:7d}  "
              f"{a['n_distinct']:9d}  {a['sparsity']:9.1%}  {v:>20s}")

    # Heisenberg + field
    for L in [2, 3, 4, 5]:
        H = heisenberg_with_field(L, h_z=0.5)
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, f"Heis+field L={L}")
        v = f"{a['n_distinct']} distinct"
        print(f"  {'Heisenberg+field':<25s}  {L:3d}  {L:4d}  {a['n_nonzero']:7d}  "
              f"{a['n_distinct']:9d}  {a['sparsity']:9.1%}  {v:>20s}")


def experiment_coefficient_profile():
    """Plot sorted coefficient profiles to visualize structure."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    configs = [
        ("Hubbard L=2, U/t=4", hubbard_1d(2, U_val=4.0)),
        ("Hubbard L=3, U/t=4", hubbard_1d(3, U_val=4.0)),
        ("Heisenberg L=4", heisenberg_xxz(4, delta=1.0)),
        ("Heisenberg+field L=4", heisenberg_with_field(4, h_z=0.5)),
        ("TFIM L=4, g=1", tfim(4, g=1.0)),
        ("Inhomogeneous Hubbard L=2", hubbard_inhomogeneous(2)),
    ]

    for ax, (label, H) in zip(axes.flat, configs):
        terms = pauli_decompose(H)
        coeffs = np.array([abs(t[1]) for t in terms])
        coeffs_sorted = np.sort(coeffs[coeffs > 1e-12])[::-1]

        ax.bar(range(len(coeffs_sorted)), coeffs_sorted, width=1.0,
               color='steelblue', alpha=0.8)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('Term index (sorted)')
        ax.set_ylabel('|coefficient|')

        # Mark distinct values with horizontal lines
        unique_vals = np.unique(np.round(coeffs_sorted, 6))
        for val in unique_vals:
            ax.axhline(val, color='red', alpha=0.3, linewidth=0.5)

        ax.text(0.95, 0.95, f"{len(unique_vals)} distinct",
                transform=ax.transAxes, ha='right', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig('./figs/prep_coefficient_profiles.pdf',
                bbox_inches='tight')
    plt.close()
    print("\n  Coefficient profiles saved to prep_coefficient_profiles.pdf")


def experiment_grouped_lcu_cost():
    """Estimate PREP cost as fraction of total LCU cost."""
    print("\n" + "=" * 72)
    print("EXPERIMENT 4: PREP cost fraction in LCU simulation")
    print("=" * 72)

    print(f"\n  For LCU Hamiltonian simulation, total cost per query = "
          f"PREP + SELECT + PREP†")
    print(f"  PREP = O(2^m) general, or O(poly(m)) if structured")
    print(f"  SELECT = O(L * n) where L = #groups, n = #qubits")
    print(f"  Polynomial degree d = O(alpha * t / epsilon)")
    print()

    print(f"  {'Model':<25s}  {'n_q':>4s}  {'L_terms':>7s}  "
          f"{'alpha':>7s}  {'PREP_gen':>9s}  {'SELECT':>8s}  "
          f"{'PREP%':>6s}  {'#distinct':>9s}")
    print(f"  {'-'*85}")

    for label, H_fn, n_q in [
        ("Heisenberg L=4", lambda: heisenberg_xxz(4), 4),
        ("Heisenberg L=5", lambda: heisenberg_xxz(5), 5),
        ("TFIM L=4", lambda: tfim(4), 4),
        ("TFIM L=5", lambda: tfim(5), 5),
        ("Hubbard L=2", lambda: hubbard_1d(2), 4),
        ("Hubbard L=3", lambda: hubbard_1d(3), 6),
        ("Heis+field L=4", lambda: heisenberg_with_field(4), 4),
        ("Heis+field L=5", lambda: heisenberg_with_field(5), 5),
    ]:
        H = H_fn()
        terms = pauli_decompose(H)
        a = analyze_coefficients(terms, label)

        L_terms = a['n_nonzero']
        alpha = a['1_norm']
        m = int(np.ceil(np.log2(max(L_terms, 2))))

        # Cost estimates
        prep_general = 2 ** m  # O(2^m)
        select_cost = L_terms * n_q  # O(L * n), each Pauli string costs n gates
        prep_fraction = prep_general / (2 * prep_general + select_cost)

        print(f"  {label:<25s}  {n_q:4d}  {L_terms:7d}  "
              f"{alpha:7.2f}  {prep_general:9d}  {select_cost:8d}  "
              f"{prep_fraction:5.0%}  {a['n_distinct']:9d}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("=" * 72)
    print("PREP ORACLE LANDSCAPE ANALYSIS")
    print("=" * 72)

    results = experiment_model_hamiltonians()
    experiment_parameter_sweep()
    experiment_scaling()
    experiment_grouped_lcu_cost()
    experiment_coefficient_profile()

    # Summary
    print("\n" + "=" * 72)
    print("KEY FINDINGS")
    print("=" * 72)

    exploitable = [r for r in results if r['n_distinct'] <= 4]
    general = [r for r in results if r['n_distinct'] > 4]

    print(f"\n  Exploitable (≤4 distinct values): {len(exploitable)}/{len(results)}")
    for r in exploitable:
        print(f"    {r['label']}: {r['n_distinct']} distinct values")

    print(f"\n  General (>4 distinct values): {len(general)}/{len(results)}")
    for r in general:
        print(f"    {r['label']}: {r['n_distinct']} distinct values")

    print(f"\n  Key observation: translationally invariant Hamiltonians")
    print(f"  (uniform couplings) have few distinct coefficient values.")
    print(f"  Breaking translational invariance (disorder, fields,")
    print(f"  inhomogeneity) increases the number of distinct values.")
