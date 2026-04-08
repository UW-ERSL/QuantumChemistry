"""
molecular_lcu_decomposition.py
================================
Can molecular Hamiltonian coefficient vectors be approximated by
LCU of PyEncode patterns at O(poly(m)) cost?

Strategy: given the sorted PREP amplitude vector |alpha|, try to
decompose it as a weighted sum of PyEncode patterns:
  |alpha> ≈ w1 * GEOMETRIC(r1) + w2 * GEOMETRIC(r2) + ...

If r components with O(poly(m)) circuits each achieve fidelity >= 0.99,
then LCU with r ancilla qubits gives an O(r * poly(m)) PREP circuit.
"""

import numpy as np
import sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution

from openfermion.chem import MolecularData
from openfermionpyscf import run_pyscf
from openfermion.transforms import jordan_wigner

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'PyEncode'))
from pyencode import encode, SPARSE, STEP, GEOMETRIC, WALSH, LCU


# ============================================================
# 1. Generate molecular coefficient vectors
# ============================================================
def get_molecular_prep_vector(geometry, basis='sto-3g', mult=1, charge=0):
    """Return sorted |alpha_j| vector for PREP oracle."""
    mol = MolecularData(geometry=geometry, basis=basis,
                         multiplicity=mult, charge=charge)
    mol = run_pyscf(mol, run_scf=True, run_fci=True)
    qubit_ham = jordan_wigner(mol.get_molecular_hamiltonian())

    coeffs = []
    for pauli_ops, coeff in qubit_ham.terms.items():
        if len(pauli_ops) > 0:
            coeffs.append(abs(coeff.real))

    coeffs = np.array(sorted(coeffs, reverse=True))
    return coeffs, mol.n_qubits, mol.n_orbitals


# ============================================================
# 2. Pattern fitting: multi-geometric decomposition
# ============================================================
def multi_geometric_model(x, params):
    """
    Sum of r geometric sequences: f(x) = sum_k w_k * r_k^x
    params = [w1, r1, w2, r2, ..., wr, rr]
    """
    r_components = len(params) // 2
    result = np.zeros_like(x, dtype=float)
    for k in range(r_components):
        w = params[2*k]
        ratio = params[2*k + 1]
        result += w * (ratio ** x)
    return result


def fit_multi_geometric(coeffs, n_components, method='de'):
    """
    Fit coeffs[i] ≈ sum_k w_k * r_k^i using n_components geometric terms.
    """
    n = len(coeffs)
    x = np.arange(n, dtype=float)

    def objective(params):
        pred = multi_geometric_model(x, params)
        return np.sum((pred - coeffs) ** 2)

    # Bounds: w_k > 0, 0 < r_k < 1
    bounds = []
    for k in range(n_components):
        bounds.append((1e-6, np.max(coeffs) * 2))   # w_k
        bounds.append((0.5, 0.9999))                  # r_k

    if method == 'de':
        result = differential_evolution(objective, bounds, seed=42,
                                         maxiter=500, tol=1e-10,
                                         polish=True)
    else:
        x0 = []
        for k in range(n_components):
            x0.extend([coeffs[0] / n_components,
                        0.9 - 0.2 * k / n_components])
        result = minimize(objective, x0, bounds=bounds, method='L-BFGS-B')

    params = result.x
    pred = multi_geometric_model(x, params)

    # Fidelity: |<exact|approx>|^2 / (||exact||^2 * ||approx||^2)
    fidelity = (np.dot(coeffs, pred)) ** 2 / (
        np.dot(coeffs, coeffs) * np.dot(pred, pred) + 1e-30)

    # Relative L2 error
    rel_error = np.linalg.norm(pred - coeffs) / np.linalg.norm(coeffs)

    # 1-norm relative error: |sum(pred) - sum(coeffs)| / sum(coeffs)
    norm_error = abs(np.sum(pred) - np.sum(coeffs)) / np.sum(coeffs)

    return {
        'params': params,
        'n_components': n_components,
        'fidelity': fidelity,
        'rel_error': rel_error,
        'norm_error': norm_error,
        'predicted': pred,
        'residual': result.fun,
    }


# ============================================================
# 3. Sparse + Geometric hybrid decomposition
# ============================================================
def sparse_plus_geometric(coeffs, K_sparse, n_geo_components=1):
    """
    Decompose as: top K terms via SPARSE + remainder via multi-GEOMETRIC.

    Total cost: O(K*m) for SPARSE + O(n_geo * m) for GEOMETRIC + LCU overhead.
    """
    n = len(coeffs)
    # Top K terms go to SPARSE
    sparse_coeffs = coeffs[:K_sparse].copy()
    # Remainder fitted by geometric
    remainder = coeffs[K_sparse:].copy()

    if len(remainder) < 3:
        return None

    geo_fit = fit_multi_geometric(remainder, n_geo_components)

    # Combined prediction
    pred = np.zeros(n)
    pred[:K_sparse] = sparse_coeffs
    pred[K_sparse:] = geo_fit['predicted']

    fidelity = (np.dot(coeffs, pred)) ** 2 / (
        np.dot(coeffs, coeffs) * np.dot(pred, pred) + 1e-30)
    rel_error = np.linalg.norm(pred - coeffs) / np.linalg.norm(coeffs)

    return {
        'K_sparse': K_sparse,
        'n_geo': n_geo_components,
        'total_components': 1 + n_geo_components,  # 1 SPARSE + n GEO
        'fidelity': fidelity,
        'rel_error': rel_error,
        'geo_params': geo_fit['params'],
        'predicted': pred,
    }


# ============================================================
# 4. Gate count estimation
# ============================================================
def estimate_gate_counts(n, n_terms, decomposition_type, n_components,
                          K_sparse=0):
    """
    Estimate gate counts for different PREP strategies.
    n = number of qubits needed to index Pauli terms.
    """
    m = int(np.ceil(np.log2(max(n_terms, 2))))

    # General state preparation
    general_gates = 2 ** m

    # PyEncode structured
    if decomposition_type == 'multi_geometric':
        # LCU of r GEOMETRIC patterns: each O(m) gates, LCU overhead O(r*m)
        structured_gates = n_components * m + n_components * m  # PREP_ancilla + SELECT
    elif decomposition_type == 'sparse_plus_geometric':
        sparse_cost = K_sparse * m  # SPARSE: O(K*m)
        geo_cost = (n_components - 1) * m  # GEOMETRIC components
        lcu_cost = n_components * m  # LCU overhead
        structured_gates = sparse_cost + geo_cost + lcu_cost
    else:
        structured_gates = general_gates

    return general_gates, structured_gates


# ============================================================
# 5. Circuit validation
# ============================================================
def validate_with_pyencode(coeffs, n_terms, decomp_result, decomp_type):
    """
    Actually build PyEncode circuits and verify fidelity via statevector.
    """
    N = 2 ** int(np.ceil(np.log2(max(n_terms, 2))))
    m = int(np.log2(N))

    if decomp_type == 'multi_geometric':
        params = decomp_result['params']
        r = decomp_result['n_components']

        # Build LCU of GEOMETRIC patterns
        components = []
        for k in range(r):
            w = float(params[2*k])
            ratio = float(params[2*k + 1])
            ratio = max(min(ratio, 0.9999), 0.0001)
            components.append((w, GEOMETRIC(ratio=ratio)))

        try:
            circuit, info = encode(LCU(components), N=N)
            # Get statevector
            from qiskit import transpile
            from qiskit_aer import Aer
            from qiskit.quantum_info import Statevector

            sv = Statevector.from_instruction(circuit)
            amplitudes = np.abs(sv.data[:N])

            # Compare with target (padded)
            target = np.zeros(N)
            target[:len(coeffs)] = coeffs
            target = target / np.linalg.norm(target)
            amplitudes = amplitudes / (np.linalg.norm(amplitudes) + 1e-30)

            circuit_fidelity = np.dot(target, amplitudes) ** 2

            # Gate counts from actual circuit
            qc_t = transpile(circuit, basis_gates=['cx', 'u'],
                              optimization_level=3)
            actual_gates = qc_t.size()
            actual_2q = qc_t.count_ops().get('cx', 0)

            return {
                'circuit_fidelity': circuit_fidelity,
                'actual_gates': actual_gates,
                'actual_2q': actual_2q,
                'success_prob': info.success_probability,
                'circuit_depth': qc_t.depth(),
            }
        except Exception as e:
            return {'error': str(e)}

    return {'error': 'not implemented'}


# ============================================================
# 6. Main experiments
# ============================================================
def experiment_decomposition(name, geometry, basis='sto-3g', **kwargs):
    """Full decomposition analysis for one molecule."""
    coeffs, n_qubits, n_orbitals = get_molecular_prep_vector(
        geometry, basis, **kwargs)
    n_terms = len(coeffs)
    m = int(np.ceil(np.log2(max(n_terms, 2))))

    print(f"\n{'='*72}")
    print(f"  {name}: {n_qubits} qubits, {n_orbitals} orbitals, "
          f"{n_terms} Pauli terms, m={m}")
    print(f"  Coefficient range: [{coeffs[-1]:.6f}, {coeffs[0]:.6f}]")
    print(f"  1-norm: {np.sum(coeffs):.4f}")
    print(f"{'='*72}")

    general_gates = 2 ** m

    # --- Multi-geometric decomposition ---
    print(f"\n  Multi-geometric decomposition:")
    print(f"  {'r':>3s}  {'fidelity':>10s}  {'rel_err':>10s}  "
          f"{'est_gates':>10s}  {'ratio':>8s}  {'parameters':>40s}")
    print(f"  {'-'*90}")

    best_geo = None
    for r in [1, 2, 3, 4, 5]:
        fit = fit_multi_geometric(coeffs, r)
        _, est_gates = estimate_gate_counts(n_qubits, n_terms,
                                             'multi_geometric', r)
        ratio = general_gates / est_gates if est_gates > 0 else 0

        param_str = "  ".join(f"w={fit['params'][2*k]:.4f} "
                               f"r={fit['params'][2*k+1]:.4f}"
                               for k in range(r))

        marker = ""
        if fit['fidelity'] >= 0.999:
            marker = " ***"
            if best_geo is None or r < best_geo['n_components']:
                best_geo = fit

        print(f"  {r:3d}  {fit['fidelity']:10.6f}  {fit['rel_error']:10.6f}  "
              f"{est_gates:10d}  {ratio:7.1f}x  {param_str[:40]}{marker}")

    # --- Sparse + Geometric hybrid ---
    print(f"\n  Sparse + Geometric hybrid decomposition:")
    print(f"  {'K':>3s}  {'r_geo':>5s}  {'fidelity':>10s}  {'rel_err':>10s}  "
          f"{'est_gates':>10s}  {'ratio':>8s}")
    print(f"  {'-'*60}")

    best_hybrid = None
    for K in [5, 10, 20, 30]:
        if K >= n_terms - 3:
            continue
        for r_geo in [1, 2]:
            hybrid = sparse_plus_geometric(coeffs, K, r_geo)
            if hybrid is None:
                continue
            _, est_gates = estimate_gate_counts(
                n_qubits, n_terms, 'sparse_plus_geometric',
                hybrid['total_components'], K)
            ratio = general_gates / est_gates if est_gates > 0 else 0

            marker = ""
            if hybrid['fidelity'] >= 0.999:
                marker = " ***"
                if best_hybrid is None or est_gates < estimate_gate_counts(
                    n_qubits, n_terms, 'sparse_plus_geometric',
                    best_hybrid['total_components'],
                    best_hybrid['K_sparse'])[1]:
                    best_hybrid = hybrid

            print(f"  {K:3d}  {r_geo:5d}  {hybrid['fidelity']:10.6f}  "
                  f"{hybrid['rel_error']:10.6f}  {est_gates:10d}  "
                  f"{ratio:7.1f}x{marker}")

    # --- Circuit validation for best result ---
    if best_geo is not None and n_terms <= 64:  # only validate small cases
        print(f"\n  Circuit validation (multi-geometric, r={best_geo['n_components']}):")
        val = validate_with_pyencode(coeffs, n_terms, best_geo,
                                      'multi_geometric')
        if 'error' not in val:
            print(f"    Circuit fidelity: {val['circuit_fidelity']:.6f}")
            print(f"    Actual gates: {val['actual_gates']} "
                  f"(2q: {val['actual_2q']})")
            print(f"    Circuit depth: {val['circuit_depth']}")
            print(f"    Success probability: {val['success_prob']:.4f}")
            print(f"    General would need: ~{general_gates} gates")
            print(f"    Ratio: {general_gates / max(val['actual_gates'], 1):.1f}x")
        else:
            print(f"    Validation failed: {val['error']}")

    return coeffs, best_geo, best_hybrid


def plot_decomposition(name, coeffs, fit_result, filename):
    """Visualize the decomposition quality."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    x = np.arange(len(coeffs))

    # Sorted profile with fit
    axes[0].bar(x, coeffs, width=1.0, color='steelblue', alpha=0.6,
                label='Exact')
    if fit_result is not None:
        axes[0].plot(x, fit_result['predicted'][:len(coeffs)], 'r-',
                     linewidth=2, label=f"r={fit_result['n_components']} geo")
    axes[0].set_xlabel('Term index (sorted)')
    axes[0].set_ylabel('|coefficient|')
    axes[0].set_title(f'{name}: coefficient profile')
    axes[0].legend(fontsize=9)

    # Log scale
    axes[1].semilogy(x, coeffs, 'b.', markersize=3, label='Exact')
    if fit_result is not None:
        pred = fit_result['predicted'][:len(coeffs)]
        axes[1].semilogy(x, np.maximum(pred, 1e-15), 'r-', linewidth=1.5,
                          label='Fit')
    axes[1].set_xlabel('Term index (sorted)')
    axes[1].set_ylabel('|coefficient| (log)')
    axes[1].set_title('Log scale')
    axes[1].legend(fontsize=9)

    # Residual
    if fit_result is not None:
        pred = fit_result['predicted'][:len(coeffs)]
        residual = np.abs(coeffs - pred)
        axes[2].bar(x, residual, width=1.0, color='orange', alpha=0.7)
        axes[2].set_xlabel('Term index')
        axes[2].set_ylabel('|exact - fit|')
        axes[2].set_title(f"Residual (fidelity={fit_result['fidelity']:.4f})")
    else:
        axes[2].text(0.5, 0.5, 'No fit', ha='center', va='center',
                      transform=axes[2].transAxes)

    plt.tight_layout()
    plt.savefig(f'./figs/{filename}', bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  Plot saved: {filename}")


# ============================================================
if __name__ == "__main__":
    print("=" * 72)
    print("MOLECULAR LCU DECOMPOSITION: CAN WE BUILD THE CIRCUITS?")
    print("=" * 72)

    # H2
    coeffs_h2, geo_h2, hyb_h2 = experiment_decomposition(
        'H2', [('H', (0,0,0)), ('H', (0,0,0.74))])
    plot_decomposition('H2', coeffs_h2, geo_h2, 'decomp_h2.pdf')

    # H4 chain
    coeffs_h4, geo_h4, hyb_h4 = experiment_decomposition(
        'H4 chain', [('H', (0,0,i*1.0)) for i in range(4)])
    plot_decomposition('H4', coeffs_h4, geo_h4, 'decomp_h4.pdf')

    # LiH
    coeffs_lih, geo_lih, hyb_lih = experiment_decomposition(
        'LiH', [('Li', (0,0,0)), ('H', (0,0,1.6))])
    plot_decomposition('LiH', coeffs_lih, geo_lih, 'decomp_lih.pdf')

    # BeH2
    coeffs_beh2, geo_beh2, hyb_beh2 = experiment_decomposition(
        'BeH2', [('Be', (0,0,0)), ('H', (0,0,-1.3)), ('H', (0,0,1.3))])
    plot_decomposition('BeH2', coeffs_beh2, geo_beh2, 'decomp_beh2.pdf')

    # H2O
    angle_rad = np.radians(104.5)
    oh = 0.96
    coeffs_h2o, geo_h2o, hyb_h2o = experiment_decomposition(
        'H2O',
        [('O', (0,0,0)),
         ('H', (oh*np.sin(angle_rad/2), 0, oh*np.cos(angle_rad/2))),
         ('H', (-oh*np.sin(angle_rad/2), 0, oh*np.cos(angle_rad/2)))])
    plot_decomposition('H2O', coeffs_h2o, geo_h2o, 'decomp_h2o.pdf')

    # Summary
    print("\n" + "=" * 72)
    print("SUMMARY: Can we build O(poly(m)) PREP circuits?")
    print("=" * 72)

    for name, coeffs, geo, hyb in [
        ('H2', coeffs_h2, geo_h2, hyb_h2),
        ('H4', coeffs_h4, geo_h4, hyb_h4),
        ('LiH', coeffs_lih, geo_lih, hyb_lih),
        ('BeH2', coeffs_beh2, geo_beh2, hyb_beh2),
        ('H2O', coeffs_h2o, geo_h2o, hyb_h2o),
    ]:
        n = len(coeffs)
        m = int(np.ceil(np.log2(n)))
        gen = 2 ** m

        geo_str = "none"
        if geo is not None:
            r = geo['n_components']
            est = r * m * 2
            geo_str = f"r={r}, fid={geo['fidelity']:.4f}, ~{est} gates ({gen/est:.0f}x)"

        hyb_str = "none"
        if hyb is not None:
            est_h = (hyb['K_sparse'] * m + hyb['n_geo'] * m +
                     hyb['total_components'] * m)
            hyb_str = (f"K={hyb['K_sparse']}+{hyb['n_geo']}geo, "
                       f"fid={hyb['fidelity']:.4f}, ~{est_h} gates ({gen/est_h:.0f}x)")

        print(f"\n  {name} ({n} terms, m={m}, general={gen} gates):")
        print(f"    Multi-geometric: {geo_str}")
        print(f"    Sparse+geometric: {hyb_str}")
