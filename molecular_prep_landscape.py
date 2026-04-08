"""
molecular_prep_landscape.py
=============================
Analyze Pauli coefficient structure of molecular Hamiltonians
to determine PyEncode exploitability for PREP oracles.

Key question: Do molecular Hamiltonians have coefficient vectors
with exploitable structure (few distinct values, clustering,
geometric decay), or are they unstructured?
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter

from openfermion.chem import MolecularData
from openfermionpyscf import run_pyscf
from openfermion.transforms import jordan_wigner


# ============================================================
# 1. Molecule builders
# ============================================================
def build_molecule(name, geometry, basis='sto-3g', multiplicity=1, charge=0):
    """Build molecular Hamiltonian and return Pauli decomposition."""
    mol = MolecularData(geometry=geometry, basis=basis,
                         multiplicity=multiplicity, charge=charge)
    mol = run_pyscf(mol, run_scf=True, run_fci=True)
    ham = mol.get_molecular_hamiltonian()
    qubit_ham = jordan_wigner(ham)

    # Extract coefficients (exclude identity)
    terms = []
    identity_coeff = 0
    for pauli_ops, coeff in qubit_ham.terms.items():
        if len(pauli_ops) == 0:
            identity_coeff = coeff.real
        else:
            terms.append((pauli_ops, coeff.real))

    coeffs = np.array([abs(t[1]) for t in terms])
    n_qubits = mol.n_qubits

    return {
        'name': name,
        'n_qubits': n_qubits,
        'n_orbitals': mol.n_orbitals,
        'n_electrons': mol.n_electrons,
        'terms': terms,
        'coeffs': coeffs,
        'identity': identity_coeff,
        'fci_energy': mol.fci_energy,
        'hf_energy': mol.hf_energy,
        'basis': basis,
    }


def h2(bond_length=0.74):
    return build_molecule(
        f'H2 (r={bond_length})',
        [('H', (0, 0, 0)), ('H', (0, 0, bond_length))],
        basis='sto-3g'
    )


def lih(bond_length=1.6):
    return build_molecule(
        f'LiH (r={bond_length})',
        [('Li', (0, 0, 0)), ('H', (0, 0, bond_length))],
        basis='sto-3g'
    )


def beh2(bond_length=1.3):
    return build_molecule(
        f'BeH2 (r={bond_length})',
        [('Be', (0, 0, 0)),
         ('H', (0, 0, -bond_length)),
         ('H', (0, 0, bond_length))],
        basis='sto-3g'
    )


def h2o(angle=104.5, oh_length=0.96):
    """Water molecule."""
    angle_rad = np.radians(angle)
    return build_molecule(
        f'H2O',
        [('O', (0, 0, 0)),
         ('H', (oh_length * np.sin(angle_rad/2), 0,
                oh_length * np.cos(angle_rad/2))),
         ('H', (-oh_length * np.sin(angle_rad/2), 0,
                oh_length * np.cos(angle_rad/2)))],
        basis='sto-3g'
    )


def h_chain(n_atoms, spacing=1.0):
    """Linear hydrogen chain."""
    geom = [('H', (0, 0, i * spacing)) for i in range(n_atoms)]
    return build_molecule(
        f'H{n_atoms} chain (r={spacing})',
        geom, basis='sto-3g'
    )


# ============================================================
# 2. Coefficient analysis
# ============================================================
def analyze_molecular_coeffs(mol_data):
    """Detailed structural analysis of molecular Pauli coefficients."""
    coeffs = mol_data['coeffs']
    if len(coeffs) == 0:
        return None

    coeffs_sorted = np.sort(coeffs)[::-1]
    n_terms = len(coeffs)
    n_qubits = mol_data['n_qubits']

    # Distinct values at various tolerances
    distinct_at_tol = {}
    for tol in [1e-10, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2, 1e-1]:
        rounded = np.round(coeffs / tol) * tol
        distinct_at_tol[tol] = len(np.unique(rounded[rounded > tol]))

    # Clustering analysis: group coefficients that are within
    # relative tolerance of each other
    def count_clusters(vals, rel_tol):
        if len(vals) == 0:
            return 0
        sorted_v = np.sort(vals)[::-1]
        clusters = 1
        cluster_center = sorted_v[0]
        for v in sorted_v[1:]:
            if abs(v - cluster_center) / (cluster_center + 1e-15) > rel_tol:
                clusters += 1
                cluster_center = v
        return clusters

    clusters_at_tol = {}
    nonzero = coeffs[coeffs > 1e-10]
    for rel_tol in [0.01, 0.02, 0.05, 0.10, 0.20]:
        clusters_at_tol[rel_tol] = count_clusters(nonzero, rel_tol)

    # Geometric decay analysis
    if len(coeffs_sorted) > 3:
        nonzero_sorted = coeffs_sorted[coeffs_sorted > 1e-12]
        if len(nonzero_sorted) > 3:
            x_fit = np.arange(len(nonzero_sorted))
            log_c = np.log(nonzero_sorted)
            slope, intercept = np.polyfit(x_fit, log_c, 1)
            predicted = slope * x_fit + intercept
            ss_res = np.sum((log_c - predicted) ** 2)
            ss_tot = np.sum((log_c - np.mean(log_c)) ** 2)
            r_squared = 1 - ss_res / (ss_tot + 1e-15)
            geo_ratio = np.exp(slope)
        else:
            r_squared = 0
            geo_ratio = 0
    else:
        r_squared = 0
        geo_ratio = 0

    # 1-norm and concentration
    total_norm = np.sum(coeffs)
    cumulative = np.cumsum(coeffs_sorted) / total_norm

    # How many terms needed for 90%, 95%, 99% of 1-norm?
    thresholds = {}
    for pct in [0.50, 0.80, 0.90, 0.95, 0.99]:
        idx = np.searchsorted(cumulative, pct)
        thresholds[pct] = min(idx + 1, n_terms)

    return {
        'n_terms': n_terms,
        'n_qubits': n_qubits,
        'distinct_at_tol': distinct_at_tol,
        'clusters_at_tol': clusters_at_tol,
        'geo_ratio': geo_ratio,
        'geo_r_squared': r_squared,
        'total_1_norm': total_norm,
        'concentration': thresholds,
        'max_coeff': coeffs_sorted[0],
        'min_coeff': coeffs_sorted[-1] if coeffs_sorted[-1] > 1e-12 else 0,
        'coeffs_sorted': coeffs_sorted,
    }


# ============================================================
# 3. Experiments
# ============================================================
def experiment_molecules():
    """Analyze coefficient structure for various molecules."""
    print("=" * 76)
    print("MOLECULAR HAMILTONIAN PREP LANDSCAPE")
    print("=" * 76)

    molecules = []
    # H2
    molecules.append(h2(0.74))
    # LiH
    molecules.append(lih(1.6))
    # BeH2
    try:
        molecules.append(beh2(1.3))
    except Exception as e:
        print(f"  BeH2 failed: {e}")
    # H2O
    try:
        molecules.append(h2o())
    except Exception as e:
        print(f"  H2O failed: {e}")
    # H chains
    for n in [3, 4]:
        try:
            molecules.append(h_chain(n, spacing=1.0))
        except Exception as e:
            print(f"  H{n} chain failed: {e}")

    all_analyses = []
    for mol_data in molecules:
        a = analyze_molecular_coeffs(mol_data)
        if a is None:
            continue
        all_analyses.append((mol_data, a))

        print(f"\n  {mol_data['name']}")
        print(f"    Qubits: {a['n_qubits']},  "
              f"Orbitals: {mol_data['n_orbitals']},  "
              f"Electrons: {mol_data['n_electrons']}")
        print(f"    Pauli terms: {a['n_terms']}  (of {4**a['n_qubits']} possible)")
        print(f"    1-norm: {a['total_1_norm']:.4f}")
        print(f"    Coefficient range: [{a['min_coeff']:.6f}, {a['max_coeff']:.6f}]")

        print(f"    Distinct values at tolerance:")
        for tol, nd in a['distinct_at_tol'].items():
            print(f"      tol={tol:.0e}: {nd} distinct")

        print(f"    Clusters (relative tolerance):")
        for rt, nc in a['clusters_at_tol'].items():
            marker = " <-- PyEncode LCU feasible" if nc <= 6 else ""
            print(f"      rel_tol={rt:.0%}: {nc} clusters{marker}")

        print(f"    Geometric fit: ratio={a['geo_ratio']:.4f}, "
              f"R²={a['geo_r_squared']:.4f}")

        print(f"    Concentration (terms for X% of 1-norm):")
        for pct, n_needed in a['concentration'].items():
            print(f"      {pct:.0%}: {n_needed}/{a['n_terms']} terms")

    return all_analyses


def experiment_bond_stretch():
    """How does coefficient structure change along a potential energy surface?"""
    print("\n" + "=" * 76)
    print("EXPERIMENT 2: Structure along potential energy surface")
    print("=" * 76)

    # H2 bond stretch
    print(f"\n  H2 bond stretching:")
    print(f"  {'r':>6s}  {'#terms':>6s}  {'exact_distinct':>14s}  "
          f"{'clust_1%':>8s}  {'clust_5%':>8s}  {'clust_10%':>9s}  "
          f"{'geo_R2':>7s}  {'E_FCI':>10s}")
    print(f"  {'-'*80}")

    h2_data = []
    for r in np.arange(0.4, 3.01, 0.2):
        try:
            mol = h2(r)
            a = analyze_molecular_coeffs(mol)
            h2_data.append((r, mol, a))
            print(f"  {r:6.2f}  {a['n_terms']:6d}  "
                  f"{a['distinct_at_tol'][1e-10]:14d}  "
                  f"{a['clusters_at_tol'][0.01]:8d}  "
                  f"{a['clusters_at_tol'][0.05]:8d}  "
                  f"{a['clusters_at_tol'][0.10]:9d}  "
                  f"{a['geo_r_squared']:7.3f}  "
                  f"{mol['fci_energy']:10.5f}")
        except Exception as e:
            print(f"  {r:6.2f}  FAILED: {e}")

    # LiH bond stretch
    print(f"\n  LiH bond stretching:")
    print(f"  {'r':>6s}  {'#terms':>6s}  {'exact_distinct':>14s}  "
          f"{'clust_1%':>8s}  {'clust_5%':>8s}  {'clust_10%':>9s}  "
          f"{'geo_R2':>7s}")
    print(f"  {'-'*70}")

    for r in np.arange(1.0, 3.01, 0.4):
        try:
            mol = lih(r)
            a = analyze_molecular_coeffs(mol)
            print(f"  {r:6.2f}  {a['n_terms']:6d}  "
                  f"{a['distinct_at_tol'][1e-10]:14d}  "
                  f"{a['clusters_at_tol'][0.01]:8d}  "
                  f"{a['clusters_at_tol'][0.05]:8d}  "
                  f"{a['clusters_at_tol'][0.10]:9d}  "
                  f"{a['geo_r_squared']:7.3f}")
        except Exception as e:
            print(f"  {r:6.2f}  FAILED: {e}")

    return h2_data


def experiment_basis_effect():
    """How does basis set choice affect coefficient structure?"""
    print("\n" + "=" * 76)
    print("EXPERIMENT 3: Effect of basis set on coefficient structure")
    print("=" * 76)

    for basis in ['sto-3g', '6-31g']:
        try:
            mol = build_molecule(f'H2 ({basis})',
                                  [('H', (0,0,0)), ('H', (0,0,0.74))],
                                  basis=basis)
            a = analyze_molecular_coeffs(mol)
            print(f"\n  H2 with {basis}:")
            print(f"    Qubits: {a['n_qubits']}, Terms: {a['n_terms']}")
            print(f"    Exact distinct: {a['distinct_at_tol'][1e-10]}")
            print(f"    Clusters at 5%: {a['clusters_at_tol'][0.05]}")
            print(f"    Clusters at 10%: {a['clusters_at_tol'][0.10]}")
        except Exception as e:
            print(f"\n  H2 with {basis}: FAILED ({e})")

    for basis in ['sto-3g', '6-31g']:
        try:
            mol = build_molecule(f'LiH ({basis})',
                                  [('Li', (0,0,0)), ('H', (0,0,1.6))],
                                  basis=basis)
            a = analyze_molecular_coeffs(mol)
            print(f"\n  LiH with {basis}:")
            print(f"    Qubits: {a['n_qubits']}, Terms: {a['n_terms']}")
            print(f"    Exact distinct: {a['distinct_at_tol'][1e-10]}")
            print(f"    Clusters at 5%: {a['clusters_at_tol'][0.05]}")
            print(f"    Clusters at 10%: {a['clusters_at_tol'][0.10]}")
        except Exception as e:
            print(f"\n  LiH with {basis}: FAILED ({e})")


def plot_coefficient_profiles(all_analyses):
    """Visualize sorted coefficient profiles for molecules."""
    n = len(all_analyses)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, (mol_data, a) in enumerate(all_analyses):
        ax = axes[i]
        cs = a['coeffs_sorted']
        cs_nz = cs[cs > 1e-12]
        ax.bar(range(len(cs_nz)), cs_nz, width=1.0,
               color='steelblue', alpha=0.8)
        ax.set_title(f"{mol_data['name']}\n"
                     f"{a['n_qubits']}q, {len(cs_nz)} terms, "
                     f"{a['distinct_at_tol'][1e-6]} distinct",
                     fontsize=9)
        ax.set_xlabel('Term index (sorted)', fontsize=8)
        ax.set_ylabel('|coefficient|', fontsize=8)
        ax.tick_params(labelsize=7)

        # Mark cluster boundaries at 5% relative tolerance
        if len(cs_nz) > 1:
            for j in range(1, len(cs_nz)):
                if abs(cs_nz[j] - cs_nz[j-1]) / (cs_nz[j-1] + 1e-15) > 0.05:
                    ax.axvline(j - 0.5, color='red', alpha=0.5, linewidth=0.8,
                              linestyle='--')

    for i in range(n, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig('./figs/molecular_coefficient_profiles.pdf',
                bbox_inches='tight')
    plt.close()
    print("\n  Plot saved: molecular_coefficient_profiles.pdf")


# ============================================================
# 4. Main
# ============================================================
if __name__ == "__main__":
    all_analyses = experiment_molecules()
    h2_data = experiment_bond_stretch()
    experiment_basis_effect()
    plot_coefficient_profiles(all_analyses)

    # Summary
    print("\n" + "=" * 76)
    print("SUMMARY FOR PROPOSAL FEASIBILITY")
    print("=" * 76)
    for mol_data, a in all_analyses:
        c5 = a['clusters_at_tol'][0.05]
        c10 = a['clusters_at_tol'][0.10]
        nd = a['distinct_at_tol'][1e-10]
        feasible = "YES" if c10 <= 8 else "MARGINAL" if c10 <= 15 else "NO"
        print(f"  {mol_data['name']:<20s}  {a['n_qubits']:2d}q  "
              f"terms={a['n_terms']:4d}  "
              f"exact_distinct={nd:3d}  "
              f"clusters@5%={c5:3d}  "
              f"clusters@10%={c10:3d}  "
              f"LCU feasible: {feasible}")
