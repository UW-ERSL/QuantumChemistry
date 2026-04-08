"""
mol_utils.py
=============
Shared utilities for molecular Hamiltonian generation.
Used by molecular_prep_landscape.py and molecular_lcu_decomposition.py.
"""

import numpy as np
from openfermion.chem import MolecularData
from openfermionpyscf import run_pyscf
from openfermion.transforms import jordan_wigner


def build_molecule(name, geometry, basis='sto-3g', multiplicity=1, charge=0):
    """
    Build a molecular Hamiltonian and return its Pauli decomposition.

    Returns a dict with sorted |alpha_j| coefficients, system metadata,
    and energies. Identity term is excluded from coefficients.
    """
    mol = MolecularData(geometry=geometry, basis=basis,
                        multiplicity=multiplicity, charge=charge)
    mol = run_pyscf(mol, run_scf=True, run_fci=True)
    qubit_ham = jordan_wigner(mol.get_molecular_hamiltonian())

    terms = []
    identity_coeff = 0.0
    for pauli_ops, coeff in qubit_ham.terms.items():
        if len(pauli_ops) == 0:
            identity_coeff = coeff.real
        else:
            terms.append((pauli_ops, coeff.real))

    coeffs_sorted = np.sort(np.abs([t[1] for t in terms]))[::-1]

    return {
        'name':         name,
        'n_qubits':     mol.n_qubits,
        'n_orbitals':   mol.n_orbitals,
        'n_electrons':  mol.n_electrons,
        'terms':        terms,
        'coeffs':       coeffs_sorted,   # sorted descending |alpha_j|
        'identity':     identity_coeff,
        'fci_energy':   mol.fci_energy,
        'hf_energy':    mol.hf_energy,
        'basis':        basis,
    }


# ------------------------------------------------------------------
# Convenience wrappers for the standard molecule set
# ------------------------------------------------------------------
def h2(bond_length=0.74, basis='sto-3g'):
    return build_molecule(
        f'H2 (r={bond_length})',
        [('H', (0, 0, 0)), ('H', (0, 0, bond_length))],
        basis=basis)

def lih(bond_length=1.6, basis='sto-3g'):
    return build_molecule(
        f'LiH (r={bond_length})',
        [('Li', (0, 0, 0)), ('H', (0, 0, bond_length))],
        basis=basis)

def beh2(bond_length=1.3, basis='sto-3g'):
    return build_molecule(
        f'BeH2 (r={bond_length})',
        [('Be', (0, 0,  0)),
         ('H',  (0, 0, -bond_length)),
         ('H',  (0, 0,  bond_length))],
        basis=basis)

def h2o(angle=104.5, oh_length=0.96, basis='sto-3g'):
    angle_rad = np.radians(angle)
    return build_molecule(
        'H2O',
        [('O', (0, 0, 0)),
         ('H', ( oh_length * np.sin(angle_rad/2), 0,
                 oh_length * np.cos(angle_rad/2))),
         ('H', (-oh_length * np.sin(angle_rad/2), 0,
                 oh_length * np.cos(angle_rad/2)))],
        basis=basis)

def h_chain(n_atoms, spacing=1.0, basis='sto-3g'):
    geom = [('H', (0, 0, i * spacing)) for i in range(n_atoms)]
    return build_molecule(f'H{n_atoms} chain (r={spacing})', geom, basis=basis)