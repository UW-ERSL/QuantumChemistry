"""mosaiq_mps_table.py
=====================
Phase I MPS-PREP benchmark — analog of Fig. 1 / Table 1 in the proposal,
but using a right-canonical MPS encoding (Schon cascade) for PREP rather
than SPARSE+r*GEOMETRIC. THC factorization is shared with `mosaiq_prelim`
so the alpha vector v = sqrt(|alpha|/lambda) is identical to the one used
in the proposal's PyEncode benchmark.

Pipeline per molecule:
  1. mo_integrals -> RHF + (h1, eri) in MO basis
  2. thc_als(eri, M=40) -> (chi, Z) factorization, ALS-LBFGS
  3. prep_magnitudes(chi, Z, h1) -> sorted |alpha|, m = ceil(log2(N))
  4. v = sqrt(|alpha| / lambda) zero-padded to 2^m
  5. MPS-PREP at chi_bond in {2, 4, 8, 16, 32}:
        right-canonical SVD sweep (truncate to chi_bond)
        -> per-site Schon unitary via deterministic SVD-null-space completion
        -> Qiskit circuit with n_bond = ceil(log2(chi_bond)) bond ancillas
        -> transpile to {cx, u} at optimization_level=3
  6. Headline row = smallest chi_bond achieving F >= F_target (default 0.999)
  7. Naive baseline = Qiskit StatePreparation transpiled identically
        r_CX = naive_CX / mps_CX, r_D = naive_depth / mps_depth

Columns reported (matching the proposal's table):
   Mol | m | lambda | F | r_CX | r_D
plus diagnostic columns: chi*, MPS CX, MPS depth, naive CX, naive depth,
THC rel-err, ancilla qubit count.

References:
- Schon et al., PRL 95, 110503 (2005)        -- sequential MPS prep
- Ran, PRA 101, 032310 (2020)                -- right-canonical / cascade
- Lee et al., PRX Quantum 2, 030305 (2021)   -- THC for chemistry
- Shende-Bullock-Markov, IEEE TCAD 25 (2006) -- StatePreparation baseline

Usage:
    python mosaiq_mps_table.py                 # all 4 molecules, F>=0.999
    python mosaiq_mps_table.py --F 0.99        # match Fig 1 fidelity bar
    python mosaiq_mps_table.py --M 40 --latex  # LaTeX drop-in
    python mosaiq_mps_table.py --molecules H2O LiH
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation, UnitaryGate
from qiskit.quantum_info import Statevector

from mosaiq_THC import MOLECULES, mo_integrals, thc_als, prep_magnitudes


# =================================================================
# MPS pipeline (final fixed version: deterministic SVD-null completion)
# =================================================================
def vector_to_mps_right(v, m, chi_max):
    """Right-canonical MPS via right-to-left SVD sweep, bond truncated to chi_max."""
    psi = v.reshape(-1, 1)
    tensors = [None] * m
    chi_right = 1
    trunc_err = 0.0
    for j in range(m - 1, 0, -1):
        rows = psi.shape[0]
        psi = psi.reshape(rows // 2, 2, chi_right).reshape(rows // 2, 2 * chi_right)
        U, s, Vt = np.linalg.svd(psi, full_matrices=False)
        chi_new = min(chi_max, len(s))
        trunc_err += float(np.sum(s[chi_new:] ** 2))
        U, s, Vt = U[:, :chi_new], s[:chi_new], Vt[:chi_new, :]
        tensors[j] = Vt.reshape(chi_new, 2, chi_right)
        psi = U * s[None, :]
        chi_right = chi_new
    tensors[0] = psi.reshape(1, 2, chi_right)
    return tensors, trunc_err


def pad_tensors(tensors, chi_max):
    out = []
    for A in tensors:
        chi_l, _, chi_r = A.shape
        Apad = np.zeros((chi_max, 2, chi_max), dtype=A.dtype)
        Apad[:chi_l, :, :chi_r] = A
        out.append(Apad)
    return out


def tensor_to_unitary(A_padded):
    """Deterministic unitary completion: data columns preserved verbatim,
    fill columns drawn from range(V)^perp via SVD's trailing left singular vectors.
    """
    chi = A_padded.shape[0]
    d = 2 * chi
    V = np.empty((d, chi), dtype=A_padded.dtype)
    V[:chi, :] = A_padded[:, 0, :].T
    V[chi:, :] = A_padded[:, 1, :].T
    nonzero = np.linalg.norm(V, axis=0) > 1e-12
    n_nz = int(nonzero.sum())
    U_svd, _, _ = np.linalg.svd(V, full_matrices=True)
    perp = U_svd[:, n_nz:]
    Q = np.empty((d, d), dtype=V.dtype)
    p = 0
    for k in range(chi):
        if nonzero[k]:
            Q[:, k] = V[:, k]
        else:
            Q[:, k] = perp[:, p]; p += 1
    Q[:, chi:] = perp[:, p:p + chi]
    return Q


def mps_to_unitaries(tensors_padded):
    out = []
    for j, A in enumerate(tensors_padded):
        if j == 0:
            n = np.linalg.norm(A)
            if n > 1e-15:
                A = A / n
        U = tensor_to_unitary(A)
        d = U.shape[0]
        err = np.linalg.norm(U.conj().T @ U - np.eye(d))
        assert err < 1e-8, f"site {j} not unitary: {err}"
        out.append(U)
    return out


def build_mps_circuit(unitaries, m, chi_max):
    n_bond = max(1, int(np.ceil(np.log2(chi_max))))
    qc = QuantumCircuit(n_bond + m)
    bond = list(range(n_bond))
    for j, U in enumerate(unitaries):
        qc.append(UnitaryGate(U, label=f'U_{j}'), bond + [n_bond + (m - 1 - j)])
    return qc, n_bond


def prepared_state(qc, n_bond, m):
    sv = Statevector(qc).data.reshape(2**m, 2**n_bond)
    sv_phys = sv[:, 0]
    p = float(np.linalg.norm(sv_phys) ** 2)
    if p > 0:
        sv_phys = sv_phys / np.linalg.norm(sv_phys)
    return sv_phys, p


# =================================================================
# Per-molecule evaluation
# =================================================================
@dataclass
class Row:
    name: str
    n_orb: int
    M_thc: int
    N: int
    m: int
    lam: float
    thc_relerr: float
    chi_star: int
    F: float
    cx: int
    depth: int
    naive_cx: int
    naive_depth: int
    n_bond: int
    r_cx: float
    r_d: float
    sweep: list  # full chi sweep diagnostics


def alpha_to_v(alpha):
    """Pad sorted |alpha| to 2^m and return v = sqrt(|alpha|/lambda)."""
    a = np.sort(np.abs(alpha))[::-1]
    N = len(a)
    m = max(1, int(np.ceil(np.log2(N))))
    a_use = np.zeros(2 ** m)
    a_use[:N] = a
    lam = float(np.sum(a_use))
    v = np.sqrt(a_use / lam)
    return v, lam, m, N


def evaluate_molecule(name, spec, M_thc, F_target,
                      chi_list=(2, 4, 8, 16, 32), verbose=False):
    t0 = time.time()
    _, _, h1, eri, n_orb = mo_integrals(spec["atom"], spec["basis"])
    chi_thc, Z_thc, _, relerr = thc_als(eri, M_thc, verbose=verbose)
    alpha = prep_magnitudes(chi_thc, Z_thc, h1)
    v, lam, m, N = alpha_to_v(alpha)

    qc_qk = QuantumCircuit(m); qc_qk.append(StatePreparation(v), range(m))
    qc_qk_tr = transpile(qc_qk, basis_gates=['cx', 'u'], optimization_level=3)
    naive_cx = qc_qk_tr.count_ops().get('cx', 0)
    naive_d = qc_qk_tr.depth()

    sweep = []
    headline = None
    for chi in chi_list:
        if chi >= 2 ** m:
            break
        tensors, trunc = vector_to_mps_right(v, m, chi)
        tp = pad_tensors(tensors, chi)
        unitaries = mps_to_unitaries(tp)
        qc, n_bond = build_mps_circuit(unitaries, m, chi)
        sv_phys, p_succ = prepared_state(qc, n_bond, m)
        F = float(np.abs(np.vdot(v, sv_phys)) ** 2)
        qc_tr = transpile(qc, basis_gates=['cx', 'u'], optimization_level=3)
        cx = qc_tr.count_ops().get('cx', 0)
        dep = qc_tr.depth()
        sweep.append(dict(chi=chi, F=F, cx=cx, depth=dep, p=p_succ,
                          n_bond=n_bond, trunc=trunc))
        if headline is None and F >= F_target:
            headline = sweep[-1]
    if headline is None and sweep:
        headline = max(sweep, key=lambda r: r['F'])

    r_cx = naive_cx / headline['cx'] if headline['cx'] > 0 else float('nan')
    r_d  = naive_d  / headline['depth'] if headline['depth'] > 0 else float('nan')

    print(f"  [{name}] n={n_orb} M_THC={M_thc} N={N} m={m} lambda={lam:.2f} "
          f"THC rel-err={relerr:.2e} chi*={headline['chi']} F={headline['F']:.4f} "
          f"CX={headline['cx']} (naive {naive_cx}) "
          f"r_CX={r_cx:.2f}x r_D={r_d:.2f}x  ({time.time()-t0:.1f}s)")

    return Row(name=name, n_orb=n_orb, M_thc=M_thc, N=N, m=m, lam=lam,
               thc_relerr=relerr,
               chi_star=headline['chi'], F=headline['F'],
               cx=headline['cx'], depth=headline['depth'],
               naive_cx=naive_cx, naive_depth=naive_d,
               n_bond=headline['n_bond'],
               r_cx=r_cx, r_d=r_d, sweep=sweep)


# =================================================================
# Output
# =================================================================
def ascii_table(rows):
    print("\n" + "=" * 92)
    print("MPS-PREP Phase I benchmark (analog of proposal Fig 1, Right):")
    print("=" * 92)
    print(f"{'Mol':6} {'m':>3} {'lambda':>8} {'F':>8} {'r_CX':>8} {'r_D':>8}  | "
          f"{'chi*':>4} {'n_bond':>6} {'CX':>6} {'depth':>6}  "
          f"{'naive_CX':>8} {'naive_D':>8}  {'THC err':>9}")
    print("-" * 92)
    for r in rows:
        print(f"{r.name:6} {r.m:>3} {r.lam:>8.2f} {r.F:>8.4f} "
              f"{r.r_cx:>6.2f}x  {r.r_d:>6.2f}x  | "
              f"{r.chi_star:>4} {r.n_bond:>6} {r.cx:>6} {r.depth:>6}  "
              f"{r.naive_cx:>8} {r.naive_depth:>8}  {r.thc_relerr:>9.2e}")
    print("=" * 92)


def latex_table(rows, F_target):
    disp = {"H4": r"H$_4$", "LiH": "LiH",
            "BeH2": r"BeH$_2$", "H2O": r"H$_2$O"}
    print("\n% --- LaTeX drop-in: MPS-PREP analog of Fig 1 (Right) ---")
    print(r"\begin{tabular}{@{}lrrrrr@{}}")
    print(r"\toprule")
    print(r"Mol & $m$ & $\lambda$ & $\mathcal F$ & $r_{\text{CX}}$ & $r_{\text{D}}$ \\")
    print(r"\midrule")
    for r in rows:
        print(f"{disp.get(r.name, r.name):<8} & {r.m} & {r.lam:.1f} & "
              f"{r.F:.4f} & {r.r_cx:.2f}$\\times$ & {r.r_d:.2f}$\\times$ \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def chi_sweep_table(rows):
    print("\nFull bond-dimension sweep (per molecule):")
    print("-" * 92)
    for r in rows:
        print(f"\n{r.name}:  m={r.m}  lambda={r.lam:.2f}  "
              f"naive: {r.naive_cx} CX / depth {r.naive_depth}")
        print(f"  {'chi':>4} {'F':>10} {'1-F':>10} {'CX':>6} {'depth':>6} "
              f"{'r_CX':>7} {'r_D':>7} {'p':>10}")
        for s in r.sweep:
            r_cx = r.naive_cx / s['cx'] if s['cx'] > 0 else float('nan')
            r_d  = r.naive_depth  / s['depth'] if s['depth'] > 0 else float('nan')
            print(f"  {s['chi']:>4} {s['F']:>10.6f} {1-s['F']:>10.3e} "
                  f"{s['cx']:>6} {s['depth']:>6} "
                  f"{r_cx:>6.2f}x {r_d:>6.2f}x {s['p']:>10.7f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecules", nargs="+",
                    default=list(MOLECULES.keys()))
    ap.add_argument("--M", type=int, default=40,
                    help="THC rank (default 40, matching proposal).")
    ap.add_argument("--F", type=float, default=0.999,
                    help="Target circuit fidelity for chi* (default 0.999).")
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--full-sweep", action="store_true",
                    help="Print the full chi sweep table.")
    ap.add_argument("--verbose-thc", action="store_true")
    args = ap.parse_args()

    rows = []
    for name in args.molecules:
        if name not in MOLECULES:
            print(f"Unknown molecule: {name}"); continue
        try:
            rows.append(evaluate_molecule(name, MOLECULES[name],
                                          args.M, args.F,
                                          verbose=args.verbose_thc))
        except Exception as e:
            print(f"  [{name}] ERROR: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()

    ascii_table(rows)
    if args.full_sweep:
        chi_sweep_table(rows)
    if args.latex:
        latex_table(rows, args.F)


if __name__ == "__main__":
    main()