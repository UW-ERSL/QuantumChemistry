"""mosaiq_sparse_mps.py
=======================
Hybrid SPARSE(K) + MPS(chi) PREP, K = 2^k bit-aligned.

Layout (m physical qubits, n_bond MPS bond qubits, 1 dispatch ancilla c):
    qubits 0..n_bond-1            : MPS bond ancillas (start/end |0>)
    qubits n_bond..n_bond+m-1     : physical register (LSB at n_bond)
    qubit  n_bond+m               : dispatch ancilla c (start/end |0>)

The vector v of length 2^m is split:
    v_head[i] = v[i] for i in [0, K),   norm w_head
    v_tail[i] = v[i] for i in [K, 2^m), norm w_tail
With K = 2^k bit-aligned, head and tail occupy disjoint computational-basis
subspaces of the m-qubit register: head <=> top (m-k) qubits all zero.

Circuit:
    1. Ry(theta) on c   :  w_head |0>_c + w_tail |1>_c,  theta = 2 atan2(w_tail, w_head).
    2. Controlled-on-c=0 SPARSE prep loading v_head/w_head onto the bottom k qubits.
       (Uses Qiskit StatePreparation, controlled with ctrl_state=0.)
    3. Controlled-on-c=1 MPS cascade (right-canonical, deterministic completion)
       loading v_tail/w_tail onto the m-qubit register + bond ancillas.
    4. Uncompute c using the OR of the top (m-k) qubits:
           In head branch top is all-zero  and c was 0  -> stays 0.
           In tail branch top is not-all-zero and c was 1 -> flipped to 0.
       Net: c is decoupled and returned to |0>, p_succ = 1 deterministically.

The MPS in step 3 is built on v_tail / w_tail (with the head positions zeroed
before normalization) so the cascade only has to represent the tail, which
typically has lower entanglement entropy than the full vector.

Caveat: each MPS cascade gate is a generic (n_bond+1)-qubit unitary. Adding
the c-control turns it into an (n_bond+2)-qubit unitary, whose Qiskit
decomposition uses several CX per gate. Whether the SPARSE head's variance
reduction lets MPS chi shrink enough to offset this control overhead is the
empirical question this driver answers.

Usage:
    python mosaiq_sparse_mps.py                       # all 4 molecules
    python mosaiq_sparse_mps.py --F 0.999 --latex
    python mosaiq_sparse_mps.py --K-list 4 8 16
    python mosaiq_sparse_mps.py --chi-list 2 4 8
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
from mosaiq_mps_table import (
    vector_to_mps_right, pad_tensors, mps_to_unitaries, alpha_to_v,
)


# =============================================================
# SPARSE(K) + MPS(chi) circuit
# =============================================================
def build_sparse_mps_circuit(v, K, chi_max):
    """Build SPARSE(K=2^k) + MPS(chi_max) PREP circuit on m physical qubits.

    Returns (qc, n_bond, n_disp, info_dict) where info_dict has fitted
    parameters for diagnostics.
    """
    N = len(v)
    m = int(round(np.log2(N)))
    assert 2**m == N, f"len(v)={N} not power of 2"
    if K <= 0:
        # Pure MPS, no SPARSE block.
        return _build_mps_only(v, m, chi_max)
    k = int(round(np.log2(K)))
    assert 2**k == K, f"K={K} not power of 2"
    assert 0 < k < m, f"need 0 < k < m, got k={k}, m={m}"

    v_head = v[:K].copy()
    v_tail = v.copy(); v_tail[:K] = 0.0
    w_head = float(np.linalg.norm(v_head))
    w_tail = float(np.linalg.norm(v_tail))

    if w_head < 1e-15:
        return _build_mps_only(v, m, chi_max)
    if w_tail < 1e-15:
        return _build_sparse_only(v_head / w_head, m, k)

    v_head_n = v_head / w_head
    v_tail_n = v_tail / w_tail

    # MPS on the tail
    tensors, trunc = vector_to_mps_right(v_tail_n, m, chi_max)
    tp = pad_tensors(tensors, chi_max)
    unitaries = mps_to_unitaries(tp)

    n_bond = max(1, int(np.ceil(np.log2(chi_max))))
    n_disp = 1
    n_total = n_bond + m + n_disp
    qc = QuantumCircuit(n_total)

    bond = list(range(n_bond))
    phys = [n_bond + i for i in range(m)]   # phys[0]=LSB, phys[m-1]=MSB
    bot  = phys[:k]                          # bottom k qubits (LSBs of m)
    top  = phys[k:]                          # top (m-k) qubits (MSBs of m)
    c    = n_bond + m

    # 1. Dispatch rotation
    theta = 2.0 * np.arctan2(w_tail, w_head)
    qc.ry(theta, c)

    # 2. Controlled-on-c=0 SPARSE on bottom k qubits.
    sp_head = StatePreparation(v_head_n)
    qc.append(sp_head.control(num_ctrl_qubits=1, ctrl_state=0),
              [c] + bot)

    # 3. Controlled-on-c=1 MPS cascade.
    for j, U in enumerate(unitaries):
        ugate = UnitaryGate(U, label=f'U_{j}').control(num_ctrl_qubits=1)
        target = bond + [phys[m - 1 - j]]
        qc.append(ugate, [c] + target)

    # 4. Uncompute c via OR of top bits.
    #    Goal: head (c=0, top=0) -> c=0; tail (c=1, top!=0) -> c=0.
    #    Apply X(c) flipping head:1, tail:0.
    #    Then MCX with all-zero control on top (= X-wrapped MCX) targeting c
    #      flips iff top all zero.  Head: top=0 so flip -> c=0.
    #                                Tail: top!=0 so no flip -> c=0.
    qc.x(c)
    qc.x(top)
    qc.mcx(top, c)
    qc.x(top)

    info = dict(K=K, chi=chi_max, w_head=w_head, w_tail=w_tail,
                trunc_tail=trunc, k=k, m=m, n_bond=n_bond, n_disp=n_disp)
    return qc, n_bond, n_disp, info


def _build_mps_only(v, m, chi_max):
    tensors, trunc = vector_to_mps_right(v, m, chi_max)
    tp = pad_tensors(tensors, chi_max)
    unitaries = mps_to_unitaries(tp)
    n_bond = max(1, int(np.ceil(np.log2(chi_max))))
    qc = QuantumCircuit(n_bond + m)
    bond = list(range(n_bond))
    for j, U in enumerate(unitaries):
        qc.append(UnitaryGate(U, label=f'U_{j}'),
                  bond + [n_bond + (m - 1 - j)])
    info = dict(K=0, chi=chi_max, w_head=0.0, w_tail=1.0,
                trunc_tail=trunc, k=0, m=m, n_bond=n_bond, n_disp=0)
    return qc, n_bond, 0, info


def _build_sparse_only(v_head_n, m, k):
    qc = QuantumCircuit(m)
    sp = StatePreparation(v_head_n)
    qc.append(sp, list(range(k)))
    info = dict(K=2**k, chi=0, w_head=1.0, w_tail=0.0,
                trunc_tail=0.0, k=k, m=m, n_bond=0, n_disp=0)
    return qc, 0, 0, info


# =============================================================
# Verify: extract physical state and check fidelity / p_succ
# =============================================================
def evaluate_sparse_mps(v, K, chi_max):
    qc, n_bond, n_disp, info = build_sparse_mps_circuit(v, K, chi_max)
    m = int(round(np.log2(len(v))))

    sv = Statevector(qc).data
    # Layout: |c>|phys>|bond>  in big-endian Qiskit ordering means
    # integer = c * 2^(n_bond+m) + phys * 2^n_bond + bond.
    # We project onto bond=0 and c=0 (the success branch).
    n_total = n_bond + m + n_disp
    sv = sv.reshape(2**(n_disp), 2**m, 2**n_bond)  # [c, phys, bond]
    sv_phys = sv[0, :, 0] if n_disp else sv[0, :, 0] if False else None
    if n_disp == 1:
        # sv shape was (2, 2^m, 2^n_bond). c=0 slice is sv[0, :, 0].
        sv_phys = sv[0, :, 0]
        # also compute leakage to c=1, bond!=0 for diagnostics
        p_c0_b0 = float(np.linalg.norm(sv[0, :, 0])**2)
        p_c1    = float(np.linalg.norm(sv[1, :, :])**2)
    elif n_bond > 0:
        sv = sv.reshape(2**m, 2**n_bond)
        sv_phys = sv[:, 0]
        p_c0_b0 = float(np.linalg.norm(sv_phys)**2)
        p_c1    = 0.0
    else:
        sv_phys = sv.ravel()
        p_c0_b0 = float(np.linalg.norm(sv_phys)**2)
        p_c1    = 0.0

    # Renormalize for fidelity computation
    norm = np.linalg.norm(sv_phys)
    if norm > 0:
        sv_phys_normed = sv_phys / norm
    else:
        sv_phys_normed = sv_phys

    F = float(np.abs(np.vdot(v, sv_phys_normed))**2)
    p_succ = p_c0_b0   # probability of measuring c=0 AND bond=0
    return qc, F, p_succ, p_c1, info


# =============================================================
# Per-molecule sweep over (K, chi)
# =============================================================
@dataclass
class HybridRow:
    name: str
    m: int
    lam: float
    K_star: int
    chi_star: int
    F: float
    cx: int
    depth: int
    naive_cx: int
    naive_d: int
    n_bond: int
    n_disp: int
    r_cx: float
    r_d: float
    p_succ: float
    sweep: list


def evaluate_molecule_hybrid(name, spec, M_thc, F_target,
                             K_list=(4, 8, 16, 32),
                             chi_list=(2, 4, 8),
                             include_mps_only=True,
                             verbose=False):
    t0 = time.time()
    _, _, h1, eri, n_orb = mo_integrals(spec["atom"], spec["basis"])
    chi_thc, Z_thc, _, relerr = thc_als(eri, M_thc, verbose=verbose)
    alpha = prep_magnitudes(chi_thc, Z_thc, h1)
    v, lam, m, N = alpha_to_v(alpha)

    # Naive baseline
    qc_qk = QuantumCircuit(m); qc_qk.append(StatePreparation(v), range(m))
    qc_qk_tr = transpile(qc_qk, basis_gates=['cx', 'u'], optimization_level=3)
    naive_cx = qc_qk_tr.count_ops().get('cx', 0)
    naive_d  = qc_qk_tr.depth()

    # Sweep
    sweep = []
    cfgs = []
    if include_mps_only:
        cfgs += [('MPS', 0, chi) for chi in chi_list if chi < 2**m]
    cfgs += [('S+M', K, chi) for K in K_list for chi in chi_list
             if K < 2**m and chi < 2**m]

    for tag, K, chi in cfgs:
        try:
            qc, F, p_succ, p_leak, info = evaluate_sparse_mps(v, K, chi)
            qc_tr = transpile(qc, basis_gates=['cx', 'u'], optimization_level=3)
            cx = qc_tr.count_ops().get('cx', 0)
            d  = qc_tr.depth()
            sweep.append(dict(tag=tag, K=K, chi=chi, F=F, p=p_succ,
                              cx=cx, depth=d,
                              n_bond=info['n_bond'], n_disp=info['n_disp']))
        except Exception as e:
            sweep.append(dict(tag=tag, K=K, chi=chi, error=str(e)))

    # Headline: smallest CX among rows hitting F >= F_target
    valid = [r for r in sweep if 'error' not in r and r['F'] >= F_target]
    if valid:
        headline = min(valid, key=lambda r: r['cx'])
    else:
        ok = [r for r in sweep if 'error' not in r]
        headline = max(ok, key=lambda r: r['F']) if ok else None

    if headline is None:
        print(f"  [{name}] no valid configuration")
        return None

    r_cx = naive_cx / headline['cx'] if headline['cx'] > 0 else float('nan')
    r_d  = naive_d  / headline['depth'] if headline['depth'] > 0 else float('nan')

    print(f"  [{name}] m={m} lambda={lam:.2f} naive=(CX={naive_cx},d={naive_d}) "
          f"BEST: K={headline['K']} chi={headline['chi']} "
          f"F={headline['F']:.4f} CX={headline['cx']} d={headline['depth']} "
          f"r_CX={r_cx:.2f}x r_D={r_d:.2f}x p={headline['p']:.6f} "
          f"({time.time()-t0:.1f}s)")

    return HybridRow(name=name, m=m, lam=lam,
                     K_star=headline['K'], chi_star=headline['chi'],
                     F=headline['F'], cx=headline['cx'], depth=headline['depth'],
                     naive_cx=naive_cx, naive_d=naive_d,
                     n_bond=headline['n_bond'], n_disp=headline['n_disp'],
                     r_cx=r_cx, r_d=r_d, p_succ=headline['p'], sweep=sweep)


# =============================================================
# Output
# =============================================================
def ascii_table(rows):
    print("\n" + "=" * 110)
    print("SPARSE(K) + MPS(chi) PREP — best (K, chi) per molecule at F >= target:")
    print("=" * 110)
    print(f"{'Mol':6} {'m':>3} {'lambda':>8} {'K*':>4} {'chi*':>5} "
          f"{'F':>8} {'r_CX':>8} {'r_D':>8} {'p':>10}  | "
          f"{'CX':>5} {'depth':>5}  {'naive_CX':>8} {'naive_D':>8}")
    print("-" * 110)
    for r in rows:
        print(f"{r.name:6} {r.m:>3} {r.lam:>8.2f} {r.K_star:>4} {r.chi_star:>5} "
              f"{r.F:>8.4f} {r.r_cx:>6.2f}x  {r.r_d:>6.2f}x  {r.p_succ:>10.6f}  | "
              f"{r.cx:>5} {r.depth:>5}  {r.naive_cx:>8} {r.naive_d:>8}")
    print("=" * 110)


def sweep_table(rows):
    print("\nFull (K, chi) sweep per molecule:")
    print("-" * 110)
    for r in rows:
        print(f"\n{r.name}  (naive: {r.naive_cx} CX, depth {r.naive_d})")
        print(f"  {'tag':>4} {'K':>4} {'chi':>4} {'F':>10} {'1-F':>10} "
              f"{'CX':>6} {'depth':>6} {'r_CX':>7} {'r_D':>7} {'p':>10}")
        for s in r.sweep:
            if 'error' in s:
                print(f"  {s['tag']:>4} {s['K']:>4} {s['chi']:>4} "
                      f"ERROR: {s['error'][:70]}")
                continue
            r_cx = r.naive_cx / s['cx'] if s['cx'] > 0 else float('nan')
            r_d  = r.naive_d  / s['depth'] if s['depth'] > 0 else float('nan')
            print(f"  {s['tag']:>4} {s['K']:>4} {s['chi']:>4} "
                  f"{s['F']:>10.6f} {1 - s['F']:>10.3e} "
                  f"{s['cx']:>6} {s['depth']:>6} "
                  f"{r_cx:>6.2f}x {r_d:>6.2f}x {s['p']:>10.6f}")


def latex_table(rows):
    disp = {"H4": r"H$_4$", "LiH": "LiH",
            "BeH2": r"BeH$_2$", "H2O": r"H$_2$O"}
    print("\n% --- LaTeX: SPARSE+MPS analog of Fig 1 (Right) ---")
    print(r"\begin{tabular}{@{}lrrrrrr@{}}")
    print(r"\toprule")
    print(r"Mol & $m$ & $\lambda$ & $\mathcal F$ & "
          r"$r_{\text{CX}}$ & $r_{\text{D}}$ & $(K^\star,\chi^\star)$ \\")
    print(r"\midrule")
    for r in rows:
        Kc = "MPS only" if r.K_star == 0 else f"$({r.K_star},{r.chi_star})$"
        print(f"{disp.get(r.name, r.name):<8} & {r.m} & {r.lam:.1f} & "
              f"{r.F:.4f} & {r.r_cx:.2f}$\\times$ & {r.r_d:.2f}$\\times$ & "
              f"{Kc} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecules", nargs="+", default=list(MOLECULES.keys()))
    ap.add_argument("--M", type=int, default=40, help="THC rank")
    ap.add_argument("--F", type=float, default=0.999)
    ap.add_argument("--K-list",   nargs="+", type=int, default=[4, 8, 16, 32])
    ap.add_argument("--chi-list", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--full-sweep", action="store_true")
    ap.add_argument("--latex", action="store_true")
    args = ap.parse_args()

    rows = []
    for name in args.molecules:
        if name not in MOLECULES:
            print(f"Unknown: {name}"); continue
        try:
            r = evaluate_molecule_hybrid(name, MOLECULES[name],
                                         args.M, args.F,
                                         K_list=tuple(args.K_list),
                                         chi_list=tuple(args.chi_list))
            if r: rows.append(r)
        except Exception as e:
            print(f"  [{name}] ERROR: {type(e).__name__}: {e}")
            import traceback; traceback.print_exc()

    ascii_table(rows)
    if args.full_sweep:
        sweep_table(rows)
    if args.latex:
        latex_table(rows)


if __name__ == "__main__":
    main()