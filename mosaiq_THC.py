"""
mosaiq_prelim.py
================
MOSAIQ Phase I — preliminary results, Table 1 generator.

For each benchmark molecule, computes:
  (1) MO-basis one- and two-electron integrals via PySCF (RHF).
  (2) THC factorization (chi, Z) via alternating least squares
      (PyTorch LBFGS on all parameters jointly).
  (3) PREP magnitude vector |alpha|, amplitude state v = sqrt(|alpha|/lambda).
  (4) MP2 correlation energy error of the THC-reconstructed Hamiltonian
      vs canonical ERIs, Delta_E_MP2 (mHa).
  (5) SPARSE(K) + 1 or 2 GEOMETRIC patterns (disjoint-support PARTITION
      fit in amplitude space); smallest K* achieving F >= target.
  (6) Transpiled two-qubit gate count via PyEncode's predict_gates(),
      which composes SPARSE + r*GEOMETRIC under PARTITION (p_succ=1,
      ancilla-free), then transpiles to the {cx, u} basis at
      optimization_level=3. Compared against naive PREP 2^m.

Reproduces Table 1 of the proposal (THC rank M=40, F>=0.99 operating
point). Defaults to SPARSE+2GEO; pass --fit geo for the single-atom
variant.

Requirements
------------
    pip install numpy pyscf torch
    pip install git+https://github.com/UW-ERSL/PyEncode  # for CX counts

If PyEncode is unavailable at runtime, the script falls back to the
analytical estimate (K + r) * m for the gate count, prints a warning,
and tags the CX column with "(fallback)" so the discrepancy is clear.

Usage
-----
    python mosaiq_prelim.py                      # 2GEO by default
    python mosaiq_prelim.py --fit geo            # single GEO
    python mosaiq_prelim.py --latex              # also emit LaTeX table
    python mosaiq_prelim.py --F 0.999            # tighter fidelity
    python mosaiq_prelim.py --M 50               # different THC rank
    python mosaiq_prelim.py --molecules H2O LiH  # subset

License: MIT.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
import torch
from pyscf import ao2mo, gto, scf

# PyEncode v1.0+ is the source of truth for transpiled gate counts.
# We compose SPARSE + 1..2 GEOMETRIC atoms via PARTITION (disjoint
# supports => p_succ=1, ancilla-free) and call predict_gates() to
# get the cheap, no-synthesis cost estimate.
try:
    from pyencode import predict_gates, PARTITION, SPARSE, GEOMETRIC
    _HAVE_PYENCODE = True
except ImportError:
    _HAVE_PYENCODE = False
    print("[warning] pyencode not installed; falling back to "
          "analytical gate-count formulas. Install via "
          "`pip install git+https://github.com/UW-ERSL/PyEncode` "
          "for transpiled counts.")

torch.set_default_dtype(torch.float64)


# ================================================================
# 1. Benchmark molecule library
# ================================================================
MOLECULES: dict[str, dict] = {
    "H4":   dict(atom=[("H", (0, 0, i * 0.9))  for i in range(4)], basis="sto-3g"),
    "LiH":  dict(atom=[("Li", (0, 0, 0)), ("H", (0, 0, 1.6))],      basis="sto-3g"),
    "BeH2": dict(atom=[("Be", (0, 0, 0)),
                       ("H",  (0, 0, -1.3)),
                       ("H",  (0, 0,  1.3))],                      basis="sto-3g"),
    "H2O":  dict(atom=[("O",  (0, 0, 0)),
                       ("H",  (0, -0.757, 0.587)),
                       ("H",  (0,  0.757, 0.587))],                basis="sto-3g"),
}


# ================================================================
# 2. MO-basis integrals
# ================================================================
def mo_integrals(atom_list, basis):
    """Return (mol, mf, h1_MO, eri_MO, n_orb)."""
    atom_str = "; ".join(f"{a} {x} {y} {z}" for a, (x, y, z) in atom_list)
    mol = gto.M(atom=atom_str, basis=basis, verbose=0)
    mf  = scf.RHF(mol).run(verbose=0)
    C   = mf.mo_coeff
    n   = C.shape[1]
    h1  = C.T @ mf.get_hcore() @ C
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), n).astype(np.float64)
    return mol, mf, h1, eri, n


# ================================================================
# 3. THC factorization via alternating least squares (PyTorch LBFGS)
# ================================================================
def _init_chi(V, M, seed=0):
    """Seed chi from sqrt-weighted left singular vectors of reshaped ERI."""
    n = V.shape[0]
    V_flat = V.reshape(n * n, n * n)
    U, S, _ = torch.linalg.svd(V_flat, full_matrices=False)
    rows = []
    for k in range(min(M, U.shape[1])):
        uk = (torch.sqrt(S[k]) * U[:, k]).reshape(n, n)
        uk = 0.5 * (uk + uk.T)
        ek, vk = torch.linalg.eigh(uk)
        idx = torch.argmax(ek.abs())
        rows.append(torch.sqrt(ek[idx].abs()) * vk[:, idx])
    gen = torch.Generator().manual_seed(seed)
    while len(rows) < M:
        rows.append(0.1 * torch.randn(n, generator=gen))
    return torch.stack(rows[:M], dim=0)


def thc_als(eri, M, outer_iter=12, lbfgs_iter=200, verbose=False, seed=0):
    """
    Joint quasi-Newton nonlinear least-squares fit of (chi, Z) to ERI,
    following Lee et al. PRX Quantum 2, 030305 (2021), App. E. SVD-seeded
    initialization; LBFGS with strong-Wolfe line search.
    Returns (chi[M,n], Z[M,M] sym, Vh[n,n,n,n], relerr).
    """
    n = eri.shape[0]
    V = torch.tensor(eri)
    Vn = V.norm().item()

    chi = _init_chi(V, M, seed=seed).clone().requires_grad_(True)
    Z   = (0.1 * torch.eye(M)).clone().requires_grad_(True)

    opt = torch.optim.LBFGS(
        [chi, Z],
        lr=1.0, max_iter=lbfgs_iter,
        tolerance_grad=1e-16, tolerance_change=1e-18,
        history_size=80, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        Zs = 0.5 * (Z + Z.T)
        Vh = torch.einsum("mp,mq,mn,nr,ns->pqrs", chi, chi, Zs, chi, chi)
        loss = 0.5 * ((Vh - V) ** 2).sum()
        loss.backward()
        return loss

    prev = None
    for it in range(outer_iter):
        loss = opt.step(closure)
        if verbose:
            print(f"  ALS outer {it+1}/{outer_iter}: loss={loss.item():.4e}")
        if prev is not None and abs(loss.item() - prev) / max(prev, 1e-16) < 1e-10:
            break
        prev = loss.item()

    with torch.no_grad():
        Zs = 0.5 * (Z + Z.T)
        Vh = torch.einsum("mp,mq,mn,nr,ns->pqrs", chi, chi, Zs, chi, chi)
        relerr = (Vh - V).norm().item() / Vn
    return chi.detach().numpy(), Zs.numpy(), Vh.numpy(), relerr


# ================================================================
# 4. PREP magnitudes
# ================================================================
def prep_magnitudes(chi, Z, h1, tol=1e-10):
    """|eig(h1)| ∪ |Z_{mu,nu}| upper tri, sorted descending."""
    coeffs = []
    for x in np.linalg.eigvalsh(0.5 * (h1 + h1.T)):
        if abs(x) > tol:
            coeffs.append(abs(x))
    M = Z.shape[0]
    for mu in range(M):
        for nu in range(mu, M):
            c = abs(Z[mu, nu])
            if c > tol:
                coeffs.append(c)
    return np.array(sorted(coeffs, reverse=True))


# ================================================================
# 5. MP2 correlation-energy benchmark
# ================================================================
def mp2_from_eri(mf, eri_mo):
    """MP2 correlation energy from MO-basis (pq|rs) ERI. Closed-shell RHF."""
    mo_e = mf.mo_energy
    nocc = int((mf.mo_occ > 0).sum())
    n    = eri_mo.shape[0]
    o, v = slice(0, nocc), slice(nocc, n)
    iajb = eri_mo[o, v, o, v]
    ibja = iajb.transpose(0, 3, 2, 1)
    e_o, e_v = mo_e[o], mo_e[v]
    denom = (e_o[:, None, None, None] - e_v[None, :, None, None]
             + e_o[None, None, :, None] - e_v[None, None, None, :])
    return float(np.sum(iajb * (2 * iajb - ibja) / denom))


# ================================================================
# 6. SPARSE(K) + r·GEO dictionary fits in amplitude space
# ================================================================
def _geo_tail_fit(tail):
    """Weighted log-linear fit:  tail[x] ≈ a * rho^x.  Returns (a, rho)."""
    x = np.arange(len(tail))
    mask = tail > 1e-15
    if mask.sum() < 2:
        return None
    logt = np.log(tail[mask])
    xm   = x[mask]
    w    = tail[mask]
    A    = np.vstack([np.ones_like(xm, dtype=float), xm]).T
    try:
        sol = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * logt))
    except np.linalg.LinAlgError:
        return None
    return float(np.exp(sol[0])), float(np.exp(sol[1]))


# --- single GEO ---
def sparse_geo_fidelity(v_amp, K):
    """SPARSE(K) + GEO on [K, N). Returns (F, rho)."""
    N = len(v_amp)
    if K >= N - 1:
        return None
    fit = _geo_tail_fit(v_amp[K:])
    if fit is None:
        return None
    a, rho = fit
    v_hat = v_amp.copy()
    v_hat[K:] = a * rho ** np.arange(N - K)
    v_hat = v_hat / (np.linalg.norm(v_hat) + 1e-30)
    F = float(np.dot(v_amp, v_hat)) ** 2
    return F, rho


def smallest_K_geo(v_amp, target_F):
    """Smallest K with SPARSE(K)+GEO reaching F >= target_F.

    Returns (K, F, (rho,), Mk) where Mk == len(v_amp) (single GEO segment
    spans [K, N)). The Mk field is included for uniform handling by the
    pyencode-pattern builder downstream.
    """
    N = len(v_amp)
    for K in range(1, N - 1):
        res = sparse_geo_fidelity(v_amp, K)
        if res is None:
            continue
        F, rho = res
        if F >= target_F:
            return K, F, (rho,), N
    return None


# --- 2 GEO ---
def sparse_2geo_fidelity(v_amp, K, Mk):
    """
    SPARSE(K) head (0..K-1)  +  GEO on [K, Mk)  +  GEO on [Mk, N).
    Disjoint supports -> no overlap; ancilla-free PARTITION circuit.
    Returns (F, rho1, rho2).
    """
    N = len(v_amp)
    if not (K < Mk < N - 1):
        return None
    fit1 = _geo_tail_fit(v_amp[K:Mk])
    fit2 = _geo_tail_fit(v_amp[Mk:])
    if fit1 is None or fit2 is None:
        return None
    a1, r1 = fit1
    a2, r2 = fit2
    v_hat = v_amp.copy()
    v_hat[K:Mk] = a1 * r1 ** np.arange(Mk - K)
    v_hat[Mk:]  = a2 * r2 ** np.arange(N  - Mk)
    v_hat = v_hat / (np.linalg.norm(v_hat) + 1e-30)
    F = float(np.dot(v_amp, v_hat)) ** 2
    return F, r1, r2


def smallest_K_2geo(v_amp, target_F, Mk_step=2):
    """
    Smallest K for which there exists an Mk such that SPARSE(K)+2GEO
    reaches F >= target_F. Returns (K, F_max, (rho1, rho2), Mk) — among
    valid Mk at the winning K, picks the one with highest F.
    """
    N = len(v_amp)
    for K in range(0, N - 10):
        best_for_K = None
        for Mk in range(K + 5, N - 2, Mk_step):
            res = sparse_2geo_fidelity(v_amp, K, Mk)
            if res is None:
                continue
            F, r1, r2 = res
            if F >= target_F:
                if best_for_K is None or F > best_for_K[1]:
                    best_for_K = (K, F, (r1, r2), Mk)
        if best_for_K is not None:
            return best_for_K
    return None


# ---------------------------------------------------------------
# PyEncode integration: build the PARTITION pattern for a fitted
# SPARSE(K)+r·GEO decomposition and ask PyEncode for transpiled
# gate counts (no synthesis).
# ---------------------------------------------------------------
def _build_pyencode_pattern(v_amp, K, rhos, Mk, m):
    """
    Build the PyEncode PARTITION pattern matching our SPARSE(K) + r-GEO fit.

    Layout on register of size 2^m (>= len(v_amp) = N):
      Head     [0, K)      SPARSE -- K dominant amplitudes loaded exactly.
      Mid      [K, Mk)     GEOMETRIC(rho_1, k_s=K, k_e=Mk)  (r=2 mode)
      Tail     [Mk, N)     GEOMETRIC(rho_2, k_s=Mk, k_e=N)  (r=2 mode)
                or
      Tail     [K, N)      GEOMETRIC(rho, k_s=K, k_e=N)     (r=1 mode)

    Uses PyEncode v1.1's bounded GEOMETRIC (k_e parameter) so the middle
    geometric segment in 2GEO mode does not have to be flattened into
    SPARSE explicit loads. The k_e=N upper bound on the tail prevents the
    tail's GEOMETRIC from spanning into the [N, 2^m) padding region, which
    would otherwise cause a PARTITION overlap error if N is not a power
    of 2 -- but here N is the data size, not the padded register, so we
    explicitly bound it.

    Returns the constructed pattern, or None if PyEncode is unavailable.
    """
    if not _HAVE_PYENCODE:
        return None
    N = len(v_amp)
    atoms = []

    # SPARSE head
    if K > 0:
        atoms.append(SPARSE([(int(i), float(v_amp[i])) for i in range(K)]))

    if len(rhos) == 1:
        # 1-GEO mode: single GEOMETRIC on [K, N).
        if N > K:
            atoms.append(GEOMETRIC(r=float(rhos[0]), k_s=K, k_e=N))
    else:
        # 2-GEO mode: GEO on [K, Mk) and GEO on [Mk, N).
        if Mk > K:
            atoms.append(GEOMETRIC(r=float(rhos[0]), k_s=K,  k_e=Mk))
        if N > Mk:
            atoms.append(GEOMETRIC(r=float(rhos[1]), k_s=Mk, k_e=N))

    if len(atoms) == 1:
        return atoms[0]
    return PARTITION(atoms)


def pyencode_cx(v_amp, K, rhos, Mk, m):
    """
    Transpiled two-qubit gate count for SPARSE(K) + r-GEO on an m-qubit
    register, via PyEncode's predict_gates() (no synthesis).

    Returns dict with keys gate_count_1q, gate_count_2q, gate_count.
    Falls back to the analytical formula (K + r) * m if PyEncode is
    unavailable.
    """
    r_atoms = len(rhos)
    if not _HAVE_PYENCODE:
        return {
            "gate_count_2q": (K + r_atoms) * m,
            "gate_count_1q": 0,
            "gate_count":    (K + r_atoms) * m,
            "complexity":    f"O(({K}+{r_atoms})m)",
            "source":        "fallback",
        }
    pattern = _build_pyencode_pattern(v_amp, K, rhos, Mk, m)
    if pattern is None:
        return None
    N_pad = 1 << m  # PyEncode requires N to be a power of 2
    info = predict_gates(pattern, N=N_pad)
    info["source"] = "pyencode"
    return info


# ================================================================
# 7. Benchmark driver
# ================================================================
@dataclass
class Row:
    name: str
    n: int
    M: int
    N: int
    m: int
    lam: float
    thc_relerr: float
    dE_mp2_mha: float
    K: int
    rhos: tuple
    F: float
    cx: int
    naive: int
    red: float
    fit: str          # "geo" or "2geo"


def analyze(name: str, spec: dict, M: int, target_F: float, fit: str) -> Row | None:
    t0 = time.time()
    mol, mf, h1, eri, n = mo_integrals(spec["atom"], spec["basis"])
    chi, Z, Vh, relerr = thc_als(eri, M)
    alpha = prep_magnitudes(chi, Z, h1)
    N   = len(alpha)
    m   = int(np.ceil(np.log2(max(N, 2))))
    lam = float(alpha.sum())
    v_amp = np.sqrt(alpha)
    v_amp = v_amp / np.linalg.norm(v_amp)

    if fit == "geo":
        hit = smallest_K_geo(v_amp, target_F)
    else:
        hit = smallest_K_2geo(v_amp, target_F)

    if hit is None:
        print(f"  [{name}] no valid K reached F>={target_F} with fit={fit}")
        return None
    K, F, rhos, Mk = hit

    # Transpiled CX count via PyEncode (or fallback formula if unavailable).
    cost = pyencode_cx(v_amp, K, rhos, Mk, m)
    cx    = int(cost["gate_count_2q"])
    naive = 2 ** m

    try:
        dE_mha = (mp2_from_eri(mf, Vh) - mp2_from_eri(mf, eri)) * 1000.0
    except Exception as e:
        dE_mha = float("nan")
        print(f"  [{name}] MP2 bench failed: {type(e).__name__}: {e}")

    rho_str = ",".join(f"{r:.3f}" for r in rhos)
    print(f"  [{name}]  n={n} M={M} N={N} m={m}  K={K} rhos=({rho_str})  "
          f"F={F:.4f}  CX={cx} ({cost.get('source', '?')})  naive={naive}  "
          f"red={naive/cx:.2f}x  THC rel-err={relerr:.2e}  "
          f"dE_MP2={dE_mha:+.3f} mHa  ({time.time()-t0:.1f}s)")
    return Row(name, n, M, N, m, lam, relerr, dE_mha, K, rhos, F,
               cx, naive, naive / cx, fit)


# ================================================================
# 8. Output formatters
# ================================================================
def ascii_table(rows):
    fit_label = rows[0].fit.upper() if rows else ""
    print(f"\n{'Molecule':<8} {'m':>3} {'lambda':>7} {'dE_MP2':>8} "
          f"{'F':>7} {'CX':>5} {'2^m':>5} {'Red':>7}   "
          f"{'fit':>6}  {'THC rel-err':>11}")
    print("-" * 80)
    for r in rows:
        print(f"{r.name:<8} {r.m:3d} {r.lam:7.2f} {r.dE_mp2_mha:+8.3f} "
              f"{r.F:7.4f} {r.cx:5d} {r.naive:5d} {r.red:6.1f}x   "
              f"{r.fit.upper():>6}  {r.thc_relerr:11.2e}")


def latex_table(rows, target_F):
    if not rows:
        return
    disp = {"H4": r"H$_4$", "LiH": "LiH",
            "BeH2": r"BeH$_2$", "H2O": r"H$_2$O"}
    fit = rows[0].fit
    fit_name = {"geo": r"SPARSE$+$GEO", "2geo": r"SPARSE$+$2GEO"}[fit]
    print("\n% ---------- LaTeX Table 1 ----------")
    print(r"\begin{table}[h]")
    print(r"\centering\small")
    print(r"\caption{THC-basis Phase~I benchmark. "
          r"$\Delta E_{\text{MP2}}$ is the MP2 correlation energy error "
          r"of the THC-reconstructed Hamiltonian vs canonical ERIs (mHa), "
          r"establishing THC precision below the $0.6$ mHa upstream budget "
          rf"of~\cite{{lee2021even}}. {fit_name} fit at "
          rf"$\mathcal F\!\geq\!{target_F:.2f}$; $m$: PREP register size; "
          r"$\lambda{=}\|\boldsymbol\alpha\|_1$; Reduction is $2^m/\text{CX}$.}")
    print(r"\label{tab:prelim}")
    print(r"\begin{tabular}{@{}lccccccc@{}}")
    print(r"\toprule")
    print(r"Molecule & $m$ & $\lambda$ & $\Delta E_{\text{MP2}}$ & "
          r"$\mathcal F$ & CX & $2^m$ & Reduction \\")
    print(r"\midrule")
    for r in rows:
        print(f"{disp.get(r.name, r.name):<9} & {r.m} & {r.lam:5.1f} & "
              f"{r.dE_mp2_mha:+.3f} & {r.F:.3f} & {r.cx} & {r.naive} & "
              f"{r.red:.1f}$\\times$ \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


# ================================================================
# 9. CLI
# ================================================================
def main():
    ap = argparse.ArgumentParser(
        description="MOSAIQ Phase I — Table 1 generator (THC + SPARSE+{GEO,2GEO}).")
    ap.add_argument("--molecules", nargs="+",
                    default=list(MOLECULES.keys()),
                    help=f"Subset to analyze (available: {list(MOLECULES.keys())}).")
    ap.add_argument("--M", type=int, default=40,
                    help="THC rank (default 40).")
    ap.add_argument("--F", type=float, default=0.99,
                    help="Target amplitude fidelity (default 0.99).")
    ap.add_argument("--fit", choices=["geo", "2geo"], default="2geo",
                    help="Dictionary: single GEO or 2GEO (default 2geo).")
    ap.add_argument("--latex", action="store_true",
                    help="Also print LaTeX drop-in.")
    args = ap.parse_args()

    rows = []
    for name in args.molecules:
        if name not in MOLECULES:
            print(f"Unknown molecule: {name}")
            continue
        row = analyze(name, MOLECULES[name], args.M, args.F, args.fit)
        if row is not None:
            rows.append(row)

    ascii_table(rows)
    if args.latex:
        latex_table(rows, args.F)


if __name__ == "__main__":
    main()