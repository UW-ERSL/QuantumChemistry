from pyscf import ao2mo, gto, scf
from mosaiq_THC import thc_als, prep_magnitudes
import numpy as np
import matplotlib
matplotlib.use("Agg")          # explicit; suppresses the display attempt
import matplotlib.pyplot as plt
# 1. Build molecule, solve RHF
mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
            basis="sto-3g", verbose=0) # Build molecule
mf  = scf.RHF(mol).run(verbose=0) #run Hartree–Fock (RHF) calculation
C   = mf.mo_coeff; n = C.shape[1]

# 2. MO-basis integrals
h1  = C.T @ mf.get_hcore() @ C
# transforms the atomic orbutal-basis ERIs into the molecular orbital basis
eri = ao2mo.restore(1, ao2mo.kernel(mol, C), n).astype(np.float64)

# 3. Fit THC at rank M=40
# Reference: Even more efficient quantum computations of chemistry through tensor hypercontraction
chi, Z, Vh, relerr = thc_als(eri, M=40) # perform the THC decomposition of the ERI tensor using the ALS algorithm
print(f"THC Frobenius rel-err: {relerr:.2e}")

# 4. Assemble PREP coefficient vector |alpha|
alpha = prep_magnitudes(chi, Z, h1)
plt.plot(np.log(np.abs(alpha)), 'o')
plt.xlabel('Coefficient Index')
plt.ylabel('Magnitude')
plt.title('PREP Coefficients')
plt.savefig("alpha.png", dpi=150)
print(f"N = {len(alpha)} coefficients, lambda = {alpha.sum():.2f}")


# Assuming alpha (magnitudes, sorted desc) and K_star, rho from your run
K_star = 7         # from your H2O row
# Refit rho on the tail in magnitude space (or amplitude space, whichever you plotted)
tail = alpha[K_star:]
x    = np.arange(len(tail))
w    = tail
A    = np.vstack([np.ones_like(x, dtype=float), x]).T
sol  = np.linalg.solve(A.T @ (w[:,None]*A), A.T @ (w*np.log(tail)))
a, rho = np.exp(sol[0]), np.exp(sol[1])

fig, ax = plt.subplots(figsize=(9, 5))
ax.scatter(np.arange(len(alpha)), np.log(np.abs(alpha)),
           s=8, alpha=0.6, label=r"$\log|\alpha_i|$")
ax.axvline(K_star, color="red", linestyle="--", linewidth=1,
           label=f"SPARSE head ($K^*={K_star}$)")
ax.plot(K_star + x, np.log(a) + x*np.log(rho),
        color="orange", linewidth=2,
        label=rf"single-GEO fit ($\rho={rho:.3f}$)")
ax.set_xlabel("coefficient index $i$ (sorted by magnitude)")
ax.set_ylabel(r"$\log|\alpha_i|$")
ax.set_title(r"H$_2$O / STO-3G, THC $M{=}40$: PREP coefficient magnitudes")
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("alpha_diagnostic.png", dpi=150)


