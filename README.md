# Finite-Temperature 4D $D_4$ Gluon Plasma: Exact $5/8$ Optical-Mode Screening, Zero Gluon Birefringence, Closed-Form Bernoulli Weiss–GPY Potential, and $\mathrm{SU}(3)$ $\mathbb{Z}_3$ Deconfinement

- **AIRR.SCIENCE Record ID:** `ARR-2026-4A11NRWDF7PRNQY1` (`https://airr.science/papers/ARR-2026-4A11NRWDF7PRNQY1/`)
- **Author:** Lluis Eriksson (Eriksson Lab / AIRR.SCIENCE)
- **License:** MIT

## Main Results

1. **Alternating 3D FCC Time Slices & OEIS A002896 Polyakov Loops (`thm01`–`thm02`, `cert_01`–`cert_02`):**
   - On 4D $D_4$, the $24$ roots split as $6$ forward temporal roots (3D octahedron), $6$ backward, and $12$ purely spatial 3D FCC ($A_3$) roots; straight periodic BCs require even $N_t = 2m$.
   - Minimal closed zigzag Polyakov loops are counted by OEIS A002896: $\{6, 90, 1860, 44730, 1172556\}$ for $N_t \in \{2,4,6,8,10\}$, splitting at $N_t=2$ as $\mathbf{6}_{\mathrm{oct}} = A_1^+ \oplus E^+ \oplus T_1^-$ under $O_h$ ($|O_h|=48$).
2. **Exact $\mathbb{Z}_N$ Center Symmetry & 1-Loop Mixed-Action Universality (`thm03`, `cert_03`):**
   - All $32$ $K_3$ triangles and $72$ folded plaquette tetrads have identically zero net temporal-cut winding across every time slice $\implies$ exact $\mathbb{Z}_N$ invariance for all $w\in\mathbb{R}$, and $H_{\mathrm{pt}}(q) \equiv 3 H_{K_3}(q)$ enforces exact 1-loop universality across all $w\in\mathbb{R}$.
   - No $K_3$ triangle or folded plaquette tetrad contains two links of the same direction $j$, enabling exact conflict-free parallel Cabibbo–Marinari sweeps.
3. **Exact $5/8$ Optical-Mode Screening & Zero Gluon Birefringence (`thm04`–`thm05`, `cert_04`–`cert_05`):**
   - Exact symbolic $12\times 12 \to 4\times 4$ Schur complement of the $8$ optical link modes in $\mathbb{Q}[n_1,n_2,n_3]/(n_1^2+n_2^2+n_3^2-1)$ proves zero $O(t^3)$ error, **zero gluon birefringence** through $O(a^4|\vec{k}|^5)$ along every $\hat{n}\in S^2$, and exact $5/8$ ($62.5\%$) optical screening:
     $$E_{\mathrm{gluon}}^{D_4}(t\hat{n}) = t + \frac{e_2-e_3}{160}\,t^5 + O(t^7) = t + \frac{3}{8}\bigl(E_{\mathrm{scal}}^{D_4}(t\hat{n}) - t\bigr) + O(t^7), \qquad \langle a_5^{\mathrm{gluon}}\rangle_{S^2} = \frac{1}{840}.$$
   - By contrast, $\mathbb{Z}^4$ tree-level Symanzik $1\times 2$ exhibits non-zero $O(a^4|\vec{k}|^5)$ gluon birefringence and $\langle a_5^{\mathrm{Sym}\,1\times 2}\rangle_{S^2} = \frac{131}{60480}$.
4. **Stefan–Boltzmann Pressure & Closed-Form Bernoulli Weiss–GPY Potential (`thm06`–`thm08`, `cert_06`–`cert_08`):**
   - $p_{\mathrm{gluon}}^{D_4}(N_t)/p_{\mathrm{SB}} = 1 - \frac{\pi^4}{35 N_t^4} + O(N_t^{-6})$ vs $\mathbb{Z}^4$ Wilson ($+\frac{8\pi^2}{21 N_t^2}$) and $\mathbb{Z}^4$ Symanzik $1\times 2$ ($-\frac{131\pi^4}{2520 N_t^4}$).
   - $V_{\mathrm{GPY}}^{D_4}(x;N_t)/V_{\mathrm{cont}}(x) = 1 - \frac{\pi^4(2+4u+3u^2)}{105 N_t^4} + O(N_t^{-6})$ where $u = x(1-x)$.
5. **Non-Perturbative 4D $\mathrm{SU}(3)$ $\mathbb{Z}_3$ Deconfinement QMC (`thm09`, `cert_09`):**
   - 22 hot-start 4D $\mathrm{SU}(3)$ Cabibbo–Marinari chains on $4\times 8^3$ and $4\times 10^3$ (accelerated by `src/d4_su3_kernel.c`, verified to `1.83e-15` against NumPy staples and `6.94e-18` microcanonical overrelaxation invariance) locate crisp spontaneous $\mathbb{Z}_3$ center breaking (all three $\arg W_{90} \in \{0, \pm 2\pi/3\}$ rays populated) at $\beta_c(N_t=4, w=1) = 3.515 \pm 0.030$ ($\beta_{\mathrm{cont},c} = 7.03 \pm 0.06$; $4\times 10^3$: $3.514 \pm 0.030$) and $\beta_c(N_t=4, w^*=2/3) = 3.658 \pm 0.030$ ($\beta_{\mathrm{cont},c} = 7.32 \pm 0.06$), whose shift $\Delta\beta_c = +0.144 \pm 0.042$ matches the $T=0$ string-tension scale shift $\Delta\beta_{T=0} \approx +0.150$ of Cycle #14 (`ARR-2026-2VBGTMYR9T8PPBB5`).

## Reproduction

```bash
# 1. Exact zero-float symbolic verification (10/10 certificates + AST audit)
python src/verify_zero_float.py

# 2. Standalone zero-import Lean 4.36.0 proof (10/10 theorems, 0 sorry, 0 native_decide)
lean -DwarningAsError=true lean/D4FiniteTempGluonPlasmaAndDeconfinement.lean

# 3. Independent float64 Brillouin-zone determinants & 24-direction birefringence audit
python src/verify_auxiliary_numerical.py

# 4. 4D SU(3) finite-temperature deconfinement QMC (4x8^3 and 4x10^3, w=1 and w*=2/3)
python src/verify_cycle16_finite_t_deconfinement_qmc.py

# 5. Figures 1-4 and pytest regression suite
python src/generate_figures.py
pytest -v tests/test_verify.py
```
