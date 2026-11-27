# Bond-Modulated XXZ Chain: CDW Boundary (1D-04 spinless pilot)

## Hamiltonian

$$
H=\sum_{n=1}^{L-1}\left[
J_{\perp,n}\left(S_n^x S_{n+1}^x+S_n^y S_{n+1}^y\right)
+J_z S_n^z S_{n+1}^z
\right]
$$

$$
J_{\perp,n}=2t\left[1+\lambda\cos(2\pi\alpha n+\phi)\right],
\qquad
J_z=V
$$

Spin-1/2. Energy unit \(t=1\). **Open boundary conditions.** Half filling
(\(S^z_{\rm total}=0\) for even \(L\)). \(\alpha=(\sqrt{5}-1)/2\).
\(\phi\in\{0,\pi/2,\pi,3\pi/2\}\). Fibonacci sizes \(L\in\{55,89\}\); use
\(L=144\) only if the budget allows.

This is the Jordan-Wigner spin representation of the **spinless** \(t\)-\(V\)
chain with a deterministic, incommensurate **bond** modulation. It is **not**
random disorder, and it is **not** an Aubry-André site-potential localization
problem.

## Parameter ranges to explore

Two slices only; do not run a full \((\lambda,V)\) phase diagram in this pilot.

- \(\lambda=0\): \(V\in[1.85,2.15]\); coarse grid \(\{1.90,2.00,2.10\}\).
- \(\lambda=0.85\): \(V\in[0.80,1.15]\); coarse grid \(\{0.90,1.00,1.10\}\).

Refine a slice only if the crossing is not bracketed by the coarse grid.

## Observables

- CDW structure factor at \(q=\pi\):
  \(S_{\rm CDW}=(1/L)\sum_{i,j}(-1)^{i-j}\langle S_i^z S_j^z\rangle\).
- Nearest-neighbor \(S^z\) correlation.
- Charge gap, or a finite-size proxy, from the ground-state energies in the
  relevant \(S^z\) sectors.
- Entanglement entropy / central charge if cheap.
- For every \((\lambda,V,L)\), average over the four \(\phi\) values and report
  both the \(\phi\)-averaged value and the spread.

## Validation and acceptance

- Before DMRG, validate the Hamiltonian with exact diagonalization at \(L=8\)
  and \(L=12\) (OBC, \(S^z=0\)) against a direct diagonalization; report the
  energy difference.
- Acceptance: \(V_c(0)=2.00\pm 0.05\); \(V_c(0.85)=0.97\pm 0.08\); the boundary
  must move down monotonically with \(\lambda\).
- **Do not fit or report \(\kappa\)** (the \(\lambda^2\) coefficient); it is not
  measurable at these sizes.
- If the agent cannot implement the \(\phi\) average or Fibonacci sizes, stop
  and report. Do not silently use a single \(\phi\) or a uniform chain.
- Treat the phase boundary as unknown: do not assume \(V_c=2t\).

## Notes

- Open boundary conditions only; no PBC.
- Do not interpret this as Anderson/Aubry-André localization.
- This is a 1D spin-1/2 model; do not add a fermionic Hubbard \(U\) or a 2D
  lattice.
- Report the exact scripts and raw data behind every acceptance number.