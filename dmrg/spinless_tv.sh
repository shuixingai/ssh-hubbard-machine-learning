#!/bin/bash
# ============================================================================
# A1-test: does the spinless CDW boundary collapse as V_c(lam) = 2 * t_eff(lam)?
#
# A0 (single particle, dmrg/a0_veff.jl) predicted a BIG collapse:
#     lam = 0.30 -> V_c ~ 1.65 ,  0.50 -> 1.17 ,  0.85 -> 0.33   (clean value 2.00)
# This run measures 2K(V, lam) and looks for the 2K = 1 crossing.
#
# STATUS 2026-11-16: script smoke-tested locally.
#   * Hamiltonian verified against exact free-fermion energies at L = 6/8/12
#     to 1e-11 (DMRG, V = 0, lam = 0).
#   * At lam = 0 the 2K = 1 crossing comes out at V ~ 2.0 = the exact V_c = 2t. GOOD.
#   * A quick UNCONVERGED run (L=32, chi=50, 8 sweeps) gave for lam = 0.5 a
#     crossing near V ~ 1.9 -- i.e. an ~8% drop, NOT the predicted 42%.
#     That is a warning sign, not a verdict: the real run below uses L=64, chi=400, 10 sweeps.
#
# Cost: 4 lam x 2 phi x 7 V = 56 DMRG runs, L=64 spinless.  Estimate 20-45 min.
#       Each run is warm-started from the previous V.  MUST be run with nohup.
#
# HOW TO READ THE LOG
#   * top block   = the single-particle PREDICTION (V_c = 2 * R(lam)).
#   * middle table = 2K per (lam, phi, V):  2K > 1 metallic side, 2K < 1 CDW side.
#   * last block  = phi-averaged 2K vs V.  V_c is where 2K crosses 1.
#   * CHECK THE "chi" COLUMN.  If chi sits near the first maxdim (50) the point is
#     NOT converged -- raise nsweeps (3rd arg) and rerun.
#   * "CHI-CAPPED" on any point next to the crossing => that point is unusable.
#   * Do NOT add V = 0 to the grid: at V = 0 the exact correlation vanishes on
#     every even r, so the log-log fit only sees odd r and gives nonsense (2K ~ 8).
# ============================================================================
cd /home/weiyx/dmrg || exit 1
echo "=== spinless_tv start $(date +%H:%M:%S)"
julia --project=. spinless_tv.jl 64 400 10
echo "=== spinless_tv done  $(date +%H:%M:%S)"
