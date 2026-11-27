#!/bin/bash
# ============================================================================
# run4.sh -- the two experiments that survive the step-0 derivation
#
#   bash run4.sh gap     charge gap, a WINDOW-FREE locator       (~81 runs, ~1-1.5 h)
#   bash run4.sh alpha   second incommensurate alpha, kappa(a)   (~25 runs, ~1.5 h)
#
# They are independent and can run at the same time:
#   nohup bash run4.sh gap   > gap.log   2>&1 &
#   nohup bash run4.sh alpha > alpha.log 2>&1 &
#
# WHY THE GAP
#   The 2K estimator's window systematic (+-5..10%) is 1-2 orders larger than
#   the 0.6% that would decide whether kappa is 2/pi.  L*gap has no fit window:
#   flat in the Luttinger phase, turning UP once V > V_c.  The kink IS the
#   boundary.
#
# WHY THE SECOND ALPHA
#   Step 0 predicts kappa barely depends on alpha (the O(lam^2) coefficient
#   comes from the q_m - q_m = 0 channel, set by <cos^2> = 1/2, which is
#   alpha-blind; only lattice-scale q_m a effects can leak in).  Two alphas
#   agreeing means the coefficient belongs to the modulation, not to its
#   wavevector.  If they disagree, the step-0 note has to be revised.
# ============================================================================
cd /home/weiyx/dmrg || exit 1
MODE="$1"

case "$MODE" in

gap)
  # L = 48, one phi, three fillings per V (handled inside chargegap.jl).
  for LAM in 0.0 0.3 0.85; do
    case "$LAM" in
      0.0)  VC=2.00 ;;
      0.3)  VC=1.88 ;;
      0.85) VC=0.98 ;;
    esac
    echo "=== GAP lam=$LAM Vc=$VC  start $(date +%H:%M:%S)"
    julia --project=. chargegap.jl --lam $LAM --L 48 --Vc $VC \
          --nV 9 --dv 0.1 --nphi 1 --maxdim 300 --nsweeps 12
    echo "=== GAP lam=$LAM  done  $(date +%H:%M:%S)"
  done
  ;;

alpha)
  # L = 80, alpha = sqrt(2) - 1.  lam = 0 is included so each group owns its
  # own anchor (the ratio V_c(lam)/V_c(0) must not borrow the golden-mean file).
  A=0.41421356
  for LAM in 0.0 0.3 0.5; do
    case "$LAM" in
      0.0) VC=2.00 ;;
      0.3) VC=1.84 ;;
      0.5) VC=1.65 ;;
    esac
    echo "=== ALPHA lam=$LAM alpha=$A  start $(date +%H:%M:%S)"
    julia --project=. spinless_tv3.jl --pot bond --lam $LAM --L 80 --alpha $A \
          --Vc $VC --nV 5 --dv 0.1 --nphi 2 --maxdim 400 --nsweeps 12
    echo "=== ALPHA lam=$LAM  done  $(date +%H:%M:%S)"
  done
  ;;

*)
  echo "usage: bash run4.sh gap|alpha"
  exit 1
  ;;
esac

echo "=== ALL DONE $(date +%H:%M:%S)"
