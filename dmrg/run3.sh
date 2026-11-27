#!/bin/bash
# ============================================================================
# run3.sh -- two experiments, one engine (spinless_tv3.jl saves raw C(r))
#
#   bash run3.sh win    (a) WINDOW TEST   -- 20 runs,  ~40 min
#   bash run3.sh site   step 1 SITE CONTROL -- ~124 runs, ~4 h
#
# WHY THE WINDOW TEST COMES FIRST
#   kappa = 0.60 at the window r in [5,22].  Moving the window to [5,16] moved
#   it to 0.55 -- a 10% swing, which is the SAME SIZE as the gap between 0.60
#   and 2/pi = 0.6366.  So the 2/pi numerology is neither dead nor alive until
#   the window dependence is measured.  spinless_tv3.jl saves C(r), so after
#   these 20 runs the window can be scanned offline for free.
#
# WHY THE SITE CONTROL IS NOT "site must move linearly"
#   The spectator theorem (gate 11.13) never mentions the channel: an
#   incommensurate modulation at q != 2k_F cannot move a q_0 = 2k_F order
#   parameter at leading order, whether it sits on the bond or on the site.
#   => BOTH bond and inc should come out lam^2.  That is the theorem passing a
#      test it was not fitted to.
#   => The positive control that proves the probe is alive is the COMMENSURATE
#      one, q = pi = 2k_F, which must come out lam^1.
#   If com also comes out quadratic, the probe is blind and A is dead.
#
# Reading:  julia --project=. winscan.jl tv3_bond_L80.jld2
#           julia --project=. winscan.jl tv3_inc_L48.jld2 tv3_com_L48.jld2
# ============================================================================
cd /home/weiyx/dmrg || exit 1
MODE="$1"

case "$MODE" in

win)
  # L = 80, bond only, lam = 0 and 0.85, 5 V points around the predicted
  # crossing (1.95 and 0.98), phi averaged over 2 points.
  for LAM in 0.0 0.85; do
    echo "=== WIN lam=$LAM  start $(date +%H:%M:%S)"
    if [ "$LAM" = "0.0" ]; then VC=2.0; else VC=0.98; fi
    julia --project=. spinless_tv3.jl --pot bond --lam $LAM --L 80 \
          --Vc $VC --nV 5 --dv 0.1 --nphi 2 --maxdim 400 --nsweeps 12
    echo "=== WIN lam=$LAM  done  $(date +%H:%M:%S)"
  done
  ;;

site)
  # COMMENSURATE first: it is the control, it is cheap (nphi=1) and it is the
  # one whose answer decides whether the whole comparison means anything.
  # It should move LINEARLY, so small lam and a V window that slides with lam.
  for LAM in 0.0 0.1 0.2 0.3; do
    VC=$(awk "BEGIN{printf \"%.2f\", 2.0*(1.0-$LAM)}")
    echo "=== COM lam=$LAM Vc=$VC  start $(date +%H:%M:%S)"
    julia --project=. spinless_tv3.jl --pot com --lam $LAM --L 48 \
          --Vc $VC --nV 9 --dv 0.1 --nphi 1 --maxdim 300 --nsweeps 12
    echo "=== COM lam=$LAM  done  $(date +%H:%M:%S)"
  done

  # INCOMMENSURATE site potential: same q as the bond modulation, different
  # channel.  The V window is deliberately WIDE (0.7 -> 2.5) because the
  # coefficient is unknown: the bond case gives 0.64, but the site potential
  # could be a few times stronger or much weaker.  Step 0.15, refine later.
  for LAM in 0.0 0.3 0.6 0.85; do
    echo "=== INC lam=$LAM  start $(date +%H:%M:%S)"
    julia --project=. spinless_tv3.jl --pot inc --lam $LAM --L 48 \
          --Vc 1.6 --nV 13 --dv 0.15 --nphi 2 --maxdim 300 --nsweeps 12
    echo "=== INC lam=$LAM  done  $(date +%H:%M:%S)"
  done
  ;;

com2)
  # WHY THIS EXISTS
  #   The q = pi = 2k_F potential is a RELEVANT perturbation: it opens a gap at
  #   any lam > 0, so V_c is pushed to 0 and there is no V_c(lam) curve at all
  #   (the lambda = 0.1/0.2/0.3 runs found NO crossing at any window, which
  #   already bounds the shift at >50% by lam = 0.3).  With no curve, the order
  #   in lam has to be read the other way round: fix V just below V_c, where the
  #   correlation is still a power law, and use SMALL lam so the system stays
  #   near the transition.  Then d(2K)/d(lam) vs d(2K)/d(lam^2) is the answer.
  #   Same V grid for every lam -> table2k.jl has a full rectangle to read.
  for LAM in 0.0 0.02 0.05 0.10; do
    echo "=== COM2 lam=$LAM  start $(date +%H:%M:%S)"
    julia --project=. spinless_tv3.jl --pot com --lam $LAM --L 48 \
          --Vc 1.85 --nV 5 --dv 0.1 --nphi 1 --maxdim 300 --nsweeps 12
    echo "=== COM2 lam=$LAM  done  $(date +%H:%M:%S)"
  done
  ;;

*)
  echo "usage: bash run3.sh win|site"
  exit 1
  ;;
esac

echo "=== ALL DONE $(date +%H:%M:%S)"
