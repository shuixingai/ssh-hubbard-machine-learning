# verify_ladder_kf.jl -- numerical check of the closed form
#   bands:  eps_pm(k) = -2t cos k -+ tau t,   tau = t_perp / t
#   fill by energy;  n_r = (kF_plus + kF_minus)/pi   (spinless, particles per rung)
#   claim A:  kF_pm = S -+ arcsin( tau / (2 sin S) ),  S = pi n_r / 2
#   claim B:  two-band window is tau < 2 sin^2(S)  (outside: upper band empty)
#   claim C:  at n_r = 1, eps_F = 0 exactly for every tau in (0,2)

using Printf

const T = 1.0

function kf_of_eps(eps, tau)
    a1 = -(eps + tau) / (2T)      # lower (bonding) band
    a2 = -(eps - tau) / (2T)      # upper (antibonding) band
    k1 = acos(clamp(a1, -1.0, 1.0))
    k2 = acos(clamp(a2, -1.0, 1.0))
    return k1, k2                 # (kF_minus, kF_plus)
end

filling(eps, tau) = begin
    k1, k2 = kf_of_eps(eps, tau)
    (k1 + k2) / pi
end

function num_eps(nr, tau)
    lo, hi = -2T - tau - 1e-9, 2T + tau + 1e-9
    for _ in 1:200
        mid = (lo + hi) / 2
        filling(mid, tau) < nr ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

function closed(nr, tau)
    S = pi * nr / 2
    x = tau / (2 * sin(S))
    abs(x) >= 1 && return (NaN, NaN, NaN)
    th = asin(x)
    return (S - th, S + th, th)   # kF_plus, kF_minus, theta
end

println("--- claim A/C: closed form vs bisection -------------------------------")
println(" nr    tau    epsF_num   kF+_num  kF+_clo    kF-_num  kF-_clo   dkF")
for (nr, tau) in [(1.0, 0.0), (1.0, 0.5), (1.0, 0.7247), (1.0, 1.0806),
                  (1.0, 1.5), (0.8, 0.3), (0.6, 0.5), (0.4, 0.2), (1.2, 0.4)]
    eps = num_eps(nr, tau)
    k1, k2 = kf_of_eps(eps, tau)
    kp, km, th = closed(nr, tau)
    @printf(" %.2f  %.4f  %+8.5f  %8.5f  %8.5f  %8.5f  %8.5f  %8.1e\n",
            nr, tau, eps, k2, kp, k1, km, max(abs(k2 - kp), abs(k1 - km)))
end

println()
println("--- claim B: two-band window tau_c = 2 sin^2(pi nr/2) ------------------")
println(" nr    tau_c    tau=0.99tau_c  kF+        tau=1.01tau_c  kF+")
for nr in [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]
    tc = 2 * sin(pi * nr / 2)^2
    a1, a2 = kf_of_eps(num_eps(nr, 0.99 * tc), 0.99 * tc)
    b1, b2 = kf_of_eps(num_eps(nr, 1.01 * tc), 1.01 * tc)
    @printf(" %.2f  %.5f      %8.5f          %8.5f\n", nr, tc, a2, b2)
end

println()
println("--- the three alpha: what t_perp puts 2kF on q_m at nr = 1 ------------")
println("  (fold q_m into (0,pi) first;  t_perp/t = 2 cos(q'/2))")
for (nm, qm) in [("golden 0.618034", 2 * pi * 0.618034),
                 ("sqrt2-1         ", 2 * pi * 0.41421356237),
                 ("1/pi  0.318310  ", 2 * pi * (1 / pi))]
    qp = min(qm, 2 * pi - qm)
    tp = 2 * cos(qp / 2)
    kp, km, th = closed(1.0, tp)
    @printf("  %s  qm=%.4f  q'=%.4f  t_perp/t=%.4f  ->  2kF+=%.4f  2kF-=%.4f\n",
            nm, qm, qp, tp, 2 * kp, 2 * km)
end

println()
println("--- coverage at nr=1: 2kF+ in (0,pi), 2kF- in (pi,2pi) as tau: 0->2 ---")
for tau in [0.0, 0.5, 1.0, 1.5, 1.99]
    kp, km, th = closed(1.0, tau)
    @printf("  tau=%.2f  2kF+=%.4f  2kF-=%.4f\n", tau, 2 * kp, 2 * km)
end
