# alias2k.jl -- 2K with the incommensurate cosine INCLUDED, period fixed by beta
#
# THE IDEA
#   Bond modulation at q_m = 2 pi beta puts charge response at 2k_F +- q_m.
#   At half filling 2k_F = pi, so after the stagger (-1)^r what remains is
#   cos(2 pi beta r).  At integer r that is IDENTICAL to cos(2 pi (1-beta) r),
#   so the sampled series looks like it has period 1/(1-beta) = 2.618 = phi^2
#   for the golden beta -- not 1/beta = 1.618.  The earlier check predicted
#   1.618 and "failed to confirm"; it was testing the wrong period.
#
#   So the correction to S(r) is not a free r^(-omega) (wincorr.jl, failed) but
#   a COSINE OF KNOWN FREQUENCY:
#
#       S(r) = (c1 + c2 cos(Om r) + c3 sin(Om r)) * r^(-p) ,   Om = 2 pi (1-beta)
#
#   For fixed p this is LINEAR in (c1,c2,c3), so the whole fit is a 1D profile
#   over p: scan p, solve the linear least squares, keep the best.  One
#   nonlinear parameter, two extra linear ones, and the PERIOD IS NOT A
#   PARAMETER -- it is fixed by beta.  b = hypot(c2,c3)/|c1| is the amplitude.
#
#   This is the difference between wincorr.jl (3 free nonlinear params, no
#   physical basis, omega ran to the boundary) and this (period derived).
#
# PRE-REGISTERED VERDICT (written before looking at the data)
#   PASS requires ALL of:
#     P1  anchor-locus spread of kappa(0.3) <= 5%   (plain fit gave 19.9%)
#     P2  |kappa(0.3) - kappa(0.5)| / kappa <= 3% on the same locus
#     P3  b(lam=0) <= 0.03 while b(lam>=0.3) >= 0.03
#         (at lam=0 there is no modulation, so a big b there means the cosine
#          is fitting noise and the whole model is unjustified)
#   If any fails, kappa is dead for good and A is written without it.
#   The synthetic self-test runs FIRST and must recover p = 1.0000 on every
#   window; if it does not, the fitter is broken and the run means nothing.
#
# usage:
#   julia --project=. alias2k.jl                        # synthetic self-test only
#   julia --project=. alias2k.jl tv3_bond_L80_lam0.0*.jld2 tv3_bond_L80_lam0.3*.jld2 tv3_bond_L80_lam0.5*.jld2

using JLD2, Printf, LinearAlgebra, Random

const RLO     = 5:14
const RHI     = 14:2:38
const ANCH    = 2.0
const TOL     = 0.003          # anchor tolerance for the locus
const MAXROWS = 20
const PMIN, PMAX = 0.20, 2.60
const NSCAN, NREF  = 41, 5

# ---------------------------------------------------------------- plain fit
# identical to kbar.jl / winscan.jl so the two spreads are comparable
function fit_plain(C, rlo, rhi)
    rhi = min(rhi, length(C))
    rhi <= rlo && return NaN
    rs = Int[]; cs = Float64[]
    for r in rlo:rhi
        push!(rs, r)
        push!(cs, abs((isodd(r) ? -1.0 : 1.0) * C[r]))
    end
    ok = cs .> 1e-14
    count(ok) < 6 && return NaN
    x = log.(Float64.(rs[ok])); y = log.(cs[ok])
    n = length(x); mx = sum(x) / n; my = sum(y) / n
    den = sum((x .- mx) .^ 2)
    den == 0 && return NaN
    return -sum((x .- mx) .* (y .- my)) / den
end

# ---------------------------------------------------------------- cosine fit
# returns (p, b, rms, delta)
function fit_cos(C, rlo, rhi, Om)
    rhi = min(rhi, length(C))
    rhi - rlo + 1 < 9 && return (NaN, NaN, NaN, NaN)
    rs = Float64.(collect(rlo:rhi))
    y  = Float64[(isodd(r) ? -1.0 : 1.0) * C[r] for r in rlo:rhi]
    # fix the overall sign once, deterministically
    sum(y) < 0 && (y = -y)
    all(x -> abs(x) < 1e-14, y) && return (NaN, NaN, NaN, NaN)
    cs = cos.(Om .* rs); sn = sin.(Om .* rs)
    ynorm = sum(abs2, y)

    best = (Inf, NaN, 0.0, 0.0, 0.0)   # ss, p, c1, c2, c3
    lo, hi = PMIN, PMAX
    for it in 1:NREF
        step = (hi - lo) / (NSCAN - 1)
        for p in range(lo, hi; length = NSCAN)
            b1 = rs .^ (-p)
            X = hcat(b1, b1 .* cs, b1 .* sn)
            c = X \ y
            r = y .- X * c
            ss = sum(abs2, r) / ynorm
            if ss < best[1]
                best = (ss, p, c[1], c[2], c[3])
            end
        end
        lo = max(PMIN, best[2] - step); hi = min(PMAX, best[2] + step)
    end
    ss, p, c1, c2, c3 = best
    c1 == 0 && return (p, NaN, Inf, NaN)
    b = hypot(c2, c3) / abs(c1)
    d = atan(c3, c2)
    return (p, b, sqrt(ss), d)
end

twoK_of(C, rlo, rhi, Om, usecos) =
    usecos ? fit_cos(C, rlo, rhi, Om)[1] : fit_plain(C, rlo, rhi)

function crossing(vs, avg)
    for i in 1:(length(vs) - 1)
        a = get(avg, vs[i], NaN); c = get(avg, vs[i + 1], NaN)
        (isnan(a) || isnan(c)) && continue
        a >= 1.0 >= c && return vs[i] + (vs[i + 1] - vs[i]) * (a - 1.0) / (a - c)
    end
    return NaN
end

# ------------------------------------------------ one (lam, window) -> Vc, b, rms
function scan(rows, lams, rmax, Om, usecos)
    out = Dict{Tuple{Int, Int}, Any}()
    for rlo in RLO, rhi in RHI
        (rhi <= rmax && rhi > rlo + 6) || continue
        vc = Dict{Float64, Float64}()
        bb = Dict{Float64, Float64}()
        rr = Dict{Float64, Float64}()
        vn = Dict{Float64, Float64}()
        for lam in lams
            acc = Dict{Float64, Vector{Float64}}()
            bac = Dict{Float64, Vector{Float64}}()
            rac = Dict{Float64, Vector{Float64}}()
            for r in rows
                r.lam == lam || continue
                local p, b, rm
                if usecos
                    p, b, rm, _ = fit_cos(r.C, rlo, rhi, Om)
                else
                    p = fit_plain(r.C, rlo, rhi); b = NaN; rm = NaN
                end
                push!(get!(acc, r.V, Float64[]), p)
                push!(get!(bac, r.V, Float64[]), b)
                push!(get!(rac, r.V, Float64[]), rm)
            end
            isempty(acc) && continue
            vs = sort(collect(keys(acc)))
            avg = Dict{Float64, Float64}()
            for V in vs
                v = filter(isfinite, acc[V])
                isempty(v) || (avg[V] = sum(v) / length(v))
            end
            isempty(avg) && continue
            vc[lam] = crossing(vs, avg)
            bs = Float64[]; rs = Float64[]
            for V in vs
                append!(bs, filter(isfinite, bac[V]))
                append!(rs, filter(isfinite, rac[V]))
            end
            bb[lam] = isempty(bs) ? NaN : sum(bs) / length(bs)
            rr[lam] = isempty(rs) ? NaN : sum(rs) / length(rs)
            vn[lam] = vs[argmin([abs(get(avg, V, Inf) - 1.0) for V in vs])]
        end
        out[(rlo, rhi)] = (vc = vc, b = bb, rms = rr, vnear = vn)
    end
    return out
end

# ---------------------------------------------------------------- synthetic
function synth(Om; p0 = 1.0, b0 = 0.15, d0 = 0.9, A = 0.20, N = 48, noise = 0.0)
    rng = MersenneTwister(20261120)
    s = Float64[]
    for r in 1:N
        v = A * r^(-p0) * (1 + b0 * cos(Om * r + d0))
        noise > 0 && (v *= 1 + noise * (2 * rand(rng) - 1))
        # fit_cos/stagger applies (-1)^r itself, so store the UNSTAGGERED series
        push!(s, (isodd(r) ? -1.0 : 1.0) * v)
    end
    return s
end

function synth_test(Om, tag)
    println("\n" * "="^104)
    @printf("### SYNTHETIC SELF-TEST  %s   Om=%.4f  period=%.4f sites\n", tag, Om, 2 * pi / Om)
    println("  S(r) = A r^-1 [1 + 0.15 cos(Om r + 0.9)] exactly.  p must come back 1.0000")
    println("  on EVERY window; the plain fit must be biased and window-dependent.")
    s = synth(Om)
    @printf("\n  %-9s %12s %12s %10s %8s %8s\n", "window", "plain p", "cos p", "cos b", "cos rms", "delta")
    for (rlo, rhi) in [(5, 16), (5, 22), (5, 26), (7, 28), (10, 26), (5, 34)]
        pp = fit_plain(s, rlo, rhi)
        pc, b, rm, d = fit_cos(s, rlo, rhi, Om)
        @printf("  (%2d,%2d)  %12.4f %12.4f %10.4f %8.5f %8.4f\n", rlo, rhi, pp, pc, b, rm, d)
    end
    sn = synth(Om; noise = 0.01)
    println("  with 1% multiplicative noise:")
    for (rlo, rhi) in [(5, 22), (5, 26), (7, 28)]
        pp = fit_plain(sn, rlo, rhi)
        pc, b, rm, d = fit_cos(sn, rlo, rhi, Om)
        @printf("  (%2d,%2d)  %12.4f %12.4f %10.4f %8.5f %8.4f\n", rlo, rhi, pp, pc, b, rm, d)
    end
end

# ---------------------------------------------------------------- main
if isempty(ARGS)
    synth_test(2 * pi * (1 - 0.618034), "golden beta=0.618034")
    synth_test(2 * pi * (1 - 0.414214), "sqrt2-1  beta=0.414214")
    println("\nSynthetic only (no files given).")
    exit()
end

groups = Dict{Tuple{String, Int, Float64}, Vector{Any}}()
meta   = Dict{Tuple{String, Int, Float64}, Any}()
for fn in ARGS
    isfile(fn) || (println("missing: ", fn); continue)
    d = load(fn)
    data = haskey(d, "data") ? d["data"] : d
    haskey(data, "rows") || (println("no rows: ", fn); continue)
    beta = haskey(data, "BETA") ? Float64(data["BETA"]) : NaN
    key = (String(data["pot"]), Int(data["L"]), beta)
    push!(get!(groups, key, Any[]), data["rows"]...)
    meta[key] = data
end
isempty(groups) && (println("no input files matched"); exit())

for key in sort(collect(keys(groups)))
    pot, L, beta = key
    rows = groups[key]; data = meta[key]
    rmax = Int(data["rmax"])
    lams = sort(unique([Float64(r.lam) for r in rows]))
    nz   = [l for l in lams if l != 0.0]
    Om   = 2 * pi * (1.0 - beta)

    println("\n" * "="^104)
    @printf("### pot=%s  L=%d  beta=%.6f  lams=%s  rmax=%d\n", pot, L, beta, string(lams), rmax)
    @printf("### Om = 2 pi (1-beta) = %.4f rad/site  -> sampled period %.4f sites\n", Om, 2 * pi / Om)

    if !(0.0 in lams) || isempty(nz)
        println("  need lam=0 plus at least one lam>0 -> skipped")
        continue
    end

    T = Dict{Bool, Dict{Tuple{Int, Int}, Any}}()
    for usecos in (false, true)
        T[usecos] = scan(rows, lams, rmax, Om, usecos)
    end

    for usecos in (false, true)
        tab = T[usecos]
        println()
        println("  " * "-"^100)
        println(usecos ? "  MODEL: with cosine, period fixed by beta" :
                         "  MODEL: plain power law (baseline, = kbar.jl)")
        println("  " * "-"^100)
        good = Tuple{Int, Int}[]
        bestdev = (Inf, (0, 0))
        for k in keys(tab)
            e = tab[k]
            haskey(e.vc, 0.0) || continue
            dev = abs(e.vc[0.0] / ANCH - 1.0)
            dev < bestdev[1] && (bestdev = (dev, k))
            dev <= TOL || continue
            all(haskey(e.vc, l) for l in nz) || continue
            push!(good, k)
        end
        sort!(good)
        @printf("  best anchor cell (%d,%d): Vc(0)=%.4f (%.2f%%)\n",
                bestdev[2][1], bestdev[2][2], get(tab[bestdev[2]].vc, 0.0, NaN),
                100 * bestdev[1])
        @printf("  anchor locus at %.1f%%: %d windows\n", 100 * TOL, length(good))
        if isempty(good)
            println("  -> no kappa")
            continue
        end
        @printf("  %-9s %8s", "window", "Vc(0)")
        for l in nz
            @printf("  k(%.2f) ", l)
        end
        @printf(" %8s %8s\n", "b", "rms")
        shown = 0
        for k in good
            shown += 1
            if shown > MAXROWS
                println("    ... (", length(good) - MAXROWS, " more)")
                break
            end
            e = tab[k]
            @printf("  (%2d,%2d)   %8.4f", k[1], k[2], e.vc[0.0])
            for l in nz
                @printf(" %8.4f", (1.0 - e.vc[l] / e.vc[0.0]) / l^2)
            end
            bm = haskey(e.b, nz[end]) ? e.b[nz[end]] : NaN
            @printf(" %8.4f %8.4f\n", bm, haskey(e.rms, nz[end]) ? e.rms[nz[end]] : NaN)
        end
        for l in nz
            ks = [(1.0 - tab[k].vc[l] / tab[k].vc[0.0]) / l^2 for k in good]
            m = sum(ks) / length(ks)
            s = sqrt(sum((ks .- m) .^ 2) / length(ks))
            @printf("  -> k(%.2f): %.4f +/- %.4f  range %.4f..%.4f  SPREAD %.1f%%\n",
                    l, m, s, minimum(ks), maximum(ks),
                    100 * (maximum(ks) - minimum(ks)) / abs(m))
        end
        b0 = [tab[k].b[0.0] for k in good if haskey(tab[k].b, 0.0)]
        b1 = [tab[k].b[nz[end]] for k in good if haskey(tab[k].b, nz[end])]
        isempty(b0) || @printf("  -> b(lam=0)  mean %.4f  max %.4f\n",
                               sum(b0) / length(b0), maximum(b0))
        isempty(b1) || @printf("  -> b(lam=%.2f) mean %.4f  max %.4f\n",
                               nz[end], sum(b1) / length(b1), maximum(b1))
        if length(nz) >= 2
            ds = [abs((1.0 - tab[k].vc[nz[1]] / tab[k].vc[0.0]) / nz[1]^2 -
                      (1.0 - tab[k].vc[nz[end]] / tab[k].vc[0.0]) / nz[end]^2) for k in good]
            m1 = sum([(1.0 - tab[k].vc[nz[1]] / tab[k].vc[0.0]) / nz[1]^2 for k in good]) / length(good)
            @printf("  -> |k(%.2f)-k(%.2f)| mean %.4f  = %.1f%% of k\n",
                    nz[1], nz[end], sum(ds) / length(ds), 100 * (sum(ds) / length(ds)) / abs(m1))
        end
    end

    # ---- S(r) window dump for the largest lam at the V nearest the crossing
    println()
    @printf("  S(r) at lam=%.2f, V nearest the crossing, window (5,26):\n", nz[end])
    tab = T[true]
    e = get(tab, (5, 26), nothing)
    if e !== nothing && haskey(e.vnear, nz[end])
        V = e.vnear[nz[end]]
        pick = nothing
        for r in rows
            (r.lam == nz[end] && r.V == V) && (pick = r)
        end
        if pick !== nothing
            rmaxp = min(20, rmax)
            @printf("  %-6s", "r")
            for r in 1:rmaxp
                @printf(" %6d", r)
            end
            println()
            @printf("  %-6s", "S(r)")
            for r in 1:rmaxp
                @printf(" %6.3f", (isodd(r) ? -1.0 : 1.0) * pick.C[r])
            end
            println()
            p, b, rm, d = fit_cos(pick.C, 5, 26, Om)
            @printf("  fit p=%.4f  b=%.4f  delta=%.3f  rms=%.5f   (Om r mod 2pi period %.2f)\n",
                    p, b, d, rm, 2 * pi / Om)
            println("  Watch: does the wiggle of S(r) repeat about every 2.6 sites?")
            println("  If it repeats every ~1.6 sites instead, Om is 2 pi beta, not 2 pi (1-beta),")
            println("  and this script used the wrong frequency.")
        end
    else
        println("  (no crossing at windows (5,26) for this lam)")
    end
end

println()
println("Pre-registered PASS: spread<=5% AND |k(0.3)-k(0.5)|/k<=3% AND")
println("  b(lam=0)<=0.03 while b(lam>=0.3)>=0.03.  Otherwise kappa is dead.")
