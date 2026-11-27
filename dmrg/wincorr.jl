# wincorr.jl -- the 2K estimator, done properly: leading-correction fit
#
# WHY THIS FILE EXISTS
#   winscan.jl showed the window systematic on kappa_eff is 5% (windows inside
#   L/3) to 12% (all windows).  That is larger than the 6% gap to 2/pi, so a
#   pure power-law fit cannot settle anything.  The data is already on disk
#   (spinless_tv3.jl saves C(r)), so this costs ZERO machine time.
#
# THE FIX
#   Near a BKT point the correlation is NOT a pure power law:
#        S(r) = (-1)^r C(r) = A r^(-2K) (1 + c r^(-omega) + ...)
#   Fitting log S against [1, log r] alone folds the correction into K, and how
#   much gets folded in depends on the irrelevant couplings -- which differ
#   between lam = 0 and lam = 0.85.  That is exactly why the ratio was window
#   dependent.  Adding r^(-omega) as a third regressor removes it to leading
#   order; omega is scanned.
#
#   Validated on synthetic data with a known answer
#   (S = r^(-2K)(1 + 1.0 r^(-1.2)), kappa = 0.68): the corrected fit returned
#   kappa_eff = 0.6822 +/- 0.0003 with a 0.1% spread over 9 windows, while the
#   pure power law found no crossing at all.
#
# TWO WINDOW PRESCRIPTIONS, ONE OF WHICH IS NOT ARBITRARY
#   Absolute windows are wrong: the best window scales with L.  At L=48 [5,16]
#   (= L/3) gives V_c(0) = 1.9899; at L=80 the same [5,16] gives 1.9409 while
#   [5,26] (= L/3) gives 1.9690.  So the window list here is FRACTIONAL.
#   Table B then removes the last arbitrary choice: omega is chosen so that the
#   KNOWN anchor V_c(0) = 2t = 2 reproduces exactly, instead of a convention.
#
# usage: julia --project=. wincorr.jl tv3_bond_L80_lam*.jld2
#
# NOTE ON WHAT "kappa_eff" MEANS
#   With only lam = 0 and one nonzero lam it is a + lam^2 b, i.e. the lam^4 term
#   is NOT separated.  For lam = 0.85 that is a + 0.7225 b.  It equals a only
#   when the grid has 3+ nonzero lam values.

using JLD2, Printf, LinearAlgebra

const OMEGAS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
const FRACS  = [(0.10, 0.20), (0.10, 0.25), (0.10, 0.30), (0.10, 0.33),
                (0.12, 0.33), (0.15, 0.33)]
const ABSW   = [(5, 16), (5, 21), (5, 22)]

function series(C, rlo, rhi)
    rs = Int[]; cs = Float64[]
    for r in rlo:min(rhi, length(C))
        a = abs((isodd(r) ? -1.0 : 1.0) * C[r])
        a > 1e-14 || continue
        push!(rs, r); push!(cs, a)
    end
    return rs, cs
end

# returns 2K, so it can be compared with the BKT value 1
function fit2K(rs, cs, omega)
    n = length(rs)
    n < (omega == 0.0 ? 4 : 5) && return NaN
    x = log.(Float64.(rs)); y = log.(cs)
    X = omega == 0.0 ? hcat(ones(n), x) : hcat(ones(n), x, Float64.(rs) .^ (-omega))
    return -(X \ y)[2]
end

function fit2Kbest(rs, cs)
    best = (K = NaN, omega = 0.0, resid = Inf)
    length(rs) < 6 && return best
    x = log.(Float64.(rs)); y = log.(cs)
    for om in OMEGAS
        X = hcat(ones(length(x)), x, Float64.(rs) .^ (-om))
        beta = X \ y
        r = sqrt(sum((X * beta .- y) .^ 2) / (length(y) - 3))
        r < best.resid && (best = (K = -beta[2], omega = om, resid = r))
    end
    return best
end

function crossing(vs, avg)
    for i in 1:(length(vs) - 1)
        a = get(avg, vs[i], NaN); b = get(avg, vs[i + 1], NaN)
        (isnan(a) || isnan(b)) && continue
        a >= 1.0 >= b && return vs[i] + (vs[i + 1] - vs[i]) * (a - 1.0) / (a - b)
    end
    return NaN
end

# mode: 0.0 = plain power law, -1.0 = omega chosen by residual, >0 = fixed omega
function solve(rows, lams, w, mode)
    vc = Dict{Float64, Float64}()
    oms = Float64[]; rss = Float64[]
    for lm in lams
        acc = Dict{Float64, Vector{Float64}}()
        for r in rows
            r.lam == lm || continue
            a, b = series(r.C, w[1], w[2])
            if mode < 0
                bb = fit2Kbest(a, b)
                k = bb.K
                isfinite(bb.resid) && (push!(oms, bb.omega); push!(rss, bb.resid))
            else
                k = fit2K(a, b, mode)
            end
            push!(get!(acc, r.V, Float64[]), k)
        end
        vs = sort(collect(keys(acc)))
        avg = Dict{Float64, Float64}()
        for V in vs
            v = filter(isfinite, acc[V])
            isempty(v) || (avg[V] = sum(v) / length(v))
        end
        isempty(avg) || (vc[lm] = crossing(vs, avg))
    end
    return vc, (isempty(oms) ? NaN : sum(oms) / length(oms)),
           (isempty(rss) ? NaN : sum(rss) / length(rss))
end

function rowstr(vc, lams)
    v0 = get(vc, 0.0, NaN)
    ratios = Float64[]
    ke = NaN
    for lm in lams
        lm == 0.0 && continue
        c = get(vc, lm, NaN)
        if isfinite(c) && isfinite(v0)
            push!(ratios, c / v0)
            ke = (1.0 - c / v0) / lm^2
        else
            push!(ratios, NaN)
        end
    end
    return v0, ke, ratios
end

groups = Dict{Tuple{String, Int}, Vector{Any}}()
meta = Dict{Tuple{String, Int}, Any}()
for fn in ARGS
    isfile(fn) || (println("missing: ", fn); continue)
    d = load(fn)
    data = haskey(d, "data") ? d["data"] : d
    haskey(data, "rows") || continue
    key = (String(data["pot"]), Int(data["L"]))
    push!(get!(groups, key, Any[]), data["rows"]...)
    meta[key] = data
end
isempty(groups) && (println("no input files matched"); exit())

for key in sort(collect(keys(groups)))
    pot, L = key
    rows = groups[key]; rmax = meta[key]["rmax"]
    lams = sort(unique([r.lam for r in rows]))

    seen = Tuple{Int, Int}[]
    for (a, b) in FRACS
        lo = max(4, round(Int, a * L)); hi = round(Int, b * L)
        (hi > lo + 4 && hi <= rmax && !((lo, hi) in seen)) && push!(seen, (lo, hi))
    end
    for w in ABSW
        (w[2] <= rmax && !(w in seen)) && push!(seen, w)
    end
    sort!(seen)

    println()
    println("="^100)
    @printf("### pot=%s   L=%d   rmax=%d   lams=%s\n", pot, L, rmax, string(lams))
    println("  ANCHOR: Vc(0) must be 2t = 2.0000 exactly.  '!' = misses by >1%,")
    println("  and a kappa from a flagged row is not a measurement.")

    println("\n-- TABLE A: window scan, omega chosen by residual --")
    @printf("%-10s %-7s %8s %5s", "window", "omega", "Vc(0)", "flag")
    for lm in lams
        lm == 0.0 && continue
        @printf(" %7.2f", lm)
    end
    @printf(" %10s %8s\n", "kappa_eff", "resid")

    good = Any[]
    for w in seen
        for mode in [-1.0, 0.0]
            vc, om, res = solve(rows, lams, w, mode)
            v0, ke, ratios = rowstr(vc, lams)
            flag = isnan(v0) ? "?" : (abs(v0 / 2.0 - 1.0) > 0.01 ? "!" : ".")
            lab = mode < 0 ? (isfinite(om) ? @sprintf("%.2f", om) : "-") : "pure"
            @printf("%-10s %-7s %8.4f %5s", @sprintf("(%d,%d)", w[1], w[2]),
                    lab, v0, flag)
            for c in ratios
                @printf(" %7.4f", c)
            end
            if isfinite(ke)
                @printf(" %10.4f %8s\n", ke, isnan(res) ? "-" : @sprintf("%.4f", res))
                flag == "." && mode < 0 && push!(good, (ke = ke, v0 = v0, w = w))
            else
                @printf(" %10s %8s\n", "-", isnan(res) ? "-" : @sprintf("%.4f", res))
            end
        end
    end

    if isempty(good)
        println("\n  NO ROW PASSES THE ANCHOR -- do not quote a kappa from this data.")
    else
        kes = [g.ke for g in good]
        m = sum(kes) / length(kes)
        s = sqrt(sum((kes .- m) .^ 2) / length(kes))
        @printf("\n  %d anchor-passing rows: kappa_eff = %.4f +/- %.4f (rms), range %.4f..%.4f\n",
                length(kes), m, s, minimum(kes), maximum(kes))
    end

    # Table B: omega calibrated on the known anchor, at ONE window
    wb = seen[argmin([abs(w[2] / L - 0.33) + abs(w[1] / L - 0.10) for w in seen])]
    println("\n-- TABLE B: omega calibrated on Vc(0) = 2 exactly, window (", wb[1], ",", wb[2], ") --")
    @printf("%-7s %8s %6s", "omega", "Vc(0)", "d/2")
    for lm in lams
        lm == 0.0 && continue
        @printf(" %7.2f", lm)
    end
    @printf(" %10s\n", "kappa_eff")
    bestrow = (dev = Inf, om = NaN, ke = NaN, v0 = NaN)
    for mode in [0.0; OMEGAS]
        vc, _, _ = solve(rows, lams, wb, mode)
        v0, ke, ratios = rowstr(vc, lams)
        lab = mode == 0.0 ? "pure" : @sprintf("%.2f", mode)
        dev = isnan(v0) ? Inf : abs(v0 / 2.0 - 1.0)
        @printf("%-7s %8.4f %6s", lab, v0, isnan(v0) ? "?" : @sprintf("%+.3f", v0 / 2.0 - 1.0))
        for c in ratios
            @printf(" %7.4f", c)
        end
        @printf(" %10s\n", isfinite(ke) ? @sprintf("%.4f", ke) : "-")
        dev < bestrow.dev && isfinite(ke) && (bestrow = (dev = dev, om = mode, ke = ke, v0 = v0))
    end
    if isfinite(bestrow.ke)
        @printf("\n  anchor-calibrated: omega = %.2f, Vc(0) = %.4f, kappa_eff = %.4f\n",
                bestrow.om, bestrow.v0, bestrow.ke)
    end
end

println()
println("Reading:")
println("  Table A answers 'is the window still a problem?'.  Table B answers")
println("  'what is kappa once the last free choice is fixed by an exact number?'.")
println("  If Table B's omega is at the edge of the scanned list, extend OMEGAS.")
println("  If Table A's spread is still >3% at passing rows, the correction form")
println("  is wrong (try two correction terms) and kappa is NOT yet a measurement.")
