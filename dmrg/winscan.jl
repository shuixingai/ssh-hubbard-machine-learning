# winscan.jl -- re-fit 2K with SEVERAL fit windows from the saved C(r)
#
# spinless_tv2.jl saved only the fitted 2K, with the window r in [5, min(22,L/3)]
# baked in.  That left one uncontrolled systematics: moving the window from
# [5,16] to [5,21] moved kappa by 10%, which is the same size as the gap to
# 2/pi.  This script redoes the fit offline from the raw correlation function so
# the window dependence can be measured instead of guessed.
#
# usage:  julia --project=. winscan.jl tv3_bond_L80_*.jld2
#         julia --project=. winscan.jl tv3_inc_L48_*.jld2 tv3_com_L48_*.jld2
#
# One file per lam (the engine writes tv3_<pot>_L<L>_lam<lam>.jld2), so files
# are merged by (pot, L) before anything is fitted.
#
# For each (pot, L) it prints, per window:
#   V_c(0), V_c at each nonzero lam, and the two-term fit
#       1 - ratio = c1*lam + c2*lam^2
# The SITE control is read off c1 vs c2:
#   bond / inc  ->  |c1| << |c2|   (quadratic: spectator theorem, gate 11.13)
#   com         ->  |c1| ~ |c2|    (linear: commensurate, q = 2k_F, probe alive)
# If com also comes out quadratic, the probe is blind and the A case is dead.

using JLD2, Printf, LinearAlgebra

const WINS = [(4, 12), (5, 16), (5, 21), (5, 22), (5, 26), (6, 30), (8, 34)]

function fit2K(C, rlo, rhi)
    rhi = min(rhi, length(C))
    rhi <= rlo && return NaN
    rs = Int[]; cs = Float64[]
    for r in rlo:rhi
        push!(rs, r)
        push!(cs, (isodd(r) ? -1.0 : 1.0) * C[r])
    end
    cs = abs.(cs)
    ok = cs .> 1e-14
    count(ok) < 4 && return NaN
    x = log.(Float64.(rs[ok])); y = log.(Float64.(cs[ok]))
    n = length(x); mx = sum(x) / n; my = sum(y) / n
    den = sum((x .- mx) .^ 2)
    den == 0 && return NaN
    return -sum((x .- mx) .* (y .- my)) / den
end

function crossing(vs, avg)
    for i in 1:(length(vs) - 1)
        a = get(avg, vs[i], NaN); b = get(avg, vs[i + 1], NaN)
        (isnan(a) || isnan(b)) && continue
        if a >= 1.0 >= b
            return vs[i] + (vs[i + 1] - vs[i]) * (a - 1.0) / (a - b)
        end
    end
    return NaN
end

groups = Dict{Tuple{String, Int}, Vector{Any}}()
meta = Dict{Tuple{String, Int}, Any}()

for fn in ARGS
    isfile(fn) || (println("missing: ", fn); continue)
    d = load(fn)
    data = haskey(d, "data") ? d["data"] : d
    haskey(data, "rows") || (println("no rows in ", fn); continue)
    key = (String(data["pot"]), Int(data["L"]))
    push!(get!(groups, key, Any[]), data["rows"]...)
    meta[key] = data
end

isempty(groups) && (println("no input files matched"); exit())

for key in sort(collect(keys(groups)))
    pot, L = key
    rows = groups[key]
    data = meta[key]
    rmax = data["rmax"]
    lams = sort(unique([r.lam for r in rows]))
    phis = sort(unique([r.phi for r in rows]))

    println()
    println("="^104)
    @printf("### pot=%s   L=%d   rmax=%d   nlam=%d   nphi=%d   ndim=%d   nsweeps=%d\n",
            pot, L, rmax, length(lams), length(phis),
            haskey(data, "maxdim") ? data["maxdim"] : 0,
            haskey(data, "nsweeps") ? data["nsweeps"] : 0)
    @printf("%-10s %8s", "window", "Vc(0)")
    for lm in lams
        lm == 0.0 && continue
        @printf(" %7.2f", lm)
    end
    @printf(" %9s %9s %8s %7s\n", "c1", "c2", "resid", "|c1/c2|")

    summary = Any[]

    for w in WINS
        w[2] > rmax && continue
        vc = Dict{Float64, Float64}()
        for lm in lams
            acc = Dict{Float64, Vector{Float64}}()
            for r in rows
                r.lam == lm || continue
                push!(get!(acc, r.V, Float64[]), fit2K(r.C, w[1], w[2]))
            end
            vs = sort(collect(keys(acc)))
            avg = Dict{Float64, Float64}()
            for V in vs
                v = filter(isfinite, acc[V])
                isempty(v) || (avg[V] = sum(v) / length(v))
            end
            isempty(avg) || (vc[lm] = crossing(vs, avg))
        end
        v0 = get(vc, 0.0, NaN)
        # a window that runs past L/3 is inside the finite-size regime: keep it
        # visible (that is the point of the scan) but mark it.
        mark = w[2] > div(L, 3) ? "*" : " "
        @printf("(%2d,%2d)%-1s %8.4f", w[1], w[2], mark, v0)
        for lm in lams
            lm == 0.0 && continue
            @printf(" %7.4f", get(vc, lm, NaN) / v0)
        end
        xs = Float64[]; ys = Float64[]
        for lm in lams
            lm == 0.0 && continue
            c = get(vc, lm, NaN)
            (isnan(v0) || isnan(c)) && continue
            push!(xs, lm); push!(ys, 1.0 - c / v0)
        end
        if length(xs) >= 2
            A = hcat(xs, xs .^ 2)
            co = A \ ys
            res = maximum(abs.(A * co .- ys))
            r12 = abs(co[2]) > 1e-12 ? abs(co[1]) / abs(co[2]) : Inf
            @printf(" %9.4f %9.4f %8.4f %7.3f\n", co[1], co[2], res, r12)
            push!(summary, (w = w, c1 = co[1], c2 = co[2], v0 = v0))
        else
            @printf(" %9s %9s %8s %7s\n", "-", "-", "-", "-")
        end
    end

    if !isempty(summary)
        c2s = [s.c2 for s in summary]
        c1s = [abs(s.c1) for s in summary]
        m2 = sum(c2s) / length(c2s)
        @printf("\n  c2 (=kappa) over %d windows : min %.4f   max %.4f   spread %.1f%%\n",
                length(c2s), minimum(c2s), maximum(c2s),
                100 * (maximum(c2s) - minimum(c2s)) / abs(m2))
        @printf("  |c1| over the same windows           : min %.4f   max %.4f\n",
                minimum(c1s), maximum(c1s))
        @printf("  |c1|/|c2| averaged                   : %.3f\n",
                (sum(c1s) / length(c1s)) / abs(m2))
    end
end

println()
println("Reading:")
println("  c2 is the lam^2 coefficient, c1 the lam^1 one.")
println("  A LINEAR c1 means the modulation reaches the order parameter at")
println("  leading order (q matches 2k_F).  c1 ~ 0 with c2 finite means it is a")
println("  spectator to first order -- which is what gate 11.13 predicts for BOTH")
println("  bond and inc, and what com must NOT do.")
println("  If the c2 spread across windows is larger than the effect you want to")
println("  claim, that number is not yet a measurement.")
println("  If a window prints Vc(0) = NaN, that window is outside the saved rmax")
println("  or the crossing fell out of the V grid -- re-run with a shifted --Vc.")
