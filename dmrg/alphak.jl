# alphak.jl -- is kappa dependent on alpha?  (prediction P1 of the step-0 note)
#
# WHY
#   The step-0 derivation says the O(lam^2) coefficient comes from the q_m - q_m
#   = 0 channel, whose size is set by <cos^2> = 1/2 and therefore does NOT depend
#   on alpha.  All alpha dependence has to enter through lattice-scale (q_m a)
#   effects, and q_m a = 2 pi alpha is not small (3.9 for the golden mean), so
#   "weakly dependent" is a prediction, not a theorem.
#   If kappa comes out the same for two incommensurate alphas to within the
#   window systematic, the coefficient is a property of the modulation and not
#   of its wavevector -- that is a much stronger statement for the paper.
#   If kappa moves, the leading contribution is not short-distance and the
#   step-0 note has to be revised.
#
# usage: julia --project=. alphak.jl tv3_bond_L80_lam*.jld2
#        julia --project=. alphak.jl tv3_bond_L80_lam*.jld2 tv3_bond_L80_lam*_a*.jld2
#
# Files are grouped by the STORED BETA, not by the file name, so a golden-mean
# run and a sqrt(2)-1 run never get mixed into one crossing fit.

using JLD2, Printf, LinearAlgebra

const WINS = [(8, 26), (10, 26), (5, 22), (6, 24)]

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
        a >= 1.0 >= b && return vs[i] + (vs[i + 1] - vs[i]) * (a - 1.0) / (a - b)
    end
    return NaN
end

groups = Dict{Tuple{String, Int, Float64}, Vector{Any}}()
meta = Dict{Tuple{String, Int, Float64}, Any}()
for fn in ARGS
    isfile(fn) || (println("missing: ", fn); continue)
    d = load(fn)
    data = haskey(d, "data") ? d["data"] : d
    haskey(data, "rows") || continue
    key = (String(data["pot"]), Int(data["L"]), round(Float64(data["BETA"]); digits = 8))
    push!(get!(groups, key, Any[]), data["rows"]...)
    meta[key] = data
end
isempty(groups) && (println("no input files matched"); exit())

result = Dict{Tuple{String, Int, Float64}, Dict{Float64, Float64}}()

for key in sort(collect(keys(groups)))
    pot, L, beta = key
    rows = groups[key]; rmax = meta[key]["rmax"]
    lams = sort(unique([r.lam for r in rows]))
    wins = [w for w in WINS if w[2] <= rmax && w[2] > w[1] + 4]
    isempty(wins) && (wins = [(5, min(16, rmax))])

    vc = Dict{Float64, Float64}()
    for lm in lams
        acc = Dict{Float64, Vector{Float64}}()
        for r in rows
            abs(r.lam - lm) < 1e-12 || continue
            for w in wins
                k = fit2K(r.C, w[1], w[2])
                isfinite(k) && push!(get!(acc, r.V, Float64[]), k)
            end
        end
        vs = sort(collect(keys(acc)))
        avg = Dict{Float64, Float64}()
        for V in vs
            v = filter(isfinite, acc[V])
            isempty(v) || (avg[V] = sum(v) / length(v))
        end
        isempty(avg) || (vc[lm] = crossing(vs, avg))
    end
    result[key] = vc

    v0 = get(vc, 0.0, NaN)
    println()
    println("="^88)
    @printf("### pot=%s  L=%d  alpha=%.6f  lams=%s  windows=%d\n",
            pot, L, beta, string(lams), length(wins))
    @printf("%-7s %10s %10s %12s\n", "lam", "V_c", "ratio", "kappa_eff")
    @printf("%-7.2f %10.4f %10.4f %12s\n", 0.0, v0, 1.0, "-")
    small = Float64[]
    for lm in lams
        abs(lm) < 1e-12 && continue
        c = get(vc, lm, NaN)
        if !isnan(c) && !isnan(v0)
            ke = (1.0 - c / v0) / lm^2
            @printf("%-7.2f %10.4f %10.4f %12.4f\n", lm, c, c / v0, ke)
            lm <= 0.5 && push!(small, ke)
        else
            @printf("%-7.2f %10s %10s %12s\n", lm, "-", "-", "-")
        end
    end
    if !isempty(small)
        @printf("  asymptotic kappa (lam <= 0.5): %.4f  (n=%d)\n",
                sum(small) / length(small), length(small))
    else
        println("  no lam <= 0.5 crossing -- this group cannot give the asymptotic kappa")
    end
end

# cross-alpha comparison, same (pot, L), different beta
bypl = Dict{Tuple{String, Int}, Vector{Float64}}()
for (pot, L, beta) in keys(result)
    push!(get!(bypl, (pot, L), Float64[]), beta)
end
for (pot, L) in sort(collect(keys(bypl)))
    betas = sort(bypl[(pot, L)])
    length(betas) < 2 && continue
    alllam = sort(unique(vcat([[l for l in keys(result[(pot, L, b)]) if l != 0.0]
                               for b in betas]...)))
    println()
    println("="^88)
    @printf("### ALPHA COMPARISON  pot=%s  L=%d\n", pot, L)
    @printf("%-7s", "lam")
    for b in betas
        @printf(" %14s", @sprintf("a=%.4f", b))
    end
    println()
    for lm in alllam
        @printf("%-7.2f", lm)
        for b in betas
            vc = result[(pot, L, b)]
            v0 = get(vc, 0.0, NaN)
            c = get(vc, lm, NaN)
            if isnan(v0) || isnan(c)
                @printf(" %14s", "-")
            else
                @printf(" %14.4f", (1.0 - c / v0) / lm^2)
            end
        end
        println()
    end
    println("  Read the columns: if kappa is the same for both alphas to within")
    println("  the window spread (~5-10%), the coefficient belongs to the")
    println("  modulation, not to its wavevector.  If it moves, it does not.")
end
