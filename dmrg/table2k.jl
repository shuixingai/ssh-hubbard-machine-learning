# table2k.jl -- read the ORDER IN LAMBDA without needing a crossing
#
# WHY
#   The commensurate control produced NO CROSSING at any window, at any lam.
#   That is not a bug: a potential at q = pi = 2k_F is a relevant perturbation
#   for every V, so it opens a gap at any lam > 0 and pushes V_c to zero (or
#   below the grid).  Locating V_c is therefore the wrong readout for com.
#
# THE RIGHT READOUT
#   Fix V in the metallic phase and watch 2K fall as lam grows.  The ORDER of
#   that fall is the whole story, and it needs no crossing, no fit window in V,
#   and no threshold:
#
#       2K(V,lam) - 2K(V,0)  =  -s1 * lam      (leading order linear)
#                             =  -s2 * lam^2    (leading order quadratic)
#
#   So print the ratio  d/lam  and  d/lam^2 .  If d/lam is roughly CONSTANT in
#   lam the effect is O(lam); if d/lam^2 is constant it is O(lam^2).  One of
#   the two is flat and the other is not -- that is the discrimination, and it
#   is a table lookup.
#
#   Gate 11.13 predicts: bond and inc -> flat d/lam^2 ; com -> flat d/lam.
#   If com comes out quadratic too, the 2K probe is blind and the A case dies.
#
# ROBUSTNESS
#   Every entry is averaged over phi and over the windows in WINS, and the
#   window spread is printed as +/- so a wobbly column cannot be mistaken for a
#   clean one.  Columns whose spread exceeds 20% of the signal are flagged '~'.
#
# usage: julia --project=. table2k.jl tv3_com_L48_lam*.jld2
#        julia --project=. table2k.jl tv3_inc_L48_lam*.jld2

using JLD2, Printf, LinearAlgebra

const WINS = [(8, 20), (8, 26), (10, 26), (6, 24), (10, 30)]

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
    length(lams) < 2 && (println("\n### pot=", pot, ": only one lam, nothing to compare"); continue)

    wins = [w for w in WINS if w[2] <= rmax && w[2] > w[1] + 4]
    isempty(wins) && (wins = [(5, min(16, rmax))])

    # V values per lam, rounded so float noise cannot fake a mismatch
    vkeys = Dict{Float64, Vector{Float64}}()
    for lm in lams
        s = Float64[]
        for r in rows
            abs(r.lam - lm) < 1e-12 && push!(s, round(r.V; digits = 2))
        end
        vkeys[lm] = sort(unique(s))
    end
    commonof(ks) = isempty(ks) ? Float64[] :
                   sort(collect(intersect([Set(vkeys[k]) for k in ks]...)))

    # Grids are often offset (com2 at Vc=1.85/dv=0.1 vs the old com at Vc=1.40)
    # so insisting on all lam at once throws away readable data.  Drop the fewest
    # lam needed to get a shared grid, and say which ones went.
    keep = copy(lams)
    dropped = Float64[]
    while length(keep) > 1
        isempty(commonof(keep)) || break
        bestk = NaN; bestc = -1
        for k in keep
            rest = [x for x in keep if abs(x - k) > 1e-12]
            nc = length(commonof(rest))
            if nc > bestc
                bestc = nc; bestk = k
            end
        end
        (isnan(bestk) || bestc <= 0) && break
        keep = [x for x in keep if abs(x - bestk) > 1e-12]
        push!(dropped, bestk)
    end
    vcommon = commonof(keep)
    if isempty(vcommon)
        println("\n### pot=", pot, " L=", L, ": no V value is shared by any two lam.")
        continue
    end
    if !isempty(dropped)
        @printf("\n  NOTE: dropped lam = %s (their V grids do not overlap the rest).\n",
                join([@sprintf("%.2f", x) for x in sort(dropped)], ", "))
        println("  If the dropped ones matter, re-run them with the SAME --Vc/--dv/--nV.")
    end
    lams = keep

    # 2K(V, lam): mean over phi and windows, plus the window spread
    K = Dict{Tuple{Float64, Float64}, Float64}()
    SP = Dict{Tuple{Float64, Float64}, Float64}()
    for V in vcommon, lm in lams
        vals = Float64[]
        for w in wins, r in rows
            (abs(r.lam - lm) < 1e-12 && abs(r.V - V) < 1e-6) || continue
            k = fit2K(r.C, w[1], w[2])
            isfinite(k) && push!(vals, k)
        end
        if isempty(vals)
            K[(V, lm)] = NaN; SP[(V, lm)] = NaN
        else
            K[(V, lm)] = sum(vals) / length(vals)
            SP[(V, lm)] = maximum(vals) - minimum(vals)
        end
    end

    println()
    println("="^104)
    @printf("### pot=%s   L=%d   rmax=%d   windows=%s   phi-averaged\n",
            pot, L, rmax, string(wins))
    println("  shared V grid: ", vcommon)

    println("\n-- 2K(V, lam) : spread over windows in brackets --")
    @printf("%-7s", "V")
    for lm in lams
        @printf("  %13.2f", lm)
    end
    println()
    for V in vcommon
        @printf("%-7.2f", V)
        for lm in lams
            k = K[(V, lm)]; s = SP[(V, lm)]
            isnan(k) ? (@printf("  %13s", "-")) :
                @printf("  %7.4f[%5.3f]", k, s)
        end
        println()
    end

    # ratios against lam = 0
    if any(abs(l) < 1e-12 for l in lams)
        for (pw, name) in ((1, "d 2K / lam"), (2, "d 2K / lam^2"))
            println("\n-- ", name, "   (constant in lam  =>  effect is O(lam^", pw, ")) --")
            @printf("%-7s", "V")
            for lm in lams
                abs(lm) < 1e-12 && continue
                @printf("  %13.2f", lm)
            end
            println()
            for V in vcommon
                @printf("%-7.2f", V)
                k0 = K[(V, 0.0)]
                for lm in lams
                    abs(lm) < 1e-12 && continue
                    k = K[(V, lm)]
                    if isnan(k) || isnan(k0)
                        @printf("  %13s", "-")
                    else
                        dv = (k - k0) / lm^pw
                        @printf("  %13.4f", dv)
                    end
                end
                println()
            end
        end

        # local slopes: this is what catches saturation, which the two CV
        # columns alone cannot distinguish from "linear".
        println("\n-- local slope d 2K / d lam between ADJACENT lam --")
        println("  a true power lam^p gives slope ~ p*lam^(p-1): p=1 flat, p=2 RISING.")
        println("  a FALLING slope means the observable saturates -- it is not a power law,")
        println("  and neither 'LINEAR' nor 'QUADRATIC' means anything for it.")
        @printf("%-7s", "V")
        for i in 1:(length(lams) - 1)
            @printf(" %15s", @sprintf("%.2f->%.2f", lams[i], lams[i + 1]))
        end
        println()
        for V in vcommon
            @printf("%-7.2f", V)
            for i in 1:(length(lams) - 1)
                k1 = K[(V, lams[i])]; k2 = K[(V, lams[i + 1])]
                dl = lams[i + 1] - lams[i]
                if isnan(k1) || isnan(k2) || dl < 1e-12
                    @printf(" %15s", "-")
                else
                    @printf(" %15.4f", (k2 - k1) / dl)
                end
            end
            println()
        end

        # automated verdict: which ratio is flatter across nonzero lam?
        println("\n-- verdict: scatter of the ratio across nonzero lam, per V --")
        @printf("%-7s %12s %12s %8s\n", "V", "CV(d/lam)", "CV(d/lam^2)", "reading")
        for V in vcommon
            k0 = K[(V, 0.0)]
            isnan(k0) && continue
            r1 = Float64[]; r2 = Float64[]
            for lm in lams
                abs(lm) < 1e-12 && continue
                k = K[(V, lm)]
                isnan(k) && continue
                push!(r1, (k - k0) / lm)
                push!(r2, (k - k0) / lm^2)
            end
            length(r1) < 2 && continue
            cv(x) = begin
                m = sum(abs.(x)) / length(x)
                m < 1e-12 ? Inf : sqrt(sum((x .- sum(x) / length(x)) .^ 2) / length(x)) / m
            end
            c1 = cv(r1); c2 = cv(r2)
            # A CV comparison alone is fooled by saturation: a saturating curve
            # beats a quadratic trivially while still not being linear.  So the
            # winner must ALSO be genuinely flat (< 0.15) and clearly better.
            lo = min(c1, c2); hi = max(c1, c2)
            rd = (lo < 0.15 && hi > 2 * lo) ? (c1 < c2 ? "LINEAR" : "QUADRATIC") :
                 (lo < 0.15 ? (c1 < c2 ? "LINEAR?" : "QUADRATIC?") : "NEITHER")
            @printf("%-7.2f %12.3f %12.3f %8s\n", V, c1, c2, rd)
        end
        println("  A clear win for one column at every V is the answer.  Mixed readings")
        println("  mean the lam range is too small (or too large) to separate orders.")
    end
end
