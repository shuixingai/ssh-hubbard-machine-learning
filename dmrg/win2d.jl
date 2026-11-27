# win2d.jl -- fix the WINDOW (not omega) by demanding the exact anchor
#
# WHAT WENT WRONG WITH wincorr.jl
#   The 3-term fit log S = a - 2K log r + c r^(-omega) came back with resid
#   ~0.17 on real data (0.0000 on synthetic), omega jumping between 1.1 and 3.0
#   and landing on the boundary -- and at lam=0.85 it stopped finding a crossing
#   at all.  That is not a tuning problem, it is a wrong model.
#
#   WHY.  Bond modulation at q_m = 2 pi beta puts charge response at
#   2k_F +- q_m, so the density correlation contains cos(pi r) AND
#   cos((pi +- 2 pi beta) r).  After the stagger (-1)^r the second one becomes
#   cos(2 pi beta r) -- an oscillation with period 1/beta = 1.618 sites, i.e.
#   FASTER than the lattice.  abs() does not remove it.  So S(r) is not a
#   monotone power law in the modulated chain, and a monotone 1 + c r^(-omega)
#   correction cannot absorb it.  This script prints S(r) so that claim can be
#   checked by eye before anything else is believed.
#
# WHAT REPLACES IT
#   Do not add free parameters.  Remove one instead.  The window (rlo, rhi) is
#   the only knob left, and we own an EXACT number: V_c(lam=0) = 2t = 2.  So
#   scan the window in 2D, keep only the cells that reproduce the anchor, and
#   read kappa off those cells.  No convention, no fitted exponent, one exact
#   constraint.
#
#   The scan below already contains the evidence that this works: the pure
#   power law with window (10,26) gives V_c(0) = 2.0002, i.e. the anchor to
#   1e-4, at L = 80.  The question this script answers is whether kappa is the
#   SAME on every anchor-matching window.  If it is, kappa is a measurement.
#   If it is not, the 2K estimator cannot produce one and the A case needs a
#   different observable.
#
# usage: julia --project=. win2d.jl tv3_bond_L80_lam*.jld2

using JLD2, Printf, LinearAlgebra

const RLO = 5:14
const RHI = 14:2:34
const TOL = 0.004        # |Vc(0)/2 - 1| accepted as "anchor matched"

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

# returns (vc dict, V-index whose 2K is closest to 1, that V)
function solvepure(rows, lams, rlo, rhi)
    vc = Dict{Float64, Float64}()
    vnear = Dict{Float64, Float64}()
    for lm in lams
        acc = Dict{Float64, Vector{Float64}}()
        for r in rows
            r.lam == lm || continue
            push!(get!(acc, r.V, Float64[]), fit2K(r.C, rlo, rhi))
        end
        vs = sort(collect(keys(acc)))
        avg = Dict{Float64, Float64}()
        for V in vs
            v = filter(isfinite, acc[V])
            isempty(v) || (avg[V] = sum(v) / length(v))
        end
        isempty(avg) && continue
        vc[lm] = crossing(vs, avg)
        bn = Inf; bv = NaN
        for V in vs
            d = abs(get(avg, V, NaN) - 1.0)
            if isfinite(d) && d < bn
                bn = d; bv = V
            end
        end
        vnear[lm] = bv
    end
    return vc, vnear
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
    nz = [l for l in lams if l != 0.0]

    println()
    println("="^104)
    @printf("### pot=%s   L=%d   rmax=%d   lams=%s\n", pot, L, rmax, string(lams))
    println("  GRID 1: Vc(0).  The exact value is 2.0000 -- read the 2.000 contour.")
    println("  GRID 2: kappa_eff = (1 - Vc(lam)/Vc(0))/lam^2 on the same cells.")
    println("  A cell marked '.' has no crossing in the stored V grid.")

    gv = Dict{Tuple{Int, Int}, Float64}()
    gk = Dict{Tuple{Int, Int}, Float64}()
    for rlo in RLO, rhi in RHI
        (rhi <= rmax && rhi > rlo + 5) || continue
        vc, _ = solvepure(rows, lams, rlo, rhi)
        v0 = get(vc, 0.0, NaN)
        gv[(rlo, rhi)] = v0
        if isfinite(v0) && length(nz) == 1
            c = get(vc, nz[1], NaN)
            isfinite(c) && (gk[(rlo, rhi)] = (1.0 - c / v0) / nz[1]^2)
        end
    end

    hs = [h for h in RHI if any(haskey(gv, (l, h)) for l in RLO)]
    @printf("\n  %-6s", "rlo\\rhi")
    for h in hs
        @printf(" %5d", h)
    end
    println()
    for rlo in RLO
        any(haskey(gv, (rlo, h)) for h in hs) || continue
        @printf("  %-6d", rlo)
        for h in hs
            haskey(gv, (rlo, h)) || (@printf(" %5s", "-"); continue)
            v = gv[(rlo, h)]
            if isnan(v)
                @printf(" %5s", ".")
            elseif abs(v / 2.0 - 1.0) <= TOL
                @printf(" %5.3f", v)
            else
                @printf(" %5.2f", v)
            end
        end
        println()
    end

    @printf("\n  %-6s", "rlo\\rhi")
    for h in hs
        @printf(" %5d", h)
    end
    println()
    for rlo in RLO
        any(haskey(gk, (rlo, h)) for h in hs) || continue
        @printf("  %-6d", rlo)
        for h in hs
            if haskey(gk, (rlo, h))
                @printf(" %5.3f", gk[(rlo, h)])
            else
                @printf(" %5s", ".")
            end
        end
        println()
    end

    good = [(k, gk[k]) for k in keys(gk) if haskey(gv, k) && isfinite(gv[k]) &&
            abs(gv[k] / 2.0 - 1.0) <= TOL]
    if isempty(good)
        println("\n  NO WINDOW matches the anchor to ", TOL, ".  The 2K estimator")
        println("  cannot be calibrated here -- do not quote a kappa.")
    else
        sort!(good, by = x -> x[1])
        ks = [g[2] for g in good]
        m = sum(ks) / length(ks)
        s = sqrt(sum((ks .- m) .^ 2) / length(ks))
        println("\n  ", length(good), " windows match the anchor:")
        shown = 0
        for (k, v) in good
            shown += 1
            shown > 15 && (println("    ... (", length(good) - 15, " more)"); break)
            @printf("    (%2d,%2d)  Vc(0)=%.4f  kappa_eff=%.4f\n", k[1], k[2], gv[k], v)
        end
        @printf("\n  kappa_eff on the anchor locus = %.4f +/- %.4f (rms), range %.4f..%.4f\n",
                m, s, minimum(ks), maximum(ks))
    end

    # --- S(r) diagnostic: is the staggered correlation monotone or oscillating?
    println("\n  S(r) = (-1)^r C(r) at the V nearest each crossing, window (10,26):")
    _, vnear = solvepure(rows, lams, 10, 26)
    rmaxp = min(24, rmax)
    @printf("  %-10s", "lam")
    for r in 1:rmaxp
        @printf(" %6d", r)
    end
    println()
    for lm in lams
        V = get(vnear, lm, NaN)
        isnan(V) && continue
        pick = nothing
        for r in rows
            (r.lam == lm && r.V == V) && (pick = r)
        end
        pick === nothing && continue
        @printf("  %-10.2f", lm)
        for r in 1:rmaxp
            @printf(" %6.3f", (isodd(r) ? -1.0 : 1.0) * pick.C[r])
        end
        println()
    end
    println("  monotone decay -> pure power law is the right form.")
    println("  sign flips at a period other than 2 -> the 2 pi beta component is there.")
end
