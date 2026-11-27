# kbar.jl -- anchor-calibrated kappa for SEVERAL lambda, grouped by alpha
#
# WHY THIS EXISTS
#   Two pipelines now disagree on the same physics:
#     fixed 4-window average (alphak.jl)      -> kappa ~ 0.710
#     single window (5,22) (spinless_tv2.jl)  -> kappa ~ 0.633
#   The gap is 12%, which is 20x the 0.6% needed to decide 2/pi.  Arguing about
#   which pipeline "feels right" is not a method.  There is one constraint that
#   is not a convention:  V_c(lam=0) = 2t = 2  exactly.
#
#   win2d.jl already used it, but required length(nz) == 1, so it only ever ran
#   at lam = 0.85 -- outside the lam^2 regime.  This script generalises it to
#   any number of lambda, and keys every group by (pot, L, alpha) so two alpha
#   values are NEVER averaged together.
#
# WHAT IT DOES
#   2D window scan (rlo, rhi).  For each window it computes Vc(lam) for every
#   lam in the files, phi-averaged first.  Then it keeps only the cells with
#   |Vc(0)/2 - 1| <= tol and reads kappa_eff(lam) = (1 - Vc(lam)/Vc(0))/lam^2
#   off those cells.  If the anchor locus is empty, no kappa may be quoted and
#   the script says so.
#
#   Two diagnostics that the fixed-window average cannot give:
#     (a) per-window consistency between lam=0.3 and lam=0.5 -- if the lam^2 law
#         holds, kappa_eff must be the same at both; if a window only agrees
#         after being averaged, the drift is being hidden;
#     (b) PAIRED alpha comparison on the windows the two groups share.  The
#         window bias is identical in both members of a pair, so the difference
#         is free of it.  That is the clean P1 test.
#
# usage:
#   julia --project=. kbar.jl tv3_bond_L80_lam0.0*.jld2 tv3_bond_L80_lam0.3*.jld2 \
#                            tv3_bond_L80_lam0.5*.jld2
#   (passing both alpha values in ONE call enables the paired comparison)
#
# Reading:
#   If the anchor locus is a handful of windows and kappa_eff is stable on it,
#   that number is a measurement and the fixed-window value is the wrong one.
#   If kappa_eff still spans > 10% on the anchor locus, the 2K estimator cannot
#   produce kappa at all and A must change observable (not window).

using JLD2, Printf, LinearAlgebra

const RLO     = 5:14
const RHI     = 14:2:38
const ANCH    = 2.0             # V_c(0) = 2t exactly
const TOLS    = (0.002, 0.005, 0.010)
const MAXROWS = 18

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

# V_c for one lam on one window; phi is averaged BEFORE the crossing, because
# each phi is a separate chain and 2K is not linear in it.
function vcof(rows, lam, rlo, rhi)
    acc = Dict{Float64, Vector{Float64}}()
    for r in rows
        r.lam == lam || continue
        push!(get!(acc, r.V, Float64[]), fit2K(r.C, rlo, rhi))
    end
    isempty(acc) && return NaN
    vs = sort(collect(keys(acc)))
    avg = Dict{Float64, Float64}()
    for V in vs
        v = filter(isfinite, acc[V])
        isempty(v) || (avg[V] = sum(v) / length(v))
    end
    return crossing(vs, avg)
end

# ---------------------------------------------------------------- load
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

results = Dict{Tuple{String, Int, Float64}, Dict{Tuple{Int, Int}, Dict{Float64, Float64}}}()
info    = Dict{Tuple{String, Int, Float64}, Vector{Float64}}()

# ---------------------------------------------------------------- per group
for key in sort(collect(keys(groups)))
    pot, L, beta = key
    rows = groups[key]; data = meta[key]
    rmax = Int(data["rmax"])
    lams = sort(unique([Float64(r.lam) for r in rows]))
    nz   = [l for l in lams if l != 0.0]
    vmin = minimum([Float64(r.V) for r in rows])
    vmax = maximum([Float64(r.V) for r in rows])
    info[key] = [vmin, vmax]

    println()
    println("="^104)
    @printf("### pot=%s  L=%d  alpha=%.6f  lams=%s  rmax=%d  V in [%.3f, %.3f]\n",
            pot, L, beta, string(lams), rmax, vmin, vmax)

    if !(0.0 in lams)
        println("  no lam=0 rows -> anchor cannot be checked -> no kappa is printed.")
        continue
    end
    if isempty(nz)
        println("  only lam=0 -> nothing to fit.")
        continue
    end

    tab = Dict{Tuple{Int, Int}, Dict{Float64, Float64}}()
    for rlo in RLO, rhi in RHI
        (rhi <= rmax && rhi > rlo + 5) || continue
        vc = Dict{Float64, Float64}()
        for lam in lams
            v = vcof(rows, lam, rlo, rhi)
            isfinite(v) && (vc[lam] = v)
        end
        isempty(vc) || (tab[(rlo, rhi)] = vc)
    end
    results[key] = tab

    if isempty(tab)
        println("  no window produced a crossing (V grid does not bracket 2K=1).")
        continue
    end

    # how far off is the best window?  (printed even if no tol is met)
    best = (Inf, (0, 0))
    for k in keys(tab)
        haskey(tab[k], 0.0) || continue
        d = abs(tab[k][0.0] / ANCH - 1.0)
        d < best[1] && (best = (d, k))
    end
    @printf("  best anchor cell: window (%d,%d)  Vc(0)=%.4f  |dev|=%.2f%%\n",
            best[2][1], best[2][2], get(tab[best[2]], 0.0, NaN), 100 * best[1])

    for tol in TOLS
        good = Tuple{Int, Int}[]
        for k in keys(tab)
            vc = tab[k]
            haskey(vc, 0.0) || continue
            abs(vc[0.0] / ANCH - 1.0) <= tol || continue
            all(haskey(vc, l) for l in nz) || continue
            push!(good, k)
        end
        sort!(good)
        @printf("\n  ANCHOR |Vc(0)/2 - 1| <= %.3f :  %d window(s)", tol, length(good))
        isempty(good) && (println("  -> no kappa"); continue)
        println()
        @printf("  %-9s %8s", "window", "Vc(0)")
        for l in nz
            @printf("  k(%.2f) ", l)
        end
        println()
        shown = 0
        for k in good
            shown += 1
            if shown > MAXROWS
                println("    ... (", length(good) - MAXROWS, " more)")
                break
            end
            vc = tab[k]
            @printf("  (%2d,%2d)   %8.4f", k[1], k[2], vc[0.0])
            for l in nz
                @printf(" %8.4f", (1.0 - vc[l] / vc[0.0]) / l^2)
            end
            println()
        end
        for l in nz
            ks = [(1.0 - tab[k][l] / tab[k][0.0]) / l^2 for k in good]
            m = sum(ks) / length(ks)
            s = sqrt(sum((ks .- m) .^ 2) / length(ks))
            @printf("  -> k(%.2f) on anchor locus: %.4f +/- %.4f   range %.4f..%.4f  spread %.1f%%\n",
                    l, m, s, minimum(ks), maximum(ks),
                    100 * (maximum(ks) - minimum(ks)) / abs(m))
        end
        if length(nz) >= 2
            ds = [abs((1.0 - tab[k][nz[1]] / tab[k][0.0]) / nz[1]^2 -
                      (1.0 - tab[k][nz[end]] / tab[k][0.0]) / nz[end]^2) for k in good]
            @printf("  -> |k(%.2f) - k(%.2f)| per window: mean %.4f  max %.4f   (lam^2 law: should be ~0)\n",
                    nz[1], nz[end], sum(ds) / length(ds), maximum(ds))
        end
    end
end

# ---------------------------------------------------------------- paired alpha
lk = sort(collect(keys(results)))
# NOTE: `pairs` is a Base function name.  At top level a `for` loop is a soft
# scope, so `pairs += 1` there is read as a NEW LOCAL, not the global -- which
# is exactly the UndefVarError that killed the first run.  A Ref sidesteps the
# whole soft-scope rule: we mutate the contents, never rebind the name.
npaired = Ref(0)
for i in 1:length(lk), j in (i + 1):length(lk)
    k1 = lk[i]; k2 = lk[j]
    (k1[1] == k2[1] && k1[2] == k2[2]) || continue
    npaired[] += 1
    println()
    println("="^104)
    @printf("### PAIRED alpha test  pot=%s  L=%d  alpha %.6f vs %.6f\n", k1[1], k1[2], k1[3], k2[3])
    println("  Window bias is identical inside a pair, so the DIFFERENCE is clean.")
    println("  If the difference is ~0, kappa belongs to the modulation amplitude,")
    println("  not to its wavevector.  If it is systematic, it does not.")
    common = sort(collect(intersect(keys(results[k1]), keys(results[k2]))))
    isempty(common) && (println("  no common window"); continue)
    lams1 = sort(collect(keys(first(values(results[k1])))))
    nz1 = [l for l in lams1 if l != 0.0]
    @printf("  %-9s", "window")
    for l in nz1
        @printf("  dk(%.2f) ", l)
    end
    println()
    shown = 0
    acc = Dict{Float64, Vector{Float64}}()
    for k in common
        a = results[k1][k]; b = results[k2][k]
        (haskey(a, 0.0) && haskey(b, 0.0)) || continue
        (abs(a[0.0] / ANCH - 1.0) <= 0.005 && abs(b[0.0] / ANCH - 1.0) <= 0.005) || continue
        shown += 1
        if shown > MAXROWS
            println("    ...")
            break
        end
        @printf("  (%2d,%2d)  ", k[1], k[2])
        for l in nz1
            (haskey(a, l) && haskey(b, l)) || (@printf("     %8s", "-"); continue)
            d = (1.0 - a[l] / a[0.0]) / l^2 - (1.0 - b[l] / b[0.0]) / l^2
            @printf(" %8.4f", d)
            push!(get!(acc, l, Float64[]), d)
        end
        println()
    end
    if shown == 0
        println("  no window where BOTH groups hit the anchor to 0.5% -> not comparable")
    else
        for l in sort(collect(keys(acc)))
            v = acc[l]
            m = sum(v) / length(v)
            s = sqrt(sum((v .- m) .^ 2) / length(v))
            @printf("  -> dk(%.2f) over %d paired windows: mean %+.4f  rms %.4f\n",
                    l, length(v), m, s)
        end
    end
end
npaired[] == 0 && (println("\n(only one alpha group given -- paired test not run)"))

println()
println("Reading:")
println("  k(lam) = (1 - Vc(lam)/Vc(0))/lam^2 on windows that reproduce Vc(0)=2.")
println("  That anchor is exact, so a window that misses it is not calibrated --")
println("  it is not 'another convention', it is wrong.")
println("  If the anchor locus is empty for every tol, the 2K estimator cannot")
println("  reach the anchor at this L and no kappa should be quoted from it.")
