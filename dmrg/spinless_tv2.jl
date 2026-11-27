# spinless_tv2.jl -- (a) REFINE V_c(lam) for the spinless bond-modulated t-V chain
#
# Same model / same estimator as spinless_tv.jl (XXZ mapping, 2K from the
# staggered Sz correlation, BKT point at 2K = 1).  Differences:
#   * L is an argument (48 / 64 / 80) -> size check
#   * the V grid is DENSE (0.1) and placed LOCALLY around the predicted crossing
#   * the crossing is interpolated IN THE SCRIPT and kappa is fitted at the end
#   * a lam^4 term is fitted too, to see whether the lam=0.85 point breaks lam^2
#
# usage: julia --project=. spinless_tv2.jl <L> [maxdim] [nsweeps] [smoke]
#   e.g. julia --project=. spinless_tv2.jl 64 400 12
#
# Reading the output:
#   "2K > 1" = metallic side, "2K < 1" = CDW side;  V_c is where 2K crosses 1.
#   CHI-CAPPED anywhere near the crossing => that point is unusable, raise nsweeps.
#   Do NOT put V = 0 in the grid (the exact correlation vanishes on every even r).

using ITensors, ITensorMPS, Printf, LinearAlgebra

L       = parse(Int, ARGS[1])
chiend  = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 400
nsweeps = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 12
const SMOKE = length(ARGS) >= 4 && ARGS[4] == "smoke"

const T = 1.0
const BETA = (sqrt(5.0) - 1.0) / 2.0
const K0 = 0.64            # only used to PLACE the V grid, never as a fit input
const DV = 0.1
cutoff = 1e-10
noise0 = 1e-5

lams = SMOKE ? [0.0, 0.5] : [0.0, 0.3, 0.5, 0.7, 0.85]
phis = SMOKE ? [0.0] : [0.0, pi/2]
nV   = SMOKE ? 3 : 9

maxdim = sort(unique(round.(Int, [max(40, chiend / 8), max(60, chiend / 2), chiend])))

hopping(n, lam, phi) = T * (1.0 + lam * cos(2pi * BETA * n + phi))
vpred(lam) = 2.0 * (1.0 - K0 * lam^2)

function vgrid(lam)
    c = vpred(lam)
    vs = [round(c + d * DV; digits = 2) for d in (-div(nV, 2)):div(nV, 2)]
    return filter(v -> v > 0.05, vs)
end

function fit2K(psi)
    rlo = 5
    rhi = min(22, div(L, 3))
    rhi <= rlo && return NaN
    Z = correlation_matrix(psi, "Sz", "Sz")
    rs = Int[]; cs = Float64[]
    for r in rlo:rhi
        acc = 0.0
        for i in 1:L-r
            acc += Z[i, i+r]
        end
        acc /= (L - r)
        push!(rs, r); push!(cs, (isodd(r) ? -1.0 : 1.0) * acc)
    end
    cs = abs.(cs)
    ok = cs .> 1e-14
    count(ok) < 4 && return NaN
    x = log.(Float64.(rs[ok])); y = log.(cs[ok])
    n = length(x); mx = sum(x)/n; my = sum(y)/n
    return -sum((x .- mx) .* (y .- my)) / sum((x .- mx).^2)
end

sites = siteinds("S=1/2", L; conserve_qns = true)
@printf("L=%d  maxdim=%s  nsweeps=%d  cutoff=%g  beta=%.10f\n", L, maxdim, nsweeps, cutoff, BETA)

Vc   = Dict{Float64, Float64}()
allK = Dict{Tuple{Float64, Float64}, Float64}()

for lam in lams
    vs = vgrid(lam)
    @printf("\n--- lam=%.2f   V grid = %s   (grid placed around V_c=%.3f)\n", lam, string(vs), vpred(lam))
    acc = Dict{Float64, Float64}()
    for phi in phis
        psi = nothing
        for V in vs
            H = OpSum()
            for n in 1:L-1
                tn = hopping(n, lam, phi)
                add!(H, -tn, "S+", n, "S-", n+1)
                add!(H, -tn, "S-", n, "S+", n+1)
                add!(H, V, "Sz", n, "Sz", n+1)
            end
            psi0 = psi === nothing ? productMPS(sites, [isodd(n) ? "Up" : "Dn" for n in 1:L]) : psi
            noise = [noise0 * 0.1^(s-1) for s in 1:nsweeps]
            E, psi = dmrg(MPO(H, sites), psi0; nsweeps = nsweeps, maxdim = maxdim,
                          cutoff = cutoff, noise = noise, outputlevel = 0)
            chi = maxlinkdim(psi)
            tk = fit2K(psi)
            @printf("  phi=%.3f V=%.2f  E0=%16.8f  chi=%4d  2K=%8.4f%s\n",
                    phi, V, E, chi, tk, chi >= maxdim[end] ? "   CHI-CAPPED" : "")
            acc[V] = get(acc, V, 0.0) + tk / length(phis)
            allK[(lam, V)] = acc[V]
        end
    end
    vc = NaN
    for i in 1:length(vs)-1
        a = acc[vs[i]]; b = acc[vs[i+1]]
        (isnan(a) || isnan(b)) && continue
        if a >= 1.0 >= b
            vc = vs[i] + DV * (a - 1.0) / (a - b)
            break
        end
    end
    Vc[lam] = vc
    @printf("  => phi-averaged 2K: %s\n", string([round(acc[V]; digits = 4) for V in vs]))
    @printf("  => lam=%.2f   V_c = %.4f\n", lam, vc)
    if isnan(vc)
        @printf("  !!! NO CROSSING IN THIS WINDOW for lam=%.2f -- the 2K = 1 crossing\n", lam)
        @printf("  !!! is outside [%.2f, %.2f].  Re-run this lam with a shifted grid.\n", vs[1], vs[end])
    end
end

println("\n", "="^78)
@printf("=== L=%d :  V_c(lam) and the lambda-scaling ===\n", L)
@printf("%-6s %10s %10s %14s\n", "lam", "V_c", "ratio", "1-ratio")
v0 = get(Vc, 0.0, NaN)
for lam in lams
    @printf("%-6.2f %10.4f %10.4f %14.4f\n", lam, Vc[lam], Vc[lam]/v0, 1.0 - Vc[lam]/v0)
end

if !isnan(v0)
    xs = Float64[]; ys = Float64[]
    for lam in lams
        (lam == 0.0 || isnan(Vc[lam])) && continue
        push!(xs, lam^2); push!(ys, 1.0 - Vc[lam]/v0)
    end
    if !isempty(xs)
        kap = sum(xs .* ys) / sum(xs .* xs)
        println()
        @printf("kappa (pure lam^2 fit) = %.4f\n", kap)
        for j in eachindex(xs)
            @printf("   lam^2=%.4f   measured=%.4f   fit=%.4f   resid=%+.4f\n",
                    xs[j], ys[j], kap*xs[j], ys[j] - kap*xs[j])
        end
        if length(xs) >= 3
            co = hcat(xs, xs.^2) \ ys
            @printf("lam^2 + lam^4 fit:  kappa = %.4f   d = %+.4f\n", co[1], co[2])
        end
        println()
        println("2/pi = 0.6366 (a candidate value; numerology until derived)")
    end
end
