# spinless_tv3.jl -- engine for the WINDOW TEST (a) and the SITE CONTROL (step 1)
#
# Spinless fermions at half filling, XXZ form, 2K from the staggered Sz
# correlation, BKT point at 2K = 1.  q = 2 pi beta, beta = (sqrt(5)-1)/2.
#
#   --pot bond : t_n   = T (1 + lam cos(q n + phi))     OFF-diagonal (our A case)
#   --pot inc  : mu_j  = lam cos(q n + phi)   on Sz     diagonal, INCOMMENSURATE
#   --pot com  : mu_j  = lam (-1)^n           on Sz     diagonal, COMMENSURATE
#
# Why three: the spectator theorem (gate 11.13) says an incommensurate
# modulation at q != 2k_F cannot move an order parameter living at q_0 = 2k_F
# at leading order -- and that argument never mentions which channel the
# modulation sits in.  So inc should ALSO scale as lam^2.  The positive control
# that proves the probe is alive is the COMMENSURATE one (q = pi = 2k_F), which
# must move linearly.
#
# ***  Saves the RAW correlation function C(r) = <Sz_i Sz_{i+r}>, averaged over
# ***  i, for r = 1..rmax.  The 2K fit window is NOT baked in; run winscan.jl
# ***  to try any window offline.  (spinless_tv2.jl saved only the fitted 2K,
# ***  so its window could never be re-scanned.  Do not repeat that mistake.)
#
# usage:
#   julia --project=. spinless_tv3.jl --pot bond --lam 0.85 --L 80 --Vc 0.98 --nV 5
#   julia --project=. spinless_tv3.jl --pot com  --lam 0.20 --L 48 --Vc 1.80 --nV 9 --nphi 1
#
# options (all optional except --pot and --lam):
#   --L     64     chain length
#   --Vc          centre of the V grid; DEFAULT depends on pot (see vguess)
#   --dv    0.1    V step
#   --nV    9      number of V points (odd keeps Vc in the grid)
#   --nphi  2      phi = k*pi/nphi, k = 0..nphi-1
#   --maxdim 400
#   --nsweeps 12
#
# Output: tv3_<pot>_L<L>.jld2  (jldsave(fn; data=dict) wrapper -- unwrap "data")

using ITensors, ITensorMPS, JLD2, Printf, LinearAlgebra

function getarg(name, default)
    for i in 1:(length(ARGS) - 1)
        ARGS[i] == name && return ARGS[i + 1]
    end
    return default
end

const T = 1.0
const GOLDEN = (sqrt(5.0) - 1.0) / 2.0
# alpha is selectable so the same engine can run the second-incommensurate-alpha
# control.  GOLDEN reproduces every file name produced before 2026-11-18, so old
# data keeps working; any other alpha gets a suffix and cannot collide.
BETA = parse(Float64, getarg("--alpha", string(GOLDEN)))
cutoff = 1e-10
const noise0 = 1e-5

pot     = getarg("--pot", "bond")
lam     = parse(Float64, getarg("--lam", "0.0"))
L       = parse(Int,     getarg("--L", "64"))
chiend  = parse(Int,     getarg("--maxdim", "400"))
nsweeps = parse(Int,     getarg("--nsweeps", "12"))
nV      = parse(Int,     getarg("--nV", "9"))
nphi    = parse(Int,     getarg("--nphi", "2"))
dv      = parse(Float64, getarg("--dv", "0.1"))

pot in ("bond", "inc", "com") || error("--pot must be bond, inc or com")

# Grid placement only -- never a fit input.
vguess(lam) = pot == "com" ? 2.0 * (1.0 - 1.0 * lam) :
                            2.0 * (1.0 - 0.64 * lam * lam)

vcen = getarg("--Vc", string(round(vguess(lam); digits = 2)))
vcen = parse(Float64, vcen)

lo = -div(nV - 1, 2)
hi = lo + nV - 1
vs = [round(vcen + d * dv; digits = 4) for d in lo:hi]
vs = filter(v -> v > 0.05, vs)

phis = [k * pi / nphi for k in 0:(nphi - 1)]
# at lam = 0 the modulation is identically zero, so every phi gives the SAME
# state -- looping over phi there just doubles the cost for nothing.
phis = lam == 0.0 ? phis[1:1] : phis

rmax = min(L - 1, 60)
maxdim = sort(unique(round.(Int, [max(40, chiend / 8), max(60, chiend / 2), chiend])))

function corrvec(psi, L, rmax)
    Z = correlation_matrix(psi, "Sz", "Sz")
    C = zeros(Float64, rmax)
    for r in 1:rmax
        acc = 0.0
        for i in 1:(L - r)
            acc += Z[i, i + r]
        end
        C[r] = acc / (L - r)
    end
    return C
end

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

sites = siteinds("S=1/2", L; conserve_qns = true)

@printf("pot=%s  lam=%.3f  L=%d  q/(2pi)=%.8f  nV=%d  nphi=%d  V grid=%s\n",
        pot, lam, L, BETA, nV, nphi, string(vs))
@printf("maxdim=%s  nsweeps=%d  rmax=%d\n", string(maxdim), nsweeps, rmax)

rows = NamedTuple[]

for phi in phis
    psi = nothing
    for V in vs
        H = OpSum()
        for n in 1:(L - 1)
            tn = pot == "bond" ? T * (1.0 + lam * cos(2pi * BETA * n + phi)) : T
            add!(H, -tn, "S+", n, "S-", n + 1)
            add!(H, -tn, "S-", n, "S+", n + 1)
            add!(H, V, "Sz", n, "Sz", n + 1)
        end
        if pot == "inc"
            for j in 1:L
                add!(H, lam * cos(2pi * BETA * j + phi), "Sz", j)
            end
        elseif pot == "com"
            for j in 1:L
                add!(H, lam * (isodd(j) ? -1.0 : 1.0), "Sz", j)
            end
        end

        psi0 = psi === nothing ?
               productMPS(sites, [isodd(n) ? "Up" : "Dn" for n in 1:L]) : psi
        noise = [noise0 * 0.1^(s - 1) for s in 1:nsweeps]
        E, psi = dmrg(MPO(H, sites), psi0; nsweeps = nsweeps, maxdim = maxdim,
                      cutoff = cutoff, noise = noise, outputlevel = 0)
        chi = maxlinkdim(psi)
        C = corrvec(psi, L, rmax)
        tk = fit2K(C, 5, min(22, div(L, 3)))
        @printf("  phi=%.3f V=%.2f  E0=%16.8f  chi=%4d  2K=%8.4f%s\n",
                phi, V, E, chi, tk, chi >= maxdim[end] ? "   CHI-CAPPED" : "")
        push!(rows, (pot = pot, lam = lam, phi = phi, V = V, E0 = E,
                     chi = chi, C = C, twok = tk))
    end
end

atag = abs(BETA - GOLDEN) < 1e-12 ? "" : "_a$(BETA)"
fn = "tv3_$(pot)_L$(L)_lam$(lam)$(atag).jld2"
dict = Dict{String, Any}("pot" => pot, "L" => L, "T" => T, "BETA" => BETA,
                         "rmax" => rmax, "rows" => rows,
                         "maxdim" => maxdim[end], "nsweeps" => nsweeps)
jldsave(fn; data = dict)
@printf("\nwrote %s  (%d rows)\n", fn, length(rows))
println("next: julia --project=. winscan.jl ", fn)
