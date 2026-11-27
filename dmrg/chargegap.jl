# chargegap.jl -- the charge gap, a WINDOW-FREE locator of V_c
#
# WHY
#   The 2K estimator is stuck: its window systematic (+-5..10%) is one to two
#   orders larger than the 0.6% effect that would settle whether kappa is 2/pi.
#   The charge gap has no fit range at all.  It is
#
#       Delta_c = ( E(N0+1) + E(N0-1) - 2 E(N0) ) / 2 ,   N0 = L/2
#
#   In the Luttinger phase Delta_c ~ pi v / L -> 0 as 1/L; in the CDW phase it
#   saturates at the order-parameter scale.  So plot  L*Delta_c  against V:
#   it is roughly flat (or slowly varying) in the LL phase and turns UP sharply
#   once V > V_c.  The kink is the boundary -- no window, no threshold, no fit.
#
#   Caveat that must be stated whenever this is quoted: at ONE L the kink is
#   sharp but its width is set by 1/L, so V_c from a kink carries a finite-size
#   uncertainty of order the kink width.  Two L values confirm the LL/CDW
#   assignment; one L locates the kink.
#
# usage:
#   julia --project=. chargegap.jl --lam 0.85 --L 48 --Vc 0.98 --nV 9 --dv 0.1
# options: --L --lam --alpha --Vc --dv --nV --nphi --maxdim --nsweeps
#   defaults: --L 48  --alpha golden  --dv 0.1  --nV 9  --nphi 1  --maxdim 300  --nsweeps 12
#
# The Hamiltonian is the SAME as spinless_tv3.jl (checked there against free
# fermions to 1e-11): spinless t-V, t_n = T(1 + lam cos(2 pi alpha n + phi)),
# J_perp,n = 2 t_n, J_z = V, half filling.

using ITensors, ITensorMPS, JLD2, Printf, LinearAlgebra

function getarg(name, default)
    for i in 1:(length(ARGS) - 1)
        ARGS[i] == name && return ARGS[i + 1]
    end
    return default
end

const T = 1.0
const GOLDEN = (sqrt(5.0) - 1.0) / 2.0
const noise0 = 1e-5
cutoff = 1e-10

lam     = parse(Float64, getarg("--lam", "0.0"))
L       = parse(Int,     getarg("--L", "48"))
BETA    = parse(Float64, getarg("--alpha", string(GOLDEN)))
chiend  = parse(Int,     getarg("--maxdim", "300"))
nsweeps = parse(Int,     getarg("--nsweeps", "12"))
nV      = parse(Int,     getarg("--nV", "9"))
nphi    = parse(Int,     getarg("--nphi", "1"))
dv      = parse(Float64, getarg("--dv", "0.1"))

vcen = parse(Float64, getarg("--Vc", string(round(2.0 * (1.0 - 0.64 * lam^2); digits = 2))))
lo = -div(nV - 1, 2); hi = lo + nV - 1
vs = filter(v -> v > 0.05, [round(vcen + d * dv; digits = 4) for d in lo:hi])
phis = [k * pi / nphi for k in 0:(nphi - 1)]

maxdim = sort(unique(round.(Int, [max(40, chiend / 8), max(60, chiend / 2), chiend])))
sites = siteinds("S=1/2", L; conserve_qns = true)
N0 = div(L, 2)

# exactly N occupied sites; alternating first, so the start is a CDW/Neel pattern
function initstate(L, N)
    st = fill("Dn", L)
    order = vcat(collect(1:2:L), collect(2:2:L))
    for k in 1:min(N, L)
        st[order[k]] = "Up"
    end
    return st
end

function solve(V, phi, N, warm)
    H = OpSum()
    for n in 1:(L - 1)
        tn = T * (1.0 + lam * cos(2pi * BETA * n + phi))
        add!(H, -tn, "S+", n, "S-", n + 1)
        add!(H, -tn, "S-", n, "S+", n + 1)
        add!(H, V, "Sz", n, "Sz", n + 1)
    end
    psi0 = warm === nothing ? productMPS(sites, initstate(L, N)) : warm
    noise = [noise0 * 0.1^(s - 1) for s in 1:nsweeps]
    E, psi = dmrg(MPO(H, sites), psi0; nsweeps = nsweeps, maxdim = maxdim,
                  cutoff = cutoff, noise = noise, outputlevel = 0)
    return E, psi, maxlinkdim(psi)
end

@printf("chargegap: L=%d  lam=%.3f  alpha=%.10f  N0=%d  V grid=%s\n",
        L, lam, BETA, N0, string(vs))
@printf("maxdim=%s  nsweeps=%d  nphi=%d\n", string(maxdim), nsweeps, nphi)

rows = NamedTuple[]
for phi in phis
    wm = nothing; wz = nothing; wp = nothing
    for V in vs
        Em, wm, cm = solve(V, phi, N0 - 1, wm)
        Ez, wz, cz = solve(V, phi, N0,     wz)
        Ep, wp, cp = solve(V, phi, N0 + 1, wp)
        gap = (Ep + Em - 2.0 * Ez) / 2.0
        @printf("  phi=%.3f V=%.2f  E-=%15.8f E0=%15.8f E+=%15.8f  gap=%9.5f  L*gap=%8.3f  chi=%d/%d/%d\n",
                phi, V, Em, Ez, Ep, gap, L * gap, cm, cz, cp)
        push!(rows, (lam = lam, phi = phi, V = V, L = L, N0 = N0,
                     Em = Em, Ez = Ez, Ep = Ep, gap = gap, Lgap = L * gap,
                     chim = cm, chiz = cz, chip = cp))
    end
end

atag = abs(BETA - GOLDEN) < 1e-12 ? "" : "_a$(BETA)"
fn = "gap_L$(L)_lam$(lam)$(atag).jld2"
jldsave(fn; data = Dict{String, Any}("lam" => lam, "L" => L, "BETA" => BETA,
                                     "N0" => N0, "rows" => rows,
                                     "maxdim" => maxdim[end], "nsweeps" => nsweeps))
@printf("\nwrote %s  (%d rows)\n", fn, length(rows))
println("Read the L*gap column: roughly flat in the LL phase, turning up once")
println("V > V_c.  The turn-up is the boundary, and it has no fit window.")
