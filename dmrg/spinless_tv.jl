# ============================================================================
# spinless_tv.jl -- spinless t-V with an incommensurate BOND modulation,
#                   solved as the equivalent XXZ chain (Jordan-Wigner, exact).
#
# Model (fermions):  H = -sum_n t_n (c^dag_n c_{n+1} + h.c.) + V sum_n n_n n_{n+1}
#                    t_n = t [ 1 + lam cos(2*pi*beta*n + phi) ] ,  t = 1
#
# JJW:   n_n = Sz_n + 1/2 ,  c^dag_n c_{n+1}+h.c. = S+_n S-_n+1 + S-_n S+_n+1
#   =>   H_spin = -sum_n t_n (S+_n S-_{n+1} + h.c.) + V sum_n Sz_n Sz_n+1
#        (+ V/2 sum Sz  +  V L/4, which are constants in the total-Sz sector)
#   =>   standard XXZ with J_xy,n = t_n , J_z = V ,  so Delta_n = V / (2 t_n)
#        and the uniform transition is at Delta = 1  <=>  V_c = 2 t.
#
# WHAT WE TEST (the A0 prediction):
#   A0 (single particle, dmrg/a0_veff.jl) found R(lam) = v_F(lam)/v_F(0) :
#       lam  0.10   0.20   0.30   0.40   0.50   0.60   0.70   0.85
#       R   0.9786 0.9172 0.8237 0.7086 0.5828 0.4557 0.3338 0.1648
#   If the CDW boundary is controlled by the effective bandwidth alone, then
#       V_c(lam) = 2 * t_eff = v_F(lam) = 2 * R(lam)
#   i.e. the boundary should COLLAPSE BY ~6x at lam = 0.85.  This script measures it.
#
# HOW V_c IS LOCATED:
#   The staggered Sz correlation decays as  C_s(r) ~ r^(-2K) , with K = 1/2 at
#   the BKT point (Delta = 1).  We fit the log-log slope over r in [rlo, rhi].
#   2K > 1  ->  LL / metallic side
#   2K < 1  ->  CDW side
#   V_c = the V where the fitted 2K crosses 1.
#
# usage:  julia --project=. spinless_tv.jl [L] [maxdim_last] [nsweeps]
# ============================================================================

using ITensors, ITensorMPS, Printf, LinearAlgebra

# ---------------- parameters ----------------
L       = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 64
chiend  = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 400
nsweeps = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 10
const SMOKE = length(ARGS) >= 4 && ARGS[4] == "smoke"
cutoff  = 1e-10
noise0  = 1e-5
const T = 1.0
const BETA = (sqrt(5.0) - 1.0) / 2.0          # golden

lams = SMOKE ? [0.0, 0.5] : [0.0, 0.3, 0.5, 0.85]
Vs   = SMOKE ? [0.0, 1.0, 2.0, 3.0] : [0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3]
phis = SMOKE ? [0.0] : [0.0, pi/2]
const LSP = SMOKE ? 987 : 2584

maxdim = sort(unique(round.(Int, [max(40, chiend ÷ 8), max(60, chiend ÷ 2), chiend])))

hopping(n, lam, phi) = T * (1.0 + lam * cos(2pi * BETA * n + phi))

# ---------------- single-particle prediction (same as A0) ----------------
function vf_ratio(lam; Lsp = LSP)
    fs = [1, 1]
    while fs[end] < Lsp
        push!(fs, fs[end] + fs[end-1])
    end
    i = findfirst(==(Lsp), fs)
    i === nothing && error("Lsp must be a Fibonacci number")
    b = fs[i-1] / fs[i]
    function delta(lam_, phi_)
        e = [ -T * (1.0 + lam_ * cos(2pi * b * n + phi_)) for n in 1:Lsp-1 ]
        eps = eigvals(SymTridiagonal(zeros(Lsp), e))
        m = Lsp ÷ 2
        k = max(8, round(Int, 0.01 * Lsp))
        return (eps[m+1+k] - eps[m+1-k]) / (2k)
    end
    d0 = delta(0.0, 0.0)
    ph = [0.0, pi/4, pi/2, 3pi/4]
    return (sum(delta(lam, p) for p in ph) / length(ph)) / d0
end

# ---------------- 2K from the staggered Sz correlation ----------------
function fit2K(psi; rlo = 5, rhi = min(22, L ÷ 3))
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
    count(ok) < 4 && return NaN, rs, cs
    x = log.(Float64.(rs[ok])); y = log.(cs[ok])
    n = length(x); mx = sum(x)/n; my = sum(y)/n
    s = sum((x .- mx) .* (y .- my)) / sum((x .- mx).^2)
    return -s, rs, cs
end

# ---------------- main ----------------
sites = siteinds("S=1/2", L; conserve_qns = true)
@printf("L=%d  maxdim=%s  nsweeps=%d  cutoff=%g   beta=%.10f\n", L, maxdim, nsweeps, cutoff, BETA)
println("J_xy,n = -t_n,  J_z = V,  Delta_n = V/(2 t_n)   [sign of J_xy is a gauge choice]")
println()
println("PREDICTION (A0):  V_c(lam) = 2 * t_eff(lam) = 2 * R(lam)")
for lam in lams
    @printf("   lam=%.2f   R=%.4f   predicted V_c = %.3f\n", lam, vf_ratio(lam), 2 * vf_ratio(lam))
end
println()
println("measuring 2K (BKT point is 2K = 1)...")
println()
@printf("%-6s %-6s %-6s %14s %6s %8s %8s\n", "lam", "phi", "V", "E0", "chi", "2K", "note")

results = Dict{Tuple{Float64, Float64, Float64}, Vector{Float64}}()  # (lam,phi,V) -> [E0, chi, 2K]

for lam in lams
    for phi in phis
        psi = nothing
        for V in Vs
            H = OpSum()
            for n in 1:L-1
                tn = hopping(n, lam, phi)
                add!(H, -tn, "S+", n, "S-", n+1)
                add!(H, -tn, "S-", n, "S+", n+1)
                add!(H, V, "Sz", n, "Sz", n+1)
            end
            Hm = MPO(H, sites)

            if psi === nothing
                states = [isodd(n) ? "Up" : "Dn" for n in 1:L]
                psi0 = productMPS(sites, states)
            else
                psi0 = psi
            end
            noise = [noise0 * 0.1^(s - 1) for s in 1:nsweeps]
            energy, psi = dmrg(Hm, psi0; nsweeps = nsweeps, maxdim = maxdim,
                               cutoff = cutoff, noise = noise, outputlevel = 0)
            chi = maxlinkdim(psi)
            tk, rs, cs = fit2K(psi)
            note = chi >= maxdim[end] ? "CHI-CAPPED" : ""
            @printf("%-6.2f %-6.3f %-6.2f %14.8f %6d %8.4f %8s\n", lam, phi, V, energy, chi, tk, note)
            results[(lam, phi, V)] = [energy, Float64(chi), tk]
        end
        println()
    end
end

# ---------------- crossings ----------------
println("="^90)
println("phi-averaged 2K vs V  (V_c = where 2K crosses 1)")
@printf("%-6s", "V")
for lam in lams
    @printf("  lam=%.2f", lam)
end
println()
for V in Vs
    @printf("%-6.2f", V)
    for lam in lams
        vals = [results[(lam, phi, V)][3] for phi in phis if haskey(results, (lam, phi, V))]
        vals = filter(!isnan, vals)
        @printf("  %7.4f", isempty(vals) ? NaN : sum(vals) / length(vals))
    end
    println()
end
println()
println("compare with the prediction printed at the top.")
