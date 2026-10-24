# ssh_dmrg_qp.jl — ★ 准周期 SSH-Hubbard DMRG 数据集生成器（Tier-2，P0–P2 改造）
# =============================================================================
# 复用 ssh_dmrg.jl 的 build_*/run_dmrg_for_sector/extract_*（旧线一个字节不改）。
# 新增：QP 网格 (λ, α, U) + 逐键 hopping + 观测量（电荷隙 / 密度剖面 / ξ_MB / 截断）
#       + 纪律（文件名网格指纹 sha8、seed=hash、--time-only 先计时）。
#
# 用法：
#   julia --project=. ssh_dmrg_qp.jl --L 20 --lams 0.3,0.6,0.9 --alphas golden --Us 0,1 --time-only
#   julia --project=. ssh_dmrg_qp.jl --L 20 --lams 0.3,0.6,0.9 --alphas golden,sqrt2 --Us 0,1
#
# G0 验证（逐位对齐 Python ssh_model._hopping_amplitudes()，见 qp_hop_check.jl）：
#   python -c "import numpy as np, sys; sys.path.insert(0, r'..'); from ssh_model import SSHModel; \
#              m = SSHModel.from_quasiperiodic(20, 0.7, 1.0, 0.6, 0.6180339887498949, 0.0); \
#              np.savez('_qp_hop.npz', hop=np.array(m._hopping_amplitudes()))"
#   julia --project=. qp_hop_check.jl --npz _qp_hop.npz --L 20 --lam 0.6 --alpha 0.6180339887498949

include("ssh_dmrg.jl")

using ITensors
using ITensorMPS
using JLD2
using LinearAlgebra
using Random
using Dates
using SHA
using NPZ

const ALPHA_GOLDEN = 0.6180339887498949
const ALPHA_SQRT2  = sqrt(2) - 1
const ALPHA_1PI    = 1 / pi

const ALPHA_NAMES = Dict(
    "golden" => ALPHA_GOLDEN,
    "sqrt2"  => ALPHA_SQRT2,
    "1pi"    => ALPHA_1PI,
)

function parse_alpha(s::AbstractString)
    t = strip(s)
    return haskey(ALPHA_NAMES, t) ? ALPHA_NAMES[t] : parse(Float64, t)
end

parse_alphas(s::AbstractString) = [parse_alpha(a) for a in split(s, ",")]
parse_floats(s::AbstractString) = [parse(Float64, x) for x in split(s, ",")]


# ── 观测量 ────────────────────────────────────────────────────────────────

function max_bond_dim(psi::MPS)
    N = length(psi)
    return maximum(dim(linkind(psi, b)) for b in 1:(N - 1))
end

function extract_density_profile(psi::MPS, sites::Vector{<:Index})
    return Vector(expect(psi, "Ntot"))
end

function extract_correlation_length(psi::MPS, sites::Vector{<:Index}; n_fit::Int=6)
    """ξ_MB：connected density-density C(i,j)=⟨n_i n_j⟩−⟨n_i⟩⟨n_j⟩ 的指数衰减拟合。

    取中间行，拟合 log|C(mid, mid+r)| vs r (r=1..n_fit)。返回 ξ（晶格单位）；退化则 NaN。
    ⚠️ 初版：单行拟合，SSH 二聚化可能带振荡包络，后续可换多行平均/复本征值。
    """
    N = length(psi)
    mid = N ÷ 2
    C = correlation_matrix(psi, "Ntot", "Ntot")   # ⟨n_i n_j⟩
    n = expect(psi, "Ntot")                        # ⟨n_i⟩
    rmax = min(n_fit, N - mid - 1)
    rmax < 3 && return NaN
    r = 1:rmax
    y = [abs(C[mid, mid + rr] - n[mid] * n[mid + rr]) for rr in r]
    keep = findall(x -> x > 1e-10, y)
    length(keep) < 3 && return NaN
    rk = Float64.(collect(r)[keep])
    lr = log.(y[keep])
    X = hcat(ones(length(rk)), -rk)               # lr ≈ a − r/ξ
    coef = X \ lr
    return 1.0 / max(coef[2], 1e-12)
end

function run_charge_gap(sites::Vector{<:Index}, hoppings, U::Float64, V::Float64,
                        maxdim, nsweeps, cutoff, seed_base)
    """Δc = E0(N+1) + E0(N−1) − 2·E0(N)，N = 半满总电子数 L（+1/−1 走 up 自旋）。"""
    L = length(sites)
    n = L ÷ 2
    e0, _ = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                                n_up=n, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                                cutoff=cutoff, seed=hash((seed_base, :half)))
    ep, _ = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                                n_up=n + 1, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                                cutoff=cutoff, seed=hash((seed_base, :plus)))
    em, _ = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                                n_up=n - 1, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                                cutoff=cutoff, seed=hash((seed_base, :minus)))
    return ep + em - 2.0 * e0, e0
end


# ── 文件名指纹（P1-1）─────────────────────────────────────────────────────

function grid_sha(L, v, w, phi, V, lams, alphas, Us)
    s = string("L=", L, ";v=", v, ";w=", w, ";phi=", phi, ";V=", V,
               ";lams=", join(lams, ","), ";alphas=", join(alphas, ","),
               ";Us=", join(Us, ","))
    return bytes2hex(sha1(s))[1:8]
end


# ── 数据集生成 ─────────────────────────────────────────────────────────────

function generate_dataset_qp(; L=20, v=0.7, w=1.0, phi=0.0,
                             lams=[0.3, 0.6, 0.9],
                             alphas=[ALPHA_GOLDEN],
                             Us=[0.0, 1.0],
                             V=0.0,
                             n_eig_save=20,
                             maxdim=[20, 60, 100, 200, 400, 600, 800, 1000],
                             nsweeps=8, cutoff=1e-8,
                             compute_gap=true,
                             save_path=nothing, verbose=true)
    nλ, nα, nU = length(lams), length(alphas), length(Us)
    n_total = nλ * nα * nU
    if verbose
        println("="^70)
        println("Quasiperiodic SSH-Hubbard DMRG (Tier-2)")
        println("="^70)
        println("Grid: $(nλ)×$(nα)×$(nU) = $(n_total) points")
        println("  L=$L  v=$v  w=$w  φ=$phi  V=$V")
        println("  λ ∈ {$(join(lams, ", "))}")
        println("  α ∈ {$(join(alphas, ", "))}")
        println("  U ∈ {$(join(Us, ", "))}")
        println("  DMRG: maxdim=$(maxdim[end]), nsweeps=$nsweeps, cutoff=$cutoff")
        println("  charge gap: $(compute_gap)")
        println()
    end

    energies = zeros(n_total)
    ent_spectra = zeros(n_total, n_eig_save)
    ent_entropies = zeros(n_total)
    staggered_charge = zeros(n_total)
    bond_alternation = zeros(n_total)
    double_occup = zeros(n_total)
    stag_mag_sq = zeros(n_total)
    xi_mb = zeros(n_total)
    charge_gap = fill(NaN, n_total)
    max_bond_dims = zeros(Int, n_total)
    density_profiles = zeros(n_total, L)

    sites = siteinds("Electron", L; conserve_qns=true)

    t_start = now()
    idx = 0
    for lam in lams, alpha in alphas, U in Us
        idx += 1
        hoppings, _ = qp_hoppings(L, v, w, lam, alpha, phi)
        seed_base = (L, v, w, lam, alpha, phi, U)

        e0, psi = run_dmrg_for_sector(
            sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
            maxdim=maxdim, nsweeps=nsweeps, cutoff=cutoff,
            outputlevel=0, seed=hash(seed_base),
        )
        energies[idx] = e0
        max_bond_dims[idx] = max_bond_dim(psi)

        ent_spec, SvN = extract_entanglement(psi, n_eig_save)
        ent_spectra[idx, :] = ent_spec
        ent_entropies[idx] = SvN

        staggered_charge[idx] = extract_staggered_charge(psi, sites)
        bond_alternation[idx] = extract_bond_alternation(psi, sites)
        double_occup[idx] = extract_double_occupancy(psi, sites)
        stag_mag_sq[idx] = extract_staggered_mag_sq(psi, sites)
        density_profiles[idx, :] = extract_density_profile(psi, sites)
        xi_mb[idx] = extract_correlation_length(psi, sites)

        if compute_gap
            charge_gap[idx], _ = run_charge_gap(
                sites, hoppings, U, V, maxdim, nsweeps, cutoff, seed_base)
        end

        if verbose && (idx % 5 == 0 || idx == n_total)
            elapsed = Dates.value(now() - t_start) / 1000
            pct = idx / n_total * 100
            eta = elapsed / idx * (n_total - idx)
            println("  [$(lpad(idx, 4))/$(n_total)] $(round(pct, digits=1))% " *
                    "elapsed $(round(elapsed, digits=0))s ETA $(round(eta, digits=0))s | " *
                    "λ=$lam α=$(round(alpha, digits=4)) U=$U | " *
                    "E0=$(round(e0, digits=6)) SvN=$(round(SvN, digits=4)) " *
                    "χ=$(max_bond_dims[idx]) ξ_MB=$(round(xi_mb[idx], digits=3)) " *
                    "Δc=$(round(charge_gap[idx], digits=5))")
        end
    end

    data = Dict(
        "lam_arr" => collect(lams),
        "alpha_arr" => collect(alphas),
        "U_arr" => collect(Us),
        "phi" => phi, "v" => v, "w" => w, "V" => V,
        "energies" => reshape(energies, (nλ, nα, nU)),
        "ent_spectra" => reshape(ent_spectra, (nλ, nα, nU, n_eig_save)),
        "ent_entropies" => reshape(ent_entropies, (nλ, nα, nU)),
        "staggered_charge" => reshape(staggered_charge, (nλ, nα, nU)),
        "bond_alternation" => reshape(bond_alternation, (nλ, nα, nU)),
        "double_occupancy" => reshape(double_occup, (nλ, nα, nU)),
        "stag_mag_sq" => reshape(stag_mag_sq, (nλ, nα, nU)),
        "xi_MB" => reshape(xi_mb, (nλ, nα, nU)),
        "charge_gap" => reshape(charge_gap, (nλ, nα, nU)),
        "max_bond_dim" => reshape(max_bond_dims, (nλ, nα, nU)),
        "density_profiles" => reshape(density_profiles, (nλ, nα, nU, L)),
        "L" => L, "n_eig_save" => n_eig_save,
        "maxdim" => maxdim, "nsweeps" => nsweeps, "cutoff" => cutoff,
    )

    if save_path !== nothing
        jldsave(save_path; data)
        verbose && println("\nSaved -> $(save_path)")
    end

    elapsed_total = Dates.value(now() - t_start) / 1000
    verbose && println("  Total: $(round(elapsed_total, digits=1))s " *
                       "($(round(elapsed_total / n_total, digits=2))s/point)")
    return data
end


# ── CLI ────────────────────────────────────────────────────────────────────

function main_qp()
    L = 20
    lams = [0.3, 0.6, 0.9]
    alphas = [ALPHA_GOLDEN]
    Us = [0.0, 1.0]
    V = 0.0
    phi = 0.0
    time_only = false
    no_gap = false
    n_eig_save = 20
    maxdim = [20, 60, 100, 200, 400, 600, 800, 1000]
    nsweeps = 8
    cutoff = 1e-8

    args = ARGS
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--L"
            L = parse(Int, args[i + 1]); i += 2
        elseif a == "--lams"
            lams = parse_floats(args[i + 1]); i += 2
        elseif a == "--alphas"
            alphas = parse_alphas(args[i + 1]); i += 2
        elseif a == "--Us"
            Us = parse_floats(args[i + 1]); i += 2
        elseif a == "--V"
            V = parse(Float64, args[i + 1]); i += 2
        elseif a == "--phi"
            phi = parse(Float64, args[i + 1]); i += 2
        elseif a == "--maxdim"
            maxdim = parse.(Int, split(args[i + 1], ",")); i += 2
        elseif a == "--nsweeps"
            nsweeps = parse(Int, args[i + 1]); i += 2
        elseif a == "--time-only"
            time_only = true; i += 1
        elseif a == "--no-gap"
            no_gap = true; i += 1
        elseif a == "--help"
            println("Usage: julia ssh_dmrg_qp.jl [options]")
            println("  --L <int>         sites (default 20, even)")
            println("  --lams <csv>        λ list (default 0.3,0.6,0.9)")
            println("  --alphas <csv>      α list: golden|sqrt2|1pi|0.37|0.7549|any-float (default golden)")
            println("  --Us <csv>          U list (default 0,1)")
            println("  --V <float>         NN Coulomb V (default 0)")
            println("  --phi <float>       phase (default 0)")
            println("  --maxdim <csv>      bond-dim schedule (default 20,60,100,200,400,600,800,1000)")
            println("  --nsweeps <int>     sweeps (default 8)")
            println("  --time-only         single-point timing, no save")
            println("  --no-gap            skip charge-gap (faster)")
            return
        else
            error("unknown arg: $a")
        end
    end

    v, w = 0.7, 1.0   # ML 线固定 v/w=0.7, w=1（能量单位）

    if time_only
        hoppings, _ = qp_hoppings(L, v, w, lams[1], alphas[1], phi)
        sites = siteinds("Electron", L; conserve_qns=true)
        t0 = now()
        e0, psi = run_dmrg_for_sector(
            sites, 0.0, 0.0, Us[1]; V=V, hoppings=hoppings,
            maxdim=maxdim, nsweeps=nsweeps, cutoff=cutoff,
            outputlevel=0, seed=hash((L, v, w, lams[1], alphas[1], phi, Us[1])),
        )
        el = Dates.value(now() - t0) / 1000
        println("单点计时：L=$L λ=$(lams[1]) α=$(alphas[1]) U=$(Us[1]) -> " *
                "E0=$e0, $(round(el, digits=1))s, χ=$(max_bond_dim(psi))")
        return
    end

    sha8 = grid_sha(L, v, w, phi, V, lams, alphas, Us)
    save_path = joinpath(@__DIR__,
        "dmrg_qp_L$(L)_v$(v)_w$(w)_nl$(length(lams))_na$(length(alphas))_nU$(length(Us))_$(sha8).jld2")
    generate_dataset_qp(; L=L, v=v, w=w, phi=phi, lams=lams, alphas=alphas, Us=Us,
                        V=V, n_eig_save=n_eig_save, maxdim=maxdim, nsweeps=nsweeps,
                        cutoff=cutoff, compute_gap=!no_gap, save_path=save_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_qp()
end
