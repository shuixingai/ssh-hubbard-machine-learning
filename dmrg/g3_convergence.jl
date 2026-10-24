# g3_convergence.jl — G3 闸门：截断/收敛扫描（maxdim × nsweeps × cutoff × noise 阶梯）
# =============================================================================
# 对基点 (L, λ, α, U, V) 跑逐级加深的 DMRG 计划，记录：
#   - E0 与逐 sweep 能量（DMRGObserver）
#   - 每 sweep 最大截断误差 truncerr（≈ discarded weight）
#   - maxlinkdim、SvN
#   - （--gap）电荷隙 Δc 及其逐级收敛
#
# 为什么要单独给 Δc 判据：Δc = E(N+1) + E(N-1) - 2 E(N) 是三个独立 DMRG 能量之差，
# 误差相加 ⇒ 不能用 E0 的 1e-6 绝对阈值，改用相对阈值（默认 1e-4）。
# 2026-10-22 G2 已证伪『Δc 是截断误差』（收紧 cutoff 反而变坏）⇒ G3 必须用
# nsweeps 阶梯把它逼到收敛。
#
# 用法：
#   julia --project=. g3_convergence.jl --L 16 --lam 0.6 --alpha golden --U 1
#   julia --project=. g3_convergence.jl --L 16 --lam 0.6 --alpha golden --U 1 --gap
#   julia --project=. g3_convergence.jl --L 8 --lam 0.6 --alpha golden --U 0 --gap --quick

include("ssh_dmrg_qp.jl")
using Printf

# 阶梯：maxdim / nsweeps / cutoff / 起始噪声 一起加深（S1 -> S4）
function schedules_list(quick::Bool, nsweeps_deep::Int)
    s = [
        (name = "S1", maxdim = [50, 100, 200],             nsweeps = 6,  cutoff = 1e-7,  noise = 1e-4),
        (name = "S2", maxdim = [100, 200, 400],            nsweeps = 8,  cutoff = 1e-8,  noise = 1e-5),
        (name = "S3", maxdim = [100, 200, 400, 800],       nsweeps = 10, cutoff = 1e-9,  noise = 1e-6),
    ]
    if !quick
        push!(s, (name = "S4", maxdim = [100, 200, 400, 800, 1600],
                  nsweeps = 12, cutoff = 1e-10, noise = 1e-7))
    end
    if nsweeps_deep > 0
        push!(s, (name = "SD", maxdim = [100, 200, 400, 800, 1600],
                  nsweeps = nsweeps_deep, cutoff = 1e-10, noise = 1e-7))
    end
    return s
end

function main_g3()
    L = 16
    lam = 0.6
    alpha = ALPHA_GOLDEN
    U = 1.0
    V = 0.0
    phi = 0.0
    check_gap = false
    quick = false
    nsweeps_deep = 0
    tol_e = 1e-6
    tol_gap = 1e-4

    args = ARGS
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--L"
            L = parse(Int, args[i + 1]); i += 2
        elseif a == "--lam"
            lam = parse(Float64, args[i + 1]); i += 2
        elseif a == "--alpha"
            alpha = parse_alpha(args[i + 1]); i += 2
        elseif a == "--U"
            U = parse(Float64, args[i + 1]); i += 2
        elseif a == "--V"
            V = parse(Float64, args[i + 1]); i += 2
        elseif a == "--phi"
            phi = parse(Float64, args[i + 1]); i += 2
        elseif a == "--gap"
            check_gap = true; i += 1
        elseif a == "--quick"
            quick = true; i += 1
        elseif a == "--nsweeps-deep"
            nsweeps_deep = parse(Int, args[i + 1]); i += 2
        elseif a == "--tol-e"
            tol_e = parse(Float64, args[i + 1]); i += 2
        elseif a == "--tol-gap"
            tol_gap = parse(Float64, args[i + 1]); i += 2
        elseif a == "--help"
            println("""
Usage: julia --project=. g3_convergence.jl [options]
  --L <int>        sites (default 16)
  --lam <float>    λ (default 0.6)
  --alpha <x>      golden|sqrt2|1pi|<float> (default golden)
  --U <float>      Hubbard U (default 1.0)
  --V <float>      NN Coulomb V (default 0)
  --phi <float>    phase (default 0)
  --gap            额外扫电荷隙 Δc（每级多 2 次 DMRG）
  --quick          只用 S1-S3（默认含 S4）
  --nsweeps-deep <int> 追加一级 SD（nsweeps 指定；默认不加）
  --tol-e <f>      E0 相对收敛阈值 (default 1e-6)
  --tol-gap <f>    Δc 相对收敛阈值 (default 1e-4)
""")
            return
        else
            error("unknown arg: $a")
        end
    end

    v, w = 0.7, 1.0
    n = L ÷ 2
    hoppings, _ = qp_hoppings(L, v, w, lam, alpha, phi)
    sites = siteinds("Electron", L; conserve_qns=true)
    seed_base = (L, v, w, lam, alpha, phi, U)
    scheds = schedules_list(quick, nsweeps_deep)

    println("="^96)
    println("G3 收敛扫描：L=$L  λ=$lam  α=$alpha  U=$U  V=$V  φ=$phi")
    println("="^96)
    println()
    @printf("%-4s %-12s %-8s %-11s %-11s %-24s %-11s %-13s %-9s\n",
            "sch", "maxdim_end", "nsweeps", "cutoff", "noise", "E0", "maxlinkdim", "max_truncerr", "SvN")

    E0s = Float64[]
    MLs = Int[]
    MTs = Float64[]
    SVNs = Float64[]
    E0_trace = Vector{Vector{Float64}}()
    TR_trace = Vector{Vector{Float64}}()
    GAPs = Float64[]

    for sch in scheds
        obs = DMRGObserver(; energy_tol=0.0, minsweeps=2)
        e0, psi = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
            maxdim=sch.maxdim, nsweeps=sch.nsweeps, cutoff=sch.cutoff,
            noise_scale=sch.noise, outputlevel=0, seed=hash(seed_base), observer=obs)
        ml = max_bond_dim(psi)
        mt = isempty(truncerrors(obs)) ? NaN : maximum(truncerrors(obs))
        _, SvN = extract_entanglement(psi, 1)
        push!(E0s, e0); push!(MLs, ml); push!(MTs, mt); push!(SVNs, SvN)
        push!(E0_trace, energies(obs)); push!(TR_trace, truncerrors(obs))

        @printf("%-4s %-12d %-8d %-11.1e %-11.1e %-24.12f %-11d %-13.2e %-9.4f\n",
                sch.name, sch.maxdim[end], sch.nsweeps, sch.cutoff, sch.noise,
                e0, ml, mt, SvN)

        if check_gap
            ep, _ = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                n_up=n + 1, n_dn=n, maxdim=sch.maxdim, nsweeps=sch.nsweeps,
                cutoff=sch.cutoff, noise_scale=sch.noise, outputlevel=0,
                seed=hash((seed_base, :plus)))
            em, _ = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                n_up=n - 1, n_dn=n, maxdim=sch.maxdim, nsweeps=sch.nsweeps,
                cutoff=sch.cutoff, noise_scale=sch.noise, outputlevel=0,
                seed=hash((seed_base, :minus)))
            push!(GAPs, ep + em - 2.0 * e0)
        end
    end

    # ── E0 收敛 ──────────────────────────────────────────────────────────
    println()
    println("── E0 收敛（相邻两级）──")
    nfail_e = 0
    for k in 2:length(E0s)
        d = abs(E0s[k] - E0s[k - 1])
        rel = d / max(abs(E0s[k]), 1e-12)
        rel < tol_e || (nfail_e += 1)
        @printf("  %s -> %s : |ΔE0| = %.3e   rel = %.2e   %s\n",
                scheds[k - 1].name, scheds[k].name, d, rel, rel < tol_e ? "PASS" : "FAIL")
    end

    # ── Δc 收敛 ──────────────────────────────────────────────────────────
    nfail_g = 0
    if check_gap
        println()
        println("── Δc 绝对值（逐级；跟 ED/参考值对）──")
        for k in 1:length(GAPs)
            @printf("  %s : Δc = %.10f\n", scheds[k].name, GAPs[k])
        end
        println()
        println("── Δc 收敛（相邻两级；Δc 是 3 能量之差，用相对阈值）──")
        for k in 2:length(GAPs)
            d = abs(GAPs[k] - GAPs[k - 1])
            rel = d / max(abs(GAPs[k]), 1e-12)
            rel < tol_gap || (nfail_g += 1)
            @printf("  %s -> %s : |ΔΔc| = %.3e   rel = %.2e   %s\n",
                    scheds[k - 1].name, scheds[k].name, d, rel,
                    rel < tol_gap ? "PASS" : "FAIL")
        end
    end

    # ── 最深一级逐 sweep 轨迹 ────────────────────────────────────────────
    last = length(E0s)
    println()
    println("── 最深一级 $(scheds[last].name) 的逐 sweep 轨迹（判断是否只是 sweep 没扫完）──")
    println("  energies  = ", [round(x, digits=10) for x in E0_trace[last]])
    println("  truncerrs = ", [round(x, sigdigits=3) for x in TR_trace[last]])
    if length(E0_trace[last]) >= 2
        ds = [E0_trace[last][j] - E0_trace[last][j - 1] for j in 2:length(E0_trace[last])]
        println("  ΔE/sweep  = ", [round(x, sigdigits=3) for x in ds])
    end

    # ── 总结 ─────────────────────────────────────────────────────────────
    println()
    if check_gap
        if nfail_e == 0 && nfail_g == 0
            println("→ G3 通过 ✅（E0 与 Δc 在相邻级间均收敛）")
        else
            println("→ G3 未通过 ❌（E0 未收敛级数 $(nfail_e) / Δc 未收敛级数 $(nfail_g)；把上面表贴给我）")
        end
    else
        nfail_e == 0 ? println("→ G3 (E0) 通过 ✅") : println("→ G3 (E0) 未通过 ❌")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_g3()
end
