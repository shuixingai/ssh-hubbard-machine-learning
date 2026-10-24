# ed_check.jl — G2 闸门：U=0 时 DMRG 对自由费米子精确对角化（ED）
# =============================================================================
# U=0 的 SSH(-Hubbard) 是非相互作用（自由费米子）。基态 = 把 L/2 个最低单粒子
# 能级各填两个自旋（半满 = L 个电子）。所以只需对角化 L×L 开边界（OBC）单粒子
# hopping 矩阵：
#     h[j, j+1] = h[j+1, j] = -hoppings[j],   j = 1..L-1
# 基态能   E0_ED = 2 * Σ_{k=1}^{L/2} ε_k        (ε 升序)
# 电荷隙   Δc_ED = ε_{L/2+1} − ε_{L/2}          (费米面处单粒子能隙)
#
# 一次核对三件事：QP 跳跃路径 / 半满约定 / N±1 扇区（电荷隙）。
#
# 用法：
#   julia --project=. ed_check.jl
#   julia --project=. ed_check.jl --Ls 8,12,16 --lams 0,0.6,0.9 --alphas golden,sqrt2
#   julia --project=. ed_check.jl --gap    # 额外核对电荷隙 Δc（每点多 2 次 DMRG）

include("ssh_dmrg.jl")
using LinearAlgebra
using Printf

const ALPHA_GOLDEN = 0.6180339887498949
const ALPHA_SQRT2  = sqrt(2) - 1
const ALPHA_1PI    = 1 / pi
const ALPHA_NAMES  = Dict("golden" => ALPHA_GOLDEN, "sqrt2" => ALPHA_SQRT2,
                          "1pi" => ALPHA_1PI)

parse_alpha(s) = haskey(ALPHA_NAMES, strip(s)) ? ALPHA_NAMES[strip(s)] :
                  parse(Float64, strip(s))
parse_alphas(s) = [parse_alpha(a) for a in split(s, ",")]
parse_ints(s)   = [parse(Int, x) for x in split(s, ",")]
parse_floats(s) = [parse(Float64, x) for x in split(s, ",")]

function free_fermion_spectrum(L, v, w, lam, alpha, phi)
    hoppings, _ = qp_hoppings(L, v, w, lam, alpha, phi)
    h = zeros(L, L)
    for j in 1:(L - 1)
        h[j, j + 1] = -hoppings[j]
        h[j + 1, j] = -hoppings[j]
    end
    ev = eigvals(Symmetric(h))
    sort!(ev)
    return ev
end

function ed_reference(L, v, w, lam, alpha, phi)
    ev = free_fermion_spectrum(L, v, w, lam, alpha, phi)
    nfill = L ÷ 2
    E0 = 2.0 * sum(ev[1:nfill])
    gap = ev[nfill + 1] - ev[nfill]
    return E0, gap
end

function main_check()
    Ls = [8, 12, 16]
    lams = [0.0, 0.6, 0.9]
    alphas = [ALPHA_GOLDEN, ALPHA_SQRT2]
    check_gap = false
    maxdim = [20, 60, 100, 200, 400, 600, 800, 1000]
    nsweeps = 8
    cutoff = 1e-8
    tol = 1e-6

    args = ARGS
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--Ls"
            Ls = parse_ints(args[i + 1]); i += 2
        elseif a == "--lams"
            lams = parse_floats(args[i + 1]); i += 2
        elseif a == "--alphas"
            alphas = parse_alphas(args[i + 1]); i += 2
        elseif a == "--gap"
            check_gap = true; i += 1
        elseif a == "--maxdim"
            maxdim = parse.(Int, split(args[i + 1], ",")); i += 2
        elseif a == "--cutoff"
            cutoff = parse(Float64, args[i + 1]); i += 2
        elseif a == "--nsweeps"
            nsweeps = parse(Int, args[i + 1]); i += 2
        elseif a == "--help"
            println("""
Usage: julia --project=. ed_check.jl [options]
  --Ls <csv>      L 列表 (默认 8,12,16)
  --lams <csv>    λ 列表 (默认 0,0.6,0.9)
  --alphas <csv>  α 列表 golden|sqrt2|1pi|任意浮点 (默认 golden,sqrt2)
  --gap           额外核对电荷隙 Δc (每点多 2 次 DMRG，慢)
  --maxdim <csv>  bond-dim 计划 (默认 20,60,...,1000)
  --cutoff <float> 截断阈值 (默认 1e-8)
  --nsweeps <int>  sweep 数 (默认 8)
""")
            return
        else
            error("unknown arg: $a")
        end
    end

    v, w, phi = 0.7, 1.0, 0.0

    println("="^72)
    println("G2 闸门：U=0 DMRG vs 自由费米子 ED（OBC，半满）")
    println("="^72)
    println("v=$v w=$w φ=$phi  maxdim=[$(maxdim[1]),...,$(maxdim[end])]  " *
            "nsweeps=$nsweeps  cutoff=$cutoff  tol=$tol")
    println()

    npassE = 0
    nfailE = 0
    npassG = 0
    nfailG = 0
    for L in Ls, lam in lams, alpha in alphas
        E0_ed, gap_ed = ed_reference(L, v, w, lam, alpha, phi)
        hoppings, _ = qp_hoppings(L, v, w, lam, alpha, phi)
        sites = siteinds("Electron", L; conserve_qns=true)
        seed_base = (L, v, w, lam, alpha, phi, 0.0)
        E0_dmrg, _ = run_dmrg_for_sector(
            sites, 0.0, 0.0, 0.0; hoppings=hoppings,
            maxdim=maxdim, nsweeps=nsweeps, cutoff=cutoff, outputlevel=0,
            seed=hash(seed_base),
        )
        dE = abs(E0_dmrg - E0_ed)
        ok = dE < tol
        ok && (npassE += 1)
        (!ok) && (nfailE += 1)
        @printf("L=%-3d λ=%-5.3g α=%-10.8f | E0_DMRG=%.12f E0_ED=%.12f |ΔE|=%.2e  %s\n",
                L, lam, alpha, E0_dmrg, E0_ed, dE, ok ? "PASS" : "FAIL")

        if check_gap
            n = L ÷ 2
            ep = run_dmrg_for_sector(sites, 0.0, 0.0, 0.0; hoppings=hoppings,
                    n_up=n + 1, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                    cutoff=cutoff, outputlevel=0, seed=hash((seed_base, :plus)))[1]
            em = run_dmrg_for_sector(sites, 0.0, 0.0, 0.0; hoppings=hoppings,
                    n_up=n - 1, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                    cutoff=cutoff, outputlevel=0, seed=hash((seed_base, :minus)))[1]
            gap_dmrg = ep + em - 2.0 * E0_dmrg
            dg = abs(gap_dmrg - gap_ed)
            dg_rel = dg / max(abs(gap_ed), 1e-12)
            okg = dg_rel < 1e-4      # Δc 是 3 能量之差，误差相加 -> 用相对阈值
            okg && (npassG += 1)
            (!okg) && (nfailG += 1)
            @printf("       Δc:  DMRG=%.10f  ED=%.10f  |Δ|=%.2e (rel %.1e)  %s\n",
                    gap_dmrg, gap_ed, dg, dg_rel, okg ? "PASS" : "FAIL")
        end
    end

    println()
    println("E0 : PASS=$npassE  FAIL=$nfailE  (绝对阈值 tol=$tol)")
    if check_gap
        println("Δc : PASS=$npassG  FAIL=$nfailG  (相对阈值 1e-4；Δc 为三能量之差，误差相加)")
    end
    if nfailE == 0 && nfailG == 0
        println("→ G2 通过 ✅")
    else
        println("→ G2 未通过 ❌ 请把上面 FAIL 行贴给我")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_check()
end
