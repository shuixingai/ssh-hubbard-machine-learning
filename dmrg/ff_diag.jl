# ff_diag.jl — U=0 自由费米子精确诊断（只依赖 LinearAlgebra，不用 ITensors）
# =============================================================================
# 为什么需要它：
#   L=50/80 的 U=0 DMRG 在 30 sweeps 后 E0 仍以 ~2.5e-5/sweep 线性下滑、χ 撑到 743，
#   而 L=16 时 G2 完全通过。必须在不靠 DMRG 的前提下回答三个问题：
#     (1) 精确 E0 是多少 —— DMRG 到底还差多远；
#     (2) 费米面附近有没有近简并/零模 —— DMRG 卡住的机理；
#     (3) 中心 cut 的精确纠缠熵 SvN，以及达到截断阈值 δ 需要多少 Schmidt 数 χ(δ)
#         —— 判断 χ=743 是"物理必需"还是"数值浪费"。
#
# 模型（与 ssh_dmrg.jl / ed_check.jl 完全一致）：
#   L 格点链，键 j=1..L-1 的跳跃 -hoppings[j]；
#     j 奇 -> 胞内 v
#     j 偶 -> 胞间 w_n = w(1 + λ cos(2πα n + φ))，n 从 0 起
#   半满：填充最低 L/2 个单粒子能级，每个自旋各一份 -> E0 = 2 Σ_{k≤L/2} ε_k
#
# 熵：全态 = |Φ>_up ⊗ |Φ>_down（同组空间轨道），故 S_total = 2 * S_spinless。
#   S_spinless 用 Peschel：对 cut A 的关联矩阵 C_A = V_occ V_occ^T 取本征值 ζ，
#     S = -Σ [ζ log ζ + (1-ζ) log(1-ζ)]
#   压缩后的约化密度矩阵本征值（= 平方 Schmidt 值）为 ∏_i x_i，x_i ∈ {ζ_i, 1-ζ_i}，
#   故 χ(δ) = 使累计权重 ≥ 1-δ 的最少项数。
#
# 用法：
#   julia --project=. ff_diag.jl --Ls 50,80 --lams 0.3,0.6,0.99 --alphas golden
#   julia --project=. ff_diag.jl --Ls 50 --lams 0.6 --alphas golden --phi 0.0
# =============================================================================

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

"""与 ssh_dmrg.jl 中 qp_hoppings 逐元素一致（长度 L-1，1-based）。"""
function qp_hoppings(L, v, w, lam, alpha, phi)
    ncell = L ÷ 2
    wn = [w * (1.0 + lam * cos(2.0 * pi * alpha * (n - 1) + phi)) for n in 1:(ncell + 1)]
    return [isodd(j) ? v : wn[(j - 2) ÷ 2 + 1] for j in 1:(L - 1)]
end

function hop_matrix(L, hoppings)
    h = zeros(L, L)
    for j in 1:(L - 1)
        h[j, j + 1] = -hoppings[j]
        h[j + 1, j] = -hoppings[j]
    end
    return h
end

"""把 ζ 压到 (eps, 1-eps)，避免 log(0)。"""
clampz(z, eps=1e-15) = min(max(z, eps), 1.0 - eps)

"""χ(δ)：累计平方 Schmidt 权重达到 1-δ 所需的最少 Schmidt 数。"""
function chi_needed(logw_list, delta)
    # logw_list: 全部 2^k 个对数权重（已从大到小排序）
    tot = 0.0
    cum = 0.0
    for (i, lw) in enumerate(logw_list)
        cum += exp(lw)
        tot += 1
        cum >= 1.0 - delta && return i
    end
    return length(logw_list)
end

function diag_point(L, v, w, lam, alpha, phi; chi_deltas=(1e-8, 1e-10), kmax=24)
    hoppings = qp_hoppings(L, v, w, lam, alpha, phi)
    h = hop_matrix(L, hoppings)
    F = eigen(Symmetric(h))
    ev = F.values                      # 升序
    nfill = L ÷ 2
    E0 = 2.0 * sum(@view ev[1:nfill])
    dEc = ev[nfill + 1] - ev[nfill]
    epsF = ev[nfill]

    # 费米面邻域能级（查近简并 / 零模）
    lo = max(1, nfill - 2)
    hi = min(L, nfill + 2)
    near = [(i, ev[i]) for i in lo:hi]

    # ── 精确纠缠：中心 cut A = 1:m ──
    m = L ÷ 2
    occ = F.vectors[:, 1:nfill]        # L × nfill
    C = occ * occ'                     # <c†_j c_i>
    CA = Symmetric(C[1:m, 1:m])
    zeta = eigvals(CA)
    zeta = clampz.(real.(zeta))

    S1 = -sum(z * log(z) + (1 - z) * log(1 - z) for z in zeta)
    SvN = 2.0 * S1                     # 自旋二重

    # 活跃模（ζ 既不 ≈0 也不 ≈1）
    active = [z for z in zeta if 1e-12 < z < 1 - 1e-12]
    k = length(active)

    chi = Dict{String,Any}()
    if k <= kmax
        lz = [log(z) for z in active]
        lo_ = [log(1 - z) for z in active]
        weights = Float64[]
        for mask in 0:(2^k - 1)
            lw = 0.0
            for i in 1:k
                lw += ((mask >> (i - 1)) & 1) == 1 ? lz[i] : lo_[i]
            end
            push!(weights, lw)
        end
        sort!(weights, rev=true)
        for d in chi_deltas
            chi[@sprintf("%.0e", d)] = chi_needed(weights, d)
        end
    else
        for d in chi_deltas
            chi[@sprintf("%.0e", d)] = ">2^$k"
        end
    end

    # 边界权重诊断：费米面两侧两个轨道在两端 3 个格点上的权重（查边模 / cat 态）
    edgeinfo = Any[]
    for idx in (nfill, nfill + 1)
        wv = abs2.(F.vectors[:, idx])
        push!(edgeinfo, (idx, ev[idx], sum(wv[1:min(3, L)]),
                         sum(wv[max(1, L - 2):L]), maximum(wv), argmax(wv)))
    end

    return (; E0, dEc, epsF, near, SvN, k, chi, zeta, edgeinfo)
end

function main_diag()
    Ls = [50, 80]
    lams = [0.3, 0.6, 0.99]
    alphas = [ALPHA_GOLDEN]
    phi = 0.0
    v, w = 0.7, 1.0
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
        elseif a == "--phi"
            phi = parse(Float64, args[i + 1]); i += 2
        else
            error("unknown arg: $a")
        end
    end

    println("="^104)
    println("U=0 自由费米子精确诊断（OBC，半满，v=$v, w=$w, φ=$phi）")
    println("model: bond j odd -> v ; j even -> w*(1+λcos(2παn+φ)), n 从 0 起")
    println("="^104)
    println()

    for L in Ls, lam in lams, alpha in alphas
        r = diag_point(L, v, w, lam, alpha, phi)
        @printf("L=%-3d λ=%-6.3f α=%.10f\n", L, lam, alpha)
        @printf("   E0_ED   = %.12f      (E0/L = %.9f)\n", r.E0, r.E0 / L)
        @printf("   Δc_ED   = %.10f      ε_F = %.10f\n", r.dEc, r.epsF)
        @printf("   费米面邻域能级: ")
        for (idx, e) in r.near
            @printf("[%d]=%.8f ", idx, e)
        end
        println()
        @printf("   SvN(中心cut) = %.6f   (spinless %.6f ×2)   活跃模 k = %d\n",
                r.SvN, r.SvN / 2, r.k)
        print("   χ(δ): ")
        for (kk, vv) in sort(collect(r.chi), by=x -> first(x))
            print("δ=$(kk) -> $(vv)   ")
        end
        println()
        print("   边界权重: ")
        for (idx, e, wl, wr, wmax, imax) in r.edgeinfo
            @printf("orb[%d] ε=%+.8f 左3=%.3f 右3=%.3f 峰=%.3f@%d  ", idx, e, wl, wr, wmax, imax)
        end
        println()
        println()
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_diag()
end
