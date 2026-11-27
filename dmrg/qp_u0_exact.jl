# qp_u0_exact.jl — U=0 精确自由费米子生产表（Tier-2 网格的 U=0 整行）
# =============================================================================
# 为什么不用 DMRG 跑 U=0（2026-10-24 诊断结论）：
#   λ < λ_topo = √(1−(2v/w−1)²) 时链子是**拓扑相**，半满费米面正坐在零能边模上
#   （能级精确对称在 ±δ/2，δ ~ e^{−L}）。DMRG 分辨不了这个指数小的劈裂，会在
#   「电子在左端」与「电子在右端」之间漂移成 cat 态 ⇒ χ 暴涨、E0 线性下滑、永不收敛。
#   实测 L=50 λ=0.6：DMRG 用 χ=743 烧 2629 s，而真实态截断 1e-8 只需 χ=38。
#   本脚本走精确对角化（秒级、无误差），并顺手给出边模判别。
#
# 输出三件套（对应 (c) 体量观测量的 1/2/3）：
#   (1) bulk_gap = ε_{nfill+2} − ε_{nfill−1}   —— 跨过边模对的体隙（U=0 专有）
#       dEc      = ε_{nfill+1} − ε_{nfill}     —— 常规半满电荷隙（λ<λ_topo 时=边模劈裂）
#   (2) dln_mid / dBmid                      —— 中心区（两端各去 n_edge 站）的 δn / δB
#   (3) SvN_center                           —— 中心 cut 的纠缠熵
#   附：docc_mid、χ(δ)、边模判别、密度剖面
#
# 用法：
#   julia --project=. qp_u0_exact.jl --Ls 8,12 --lams 0.6 --alphas golden          # 烟测
#   julia --project=. qp_u0_exact.jl --Ls 50,80 --lams 0.3,0.6,0.75,0.9,0.95,0.99 \
#                                    --alphas golden,sqrt2,1pi --out u0_exact.tsv
# =============================================================================

include("ff_diag.jl")   # 复用 qp_hoppings / hop_matrix / ALPHA_* / parse_*

# ── 中心区窗口 ──────────────────────────────────────────────────────────────

"""两端各去掉 n_edge 个格点/键，返回 (site_lo, site_hi, bond_lo, bond_hi)。"""
function bulk_window(L::Int, n_edge::Int)
    s_lo, s_hi = n_edge + 1, L - n_edge
    b_lo, b_hi = n_edge + 1, L - n_edge - 1
    return s_lo, s_hi, b_lo, b_hi
end

# ── 单点精确观测量 ──────────────────────────────────────────────────────────

function exact_row(L, v, w, lam, alpha, phi; n_edge::Int, deltas=(1e-8, 1e-10),
                   kmax::Int=24)
    hoppings = qp_hoppings(L, v, w, lam, alpha, phi)
    h = hop_matrix(L, hoppings)
    F = eigen(Symmetric(h))
    ev = F.values                       # 升序
    nfill = L ÷ 2

    E0 = 2.0 * sum(@view ev[1:nfill])
    dEc = ev[nfill + 1] - ev[nfill]
    epsF = ev[nfill]

    # (1) 体隙：跨过边模对 (nfill, nfill+1) 的那一对能级
    bulk_gap = (nfill - 1 >= 1 && nfill + 2 <= L) ? ev[nfill + 2] - ev[nfill - 1] : NaN

    occ = F.vectors[:, 1:nfill]
    C = occ * occ'                      # 无自旋关联矩阵 <c†_j c_i>
    rho = 2.0 .* real.(diag(C))         # 自旋求和后的格点密度，半满时 ≈ 1

    # (3) 中心 cut 纠缠熵（Peschel）：全态 = |Φ>↑ ⊗ |Φ>↓ ⇒ S_total = 2·S_spinless
    m = L ÷ 2
    zeta = clampz.(real.(eigvals(Symmetric(C[1:m, 1:m]))))
    SvN = 2.0 * (-sum(z * log(z) + (1 - z) * log(1 - z) for z in zeta))

    # (3b) 中心 9 键平均 SvN（2026-10-25）：
    #   单键 SvN 有 2 站周期振荡（切强键 vs 切弱键差 0.37–0.75），而 N÷2 在 L=50
    #   落在弱键、在 L=80 落在强键 ⇒ 不同 L 的单键 SvN 不可比。取中心 9 键平均后
    #   U=0 的 L=50..200 极差从 34% 降到 3.7%。
    nb = 9
    hb = nb ÷ 2
    sacc = 0.0
    nacc = 0
    for cut in (m - hb):(m + hb)
        2 <= cut <= L - 2 || continue
        zc = clampz.(real.(eigvals(Symmetric(C[1:cut, 1:cut]))))
        sacc += 2.0 * (-sum(z * log(z) + (1 - z) * log(1 - z) for z in zc))
        nacc += 1
    end
    SvN_win = nacc > 0 ? sacc / nacc : NaN

    # 所需 Schmidt 数 χ(δ)
    active = [z for z in zeta if 1e-12 < z < 1 - 1e-12]
    k = length(active)
    chi = Dict{Float64,Int}()
    if k <= kmax
        lz = [log(z) for z in active]
        lz1 = [log(1 - z) for z in active]
        logw = Vector{Float64}(undef, 2^k)
        for mask in 0:(2^k - 1)
            s = 0.0
            for i in 1:k
                s += ((mask >> (i - 1)) & 1) == 1 ? lz[i] : lz1[i]
            end
            logw[mask + 1] = s
        end
        sort!(logw, rev=true)
        for d in deltas
            cum = 0.0
            idx = length(logw)
            for (i, lw) in enumerate(logw)
                cum += exp(lw)
                if cum >= 1.0 - d
                    idx = i
                    break
                end
            end
            chi[d] = idx
        end
    end

    # (2) 中心区 δn / δB / docc
    s_lo, s_hi, b_lo, b_hi = bulk_window(L, n_edge)
    dln_mid = NaN
    docc_mid = NaN
    d_lo, d_hi = max(1, s_lo), min(L, s_hi)
    if d_hi >= d_lo
        dln_mid = sum((-1.0)^i * rho[i] for i in d_lo:d_hi) / (d_hi - d_lo + 1)
        # docc_i = <n_up n_dn> = (<n_i>/2)^2 （Slater 行列式无自旋关联）
        docc_mid = sum((rho[i] / 2)^2 for i in d_lo:d_hi) / (d_hi - d_lo + 1)
    end
    dBmid = NaN
    if b_hi >= b_lo
        # B_b = <c†_b↑ c_{b+1}↑ + h.c.> + (↓) = 4·Re C[b,b+1]（两个自旋各 2·Re C）
        dBmid = sum((-1.0)^b * 4.0 * real(C[b, b + 1]) for b in b_lo:b_hi) /
                (b_hi - b_lo + 1)
    end

    # 边模判别：① 费米面能级相对「到上一层体带」的距离极小（尺度无关）；② 该轨道两端权重高
    wv = abs2.(F.vectors[:, nfill])
    ned = max(1, min(3, L ÷ 10))
    edge_w = sum(wv[1:ned]) + sum(wv[(L - ned + 1):L])
    bulk_sep = (nfill + 2 <= L) ? (ev[nfill + 2] - ev[nfill + 1]) : NaN
    is_edge = isfinite(bulk_sep) && (abs(epsF) < 0.01 * bulk_sep) && (edge_w > 0.10)

    return (; E0, dEc, bulk_gap, epsF, SvN, SvN_win, dln_mid, dBmid, docc_mid,
            chi, k, is_edge, edge_w, peak=argmax(wv))
end

# ── 主流程 ──────────────────────────────────────────────────────────────────

function main_u0()
    Ls = [50, 80]
    lams = [0.3, 0.6, 0.75, 0.9, 0.95, 0.99]
    alphas = [ALPHA_GOLDEN]
    phi = 0.0
    v, w = 0.7, 1.0
    n_edge = nothing
    out = nothing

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
        elseif a == "--edge-sites"
            n_edge = parse(Int, args[i + 1]); i += 2
        elseif a == "--out"
            out = strip(args[i + 1]); i += 2
        elseif a == "--help"
            println("""
Usage: julia --project=. qp_u0_exact.jl [options]
  --Ls <csv>          L 列表 (默认 50,80)
  --lams <csv>        λ 列表 (默认 0.3,0.6,0.75,0.9,0.95,0.99)
  --alphas <csv>      α 列表 golden|sqrt2|1pi|浮点 (默认 golden)
  --phi <float>       相位 (默认 0.0)
  --edge-sites <int>  中心区两端各去掉的格点数 (默认 max(2, round(0.10L)))
  --out <path>        额外写出 TSV
""")
            return
        else
            error("unknown arg: $a")
        end
    end

    lam_topo = sqrt(max(0.0, 1.0 - (2.0 * v / w - 1.0)^2))

    println("="^112)
    println("U=0 精确自由费米子生产表（OBC，半满，v=$v, w=$w, φ=$phi）")
    println("λ_topo = √(1−(2v/w−1)²) = $(round(lam_topo, digits=10))")
    println("  λ < λ_topo 时半满费米面坐零能边模 ⇒ dEc 是边模杂化劈裂(→0)，bulk_gap 才是体隙")
    println("="^112)
    println()

    hdr = ("L", "lam", "alpha", "E0", "E0/L", "dEc", "bulk_gap", "epsF",
           "SvN", "SvN9", "dln_mid", "dBmid", "docc_mid", "chi1e8", "chi1e10",
           "edge?", "edgew", "peak", "nedge")
    fmt = "%-5s %-6s %-14s %-20s %-13s %-12s %-12s %-12s %-9s %-9s %-11s %-11s %-9s %-6s %-7s %-6s %-6s %-5s %-5s"

    rows = String[]
    push!(rows, join(hdr, "\t"))

    pfmt = Printf.Format(fmt)
    println(Printf.format(pfmt, hdr...))
    println("-"^112)

    for L in Ls, lam in lams, alpha in alphas
        ne = n_edge === nothing ? max(2, round(Int, 0.10 * L)) : n_edge
        r = exact_row(L, v, w, lam, alpha, phi; n_edge=ne)

        chi8 = haskey(r.chi, 1e-8) ? string(r.chi[1e-8]) : ">2^$(r.k)"
        chi10 = haskey(r.chi, 1e-10) ? string(r.chi[1e-10]) : ">2^$(r.k)"
        tag = lam < lam_topo ? "TOPO" : "TRIV"

        cells = (string(L), @sprintf("%.3f", lam), @sprintf("%.10f", alpha),
                 @sprintf("%.12f", r.E0), @sprintf("%.9f", r.E0 / L),
                 @sprintf("%.6e", r.dEc), @sprintf("%.6e", r.bulk_gap),
                 @sprintf("%+.6e", r.epsF), @sprintf("%.4f", r.SvN),
                 @sprintf("%.4f", r.SvN_win),
                 @sprintf("%.6e", r.dln_mid), @sprintf("%.6e", r.dBmid),
                 @sprintf("%.6f", r.docc_mid), chi8, chi10,
                 (r.is_edge ? "yes" : "no"), @sprintf("%.3f", r.edge_w),
                 string(r.peak), string(ne))
        println(Printf.format(pfmt, cells...))
        push!(rows, join(cells, "\t"))

        println("      └─ $tag" * (r.is_edge ? "（边模坐半满）" : "（体态坐半满）"))
    end

    println()
    println("说明：dEc = ε_{nfill+1}−ε_{nfill}（常规半满电荷隙）；bulk_gap = ε_{nfill+2}−ε_{nfill−1}（跨过边模对）")
    println("      dln_mid / dBmid / docc_mid / SvN 均只取中心区，避开两端边模")
    println("      χ(δ) = 达到截断阈值 δ 所需 Schmidt 数（DMRG 的 maxdim 只需覆盖它）")
    println("      edge? = ①|ε_F| < 0.01×(到上一层体带的距离) 且 ②该轨道两端权重 > 0.10")
    println()
    println("⚠️ U=0 的手征（二分）对称性使体密度精确为 ρ=1：")
    println("     ⇒ dln_mid ≡ 0、docc_mid ≡ 0.25 是**精确恒等式，不是坏点**；")
    println("     ⇒ 它们在这里是 U=0 的**零基线**，价值在于 U≠0 会破坏手征对称性使它们偏离 0/0.25。")
    println("     ⇒ 真正携带 U=0 信息的体量是 bulk_gap、SvN、dBmid（后者由相位/有限尺寸主导）。")

    if out !== nothing
        open(out, "w") do io
            for r in rows
                println(io, r)
            end
        end
        println()
        println("TSV -> $(out)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_u0()
end
