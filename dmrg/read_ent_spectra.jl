# read_ent_spectra.jl -- 读 DMRG 输出里的 ent_spectra 并检验多重度结构
#
# 背景 / 要检验什么
# -----------------
# 之前所有分析都用 SvN / SvN9（纠缠熵，一个数），从没用过 `ent_spectra`（纠缠谱）。
# 而纠缠谱恰恰是**对称性直接预言了签名的特征**：
#
#   1. 纯 Hubbard（SU(2) 严格）⇒ 任意切口的纠缠谱必须按 SU(2) 多重态组织：
#      每个能级的多重度 = 2S+1 = 1, 3, 5, ...
#      （违反它 = 数值破缺/收敛不足，是免费的误差探测器）
#   2. 若低能端出现 2 x (2S+1) 的加倍（1,3,5 变成 2,6,10 …）
#      ⇒ 切口两侧各带一个"半个零模"，即 Li-Haldane 的边模特征（拓扑侧）
#   3. Li-Haldane "纠缠隙"：低能多重组与上面体态之间的大间隔
#      ⇒ 它的位置/深度随 λ、U 怎么变，才是相变附近的信号
#
# 用法
# ----
#   julia --project=. read_ent_spectra.jl file1.jld2 [file2.jld2 ...]
#   julia --project=. read_ent_spectra.jl --tol 1e-3 *.jld2
#   julia --project=. read_ent_spectra.jl --csv out.tsv *.jld2
#
# 输出：每个 (λ,α,U) 一行，给 SvN9、前 n 个纠缠谱能级、多重度聚类的头几个、
#       以及前 8 个能级里最大的间隔（纠缠隙）和它的位置。

using JLD2
using Printf

const ARGS_TOL = 1e-3      # 多重度判定：相邻 ξ 差值小于此值视为简并

function getdata(path)
    d = load(path)
    if haskey(d, "data")
        return d["data"], d
    end
    return d, d
end

function cluster_sizes(x::Vector{Float64}, tol::Float64; nmax::Int=8)
    xs = sort(x[.!isnan.(x)])
    n = min(length(xs), nmax)
    n == 0 && return Int[], 0.0, 0
    sizes = Int[]
    cur = 1
    for i in 1:(n - 1)
        if abs(xs[i + 1] - xs[i]) <= tol
            cur += 1
        else
            push!(sizes, cur)
            cur = 1
        end
    end
    push!(sizes, cur)
    # 前 n 个里面最大的相邻间隔 = 纠缠隙
    gap, pos = 0.0, 0
    for i in 1:(n - 1)
        g = xs[i + 1] - xs[i]
        if g > gap
            gap, pos = g, i
        end
    end
    return sizes, gap, pos
end

function report(path::String, tol::Float64, csv::Union{Nothing,IO})
    data, _ = getdata(path)
    L = get(data, "L", -1)
    nsave = get(data, "n_eig_save", -1)
    lams = get(data, "lam_arr", Float64[])
    alphas = get(data, "alpha_arr", Float64[])
    Us = get(data, "U_arr", Float64[])
    println()
    println("="^100)
    @printf("file: %s\n", path)
    @printf("  L=%s  n_eig_save=%s  nλ=%d nα=%d nU=%d  φ=%s\n",
            L, nsave, length(lams), length(alphas), length(Us),
            get(data, "phi", NaN))
    if !haskey(data, "ent_spectra")
        println("  ⚠️ 没有 ent_spectra 字段。可用字段：")
        println("  ", join(sort(collect(keys(data))), ", "))
        return
    end
    es = data["ent_spectra"]
    svn9 = get(data, "ent_entropies_win", nothing)
    chi = get(data, "max_bond_dim", nothing)
    capped = get(data, "chi_capped", nothing)
    # 轴标签：新格式有 lam_arr/alpha_arr/U_arr；旧格式（均匀 SSH）没有，
    # 这时退化成下标，并把文件里实际存在的 *_arr 打出来。
    axnames = sort([k for k in keys(data) if endswith(String(k), "_arr")])
    lamv = haskey(data, "lam_arr") ? Float64.(data["lam_arr"]) : Float64.(1:size(es, 1))
    alev = haskey(data, "alpha_arr") ? Float64.(data["alpha_arr"]) : Float64.(1:size(es, 2))
    Ulev = haskey(data, "U_arr") ? Float64.(data["U_arr"]) : Float64.(1:size(es, 3))
    @printf("  ent_spectra 尺寸 = %s   可用轴: %s\n",
            size(es), isempty(axnames) ? "(无)" : join(axnames, ","))
    println()
    @printf("  %-6s %-6s %-8s %-4s %-10s %-42s %-12s %-8s\n",
            "lam", "U", "SvN9", "χ", "多重度(前8)", "ξ(1..6)", "纠缠隙@位置", "flag")
    println("  " .* "-"^96)
    for i in eachindex(lamv), k in eachindex(Ulev), j in eachindex(alev)
        spec = vec(es[i, j, k, :])
        all(isnan, spec) && continue
        x = Float64.(spec)
        sizes, gap, pos = cluster_sizes(x, tol)
        sv = svn9 === nothing ? NaN : Float64(svn9[i, j, k])
        c = chi === nothing ? -1 : Int(chi[i, j, k])
        capflag = (capped === nothing) ? false : Bool(capped[i, j, k])
        xs = sort(x[.!isnan.(x)])
        head6 = join([@sprintf("%.4f", v) for v in xs[1:min(6, length(xs))]], " ")
        flag = capflag ? "χcap" : ""
        @printf("  %-6.3f %-6.4g %-8.4f %-4d %-10s %-42s %.4f@%-5d %-8s\n",
                lamv[i], Ulev[k], sv, c, string(sizes), head6, gap, pos, flag)
        if csv !== nothing
            println(csv, join([path, lamv[i], Ulev[k], alev[j], sv,
                               join(sizes, ":"), gap, pos,
                               c, capflag,
                               join([@sprintf("%.6f", v) for v in xs], ",")],
                              "\t"))
        end
    end
end

function main()
    tol = ARGS_TOL
    csvpath = nothing
    files = String[]
    i = 1
    while i <= length(ARGS)
        a = ARGS[i]
        if a == "--tol"
            tol = parse(Float64, ARGS[i + 1]); i += 2
        elseif a == "--csv"
            csvpath = ARGS[i + 1]; i += 2
        else
            push!(files, a); i += 1
        end
    end
    isempty(files) && (println("用法: julia read_ent_spectra.jl [--tol 1e-3] file.jld2 ..."); return)
    csv = nothing
    if csvpath !== nothing
        csv = open(csvpath, "w")
        println(csv, join(["file", "lam", "U", "ialpha", "SvN9",
                           "mult_sizes", "es_gap", "es_gap_pos", "chi", "chi_capped", "xi"], "\t"))
    end
    for f in files
        try
            report(f, tol, csv)
        catch e
            println("  ❌ 读 $(f) 失败: ", e)
        end
    end
    csv !== nothing && close(csv)
    println()
    println("看什么（2026-11-06 已按自由费米子精确 ES 校正）：")
    println("  · 多重度应是 SU(2) 多重态 2S+1 = 1,2,3…；4/6 通常是 (自旋)x(电荷扇区) 的组合。")
    println("  · ⚠️ 【已推翻】2 重简并**不是** Li-Haldane 边模加倍：U=0 的精确 ES 在")
    println("    λ_topo=0.9165 处没有任何结构变化（w 键恒 4 重、v 键恒 1 重），且 U=0 在所有")
    println("    λ 都是 Δ1=0 ⇒ 没有可差分的 U=0 基准。详见 tier2 §9.20。")
    println("  · Δ1 = ξ2-ξ1 从 ≈3 掉到 0 是 **λ_c（边模塌缩）** 的标记 ⇒ 属于问题 B，不是问题 A。")
    println("  · ⚠️ 纠缠谱只取中心一个键：L=50 中心是 w 键、L=80 是 v 键 ⇒ **不能跨 L 比较**。")
end

main()
