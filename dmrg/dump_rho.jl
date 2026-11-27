# dump_rho.jl —— 从 DMRG 存下的 jld2 里读 density_profiles，逐点打印 ρ_i + 相位符号
#
# 目的：判定 V>U/2 那个态到底是 (2,0) CDW、域壁、还是 PH 对称的 cat。
#       第 (i) 关的"标签真伪"检查，零机时（数据已在盘上）。
#
# 用法：
#   julia --project=. dump_rho.jl <file1.jld2> [file2.jld2 ...] [字段名]
#
#   · 以 .jld2 结尾的参数一律当文件；其余参数当字段名（默认 density_profiles）
#   · ★ 自动脱掉 `data` 那层壳：有的文件是 jldsave(f; data=...) 写的（顶层只有 "data"），
#     有的是平铺的。两种都能读，不用先记哪个是哪种。
#
# 打印内容：
#   1) 全部字段名 + 类型 + size  ← **这就是「检索字段名」的指令，不用另外找**
#   2) 每一点：ρ_i（每行 8 个）、mean/min/max、stagger
#      stagger = Σ(−1)^i ρ_i / L（1-based，i=1 取 −1）
#   3) ★ 新增 sig：相位符号序列 (ρ_i − 1)·(−1)^i 的符号，以及翻转处（= 域壁位置）
#
# ⚠️ 判读（sig 那一行）：
#   · 全 "+" 或全 "−"           ⇒ 单一相位的 uniform CDW（无域壁）
#   · 一段 "−" 后翻成 "+"       ⇒ 一个域壁；翻转处就是 wall 所在的 bond
#   · 符号乱跳                  ⇒ 振幅过小（已进入无序区），判读无效
#   · 三种初态给出三个不同的 wall 位置、而能量只差 1e−3 量级
#     ⇒ wall 位置是一个额外的离散自由度，任何"空间分辨但没做平移平均"的量都会随它跳
#        （`δn_mid` 就是这么废掉的；`A_ρ` 因为对 wall 位置近似免疫才活下来）

using JLD2, Printf

const FIELD_DEFAULT = "density_profiles"

function pick(d, names)
    for n in names
        haskey(d, n) && return d[n]
    end
    return nothing
end

function dump_one(path::AbstractString, field::AbstractString)
    d    = load(path)
    data = haskey(d, "data") ? d["data"] : d

    println("="^72)
    println("文件: ", path)
    println("="^72)
    println("字段清单:")
    for k in sort(collect(keys(data)))
        v  = data[k]
        sz = try string(size(v)) catch; "?" end
        println("  ", rpad(string(k), 24), rpad(string(typeof(v)), 32), sz)
    end

    if !haskey(data, field)
        println("\n⚠️ 没有字段 ", field, " ⇒ 只列清单。")
        return
    end

    A   = data[field]
    szs = size(A)
    nd  = length(szs)
    println("\n", field, "  size = ", szs, "  (ndims=", nd, ")")
    Vv = pick(data, ("V",))
    Vv === nothing || println("  ★ V = ", Vv, "   L = ", pick(data, ("L",)),
                              "   v = ", pick(data, ("v",)), "   w = ", pick(data, ("w",)))

    # ★ 新旧两种 schema 的字段名不同（lam_arr/lams、alpha_arr/alphas、U_arr/Us），
    #   用 pick 逐个试，不要写跨行三元（Julia 的 `? :` 断行会 parse 失败）。
    lams   = pick(data, ("lam_arr", "lams"))
    alphas = pick(data, ("alpha_arr", "alphas"))
    Us     = pick(data, ("U_arr", "Us"))

    # 统一成 (n1, n2, n3, L) 四维视图
    grid = nothing
    if nd == 4
        grid = A
    elseif nd == 2 && szs[2] >= 2          # 老式 (n_points, L)
        Lg = szs[2]
        n1 = lams   === nothing ? szs[1] : length(lams)
        n2 = alphas === nothing ? 1      : length(alphas)
        n3 = Us     === nothing ? 1      : length(Us)
        grid = (n1 * n2 * n3 == szs[1]) ? reshape(A, n1, n2, n3, Lg) :
                                          reshape(A, szs[1], 1, 1, Lg)
    else
        println("\n⚠️ 形状不认识（ndims=", nd, "），只打印前两行：")
        for r in 1:min(2, szs[1])
            println("  A[", r, ", :] = ", A[r, :])
        end
    end

    grid === nothing && return
    s1, s2, s3, L = size(grid)
    for i1 in 1:s1, i2 in 1:s2, i3 in 1:s3
        rho = [Float64(grid[i1, i2, i3, r]) for r in 1:L]
        t1 = lams   === nothing ? "i=$(i1)" : "λ=$(lams[i1])"
        t2 = alphas === nothing ? "j=$(i2)" : "α=$(round(alphas[i2], digits=4))"
        t3 = Us     === nothing ? "k=$(i3)" : "U=$(Us[i3])"
        println("\n--- ", t1, "   ", t2, "   ", t3)
        en = pick(data, ("energies",))
        if en !== nothing && ndims(en) == 3
            @printf("   E0 = %.9f", Float64(en[i1, i2, i3]))
            ch = pick(data, ("max_bond_dim",));  ch  === nothing || print("   χ = ", ch[i1, i2, i3])
            cp = pick(data, ("chi_capped",));    cp  === nothing || print("   capped = ", cp[i1, i2, i3])
            println()
        end
        for r in 1:L
            @printf("%3d:%7.4f  ", r, rho[r])
            r % 8 == 0 && println()
        end
        println()

        # ★ 2026-11-11：扣**实际**平均密度，不硬编码 1.0。
        #   掺杂（n=N/L ≠ 1）时，用 1.0 会让 sig 带 (n−1)(−1)^i 的假交替，
        #   幅度 |n−1| 常常压过真信号（n=0.9375 时 0.0625）。半满时 mean=1.0，逐位兼容。
        nu   = sum(rho) / L
        sig  = [(rho[r] - nu) * (-1.0)^r for r in 1:L]
        mx   = maximum(abs.(sig))
        h    = L ÷ 2
        sL   = sum(sig[1:h]) / h
        sR   = sum(sig[(h + 1):L]) / (L - h)
        @printf("   ν (实际平均密度) = %.6f\n", nu)

        @printf("   mean=%.4f  min=%.4f  max=%.4f  stagger=%.4f  max|sig|=%.4f\n",
                sum(rho) / L, minimum(rho), maximum(rho),
                sum(((-1.0)^r) * rho[r] for r in 1:L) / L, mx)

        # ★ max|sig| 太小 ⇒ ρ 基本均匀，相位符号全是数值噪声，判墙无意义
        if mx < 0.02
            println("   无调制（max|sig| < 0.02）⇒ ρ 基本均匀，不判墙")
            continue
        end

        # ★ 只有两侧振幅都够大的符号翻转才算域壁；振幅过零处的翻转是振荡节点，不是墙
        thr   = 0.1 * mx
        walls = [r for r in 1:(L - 1)
                 if sig[r] * sig[r + 1] < 0 && abs(sig[r]) > thr && abs(sig[r + 1]) > thr]

        D    = min(abs(sL), abs(sR))    # ★ 推荐的序参量：PH-偶 + 对墙偏离中心自惩罚

        println("   sig:  ", join([x > 0 ? "+" : "-" for x in sig]))
        @printf("   stag_L=%+.4f  stag_R=%+.4f  D=%.4f  ⇒ ", sL, sR, D)
        if abs(sL) < 0.1 && abs(sR) < 0.1
            println("平滑调制（两半都≈0，不是两畴）")
        elseif sL * sR < 0
            println("**两畴 + 域壁**（两半反号）")
            println("   wall: ", isempty(walls) ? "无（阈值内未找到）" :
                              join(["bond " * string(w) for w in walls], ", "))
        else
            println("单相位（两半同号，无域壁）")
        end
    end
end

function main_dump()
    files = filter(a -> endswith(a, ".jld2"), ARGS)
    other = filter(a -> !endswith(a, ".jld2"), ARGS)
    isempty(files) && error("用法: julia --project=. dump_rho.jl <file1.jld2> [...] [字段名]")
    field = isempty(other) ? FIELD_DEFAULT : other[1]
    for f in files
        dump_one(f, field)
    end
    println("\n", "="^72)
end

main_dump()
