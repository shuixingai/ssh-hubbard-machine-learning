# dump_env.jl —— 判"体 CDW 是真的长程序"还是"边缘 Friedel 振荡"
#
# 背景（§9.32）：D = min(|stag_L|,|stag_R|) 被判死。原因有两条：
#   1. 剖面镜像对称 ⇒ stag_R = -stag_L 恒成立 ⇒ "两畴"分类和 D>0 都是结构性的，
#      跟有没有长程序无关。
#   2. λ=0 的剖面包络朝链中心单调衰减到 0.003 ⇒ 那是两端诱导的 Friedel 振荡。
#
# 本脚本只打一行/文件，核心一列是 env：
#   env = 中心两站振幅 / 肩部(0.15L..0.4L)平均振幅
#     env ≪ 1  ⇒ 朝中心衰减 ⇒ 边缘 Friedel ⇒ 无长程序
#     env ≈ 1  ⇒ 跨体平台   ⇒ 有长程序
# 另外打 masym = |sL+sR|/(|sL|+|sR|)：
#   λ=0 时 ≡ 0（镜像对称）；λ>0 偏离 0 才说明调制钉住了相位。数值很小别当主判据。
#
# 用法（注意：直接 glob *.jld2 会把 60+ 个无关文件全灌进来，所以用目录 + 过滤器）：
#   julia --project=. dump_env.jl <目录> [λ] [U]
#   julia --project=. dump_env.jl . 0.85 4.0
#   julia --project=. dump_env.jl . 0.0 4.0
#
# ★ nsweeps 列是防呆：nsweeps<20 的旧数据不可用（§9.30），要能一眼看出来。

using JLD2, Printf

function pick(d, names)
    for n in names
        haskey(d, n) && return d[n]
    end
    return nothing
end

function rows_of(path::AbstractString)
    d = load(path)
    data = haskey(d, "data") ? d["data"] : d
    haskey(data, "density_profiles") || return nothing
    A  = data["density_profiles"]
    sz = size(A)
    L  = sz[end]
    n  = length(A) ÷ L
    n < 1 && return nothing
    grid = reshape(Array(A), n, L)

    V    = pick(data, ("V",))
    Ls   = pick(data, ("L",))
    lams = pick(data, ("lam_arr", "lams"))
    Us   = pick(data, ("U_arr", "Us"))
    ch   = pick(data, ("max_bond_dim",))
    sw   = pick(data, ("nsweeps",))
    en   = pick(data, ("energies",))
    qs   = pick(data, ("n_stag_sq",))       # 电荷 S(π)，对破缺免疫（2026-11-09 新加）
    ms   = pick(data, ("stag_mag_sq",))     # 自旋 S(π)/L²，老文件里就有，从未读过

    out = NamedTuple[]
    for k in 1:n
        # lams/Us 的长度必须与点数一致，否则索引越界（老 schema 里可能只有一个值）
        lam = (lams === nothing || k > length(lams)) ? NaN : Float64(lams[k])
        U   = (Us   === nothing || k > length(Us))   ? NaN : Float64(Us[k])
        chi = (ch === nothing) ? 0 : Int(ch[k])
        ns  = (sw === nothing) ? 0 : Int(sw)
        e0  = (en === nothing) ? NaN : Float64(en[k])
        qpi = (qs === nothing) ? NaN : Float64(qs[k])
        mz2 = (ms === nothing) ? NaN : Float64(ms[k])

        rho = [Float64(grid[k, r]) for r in 1:L]
        # ★ 2026-11-10：扣除**实际**平均密度，而不是硬编码 1.0。
        #   掺杂（n ≠ 1）时，若用 1.0，sig 会带一个 (n−1)·(−1)^i 的假交替，
        #   幅度 |n−1| 往往比真信号还大（n=0.9375 时 0.0625）。半满时 mean=1.0，逐位兼容。
        nu  = sum(rho) / L
        sig = [(rho[r] - nu) * (-1.0)^r for r in 1:L]
        h   = L ÷ 2
        sL  = sum(sig[1:h]) / h
        sR  = sum(sig[(h + 1):L]) / (L - h)
        D   = min(abs(sL), abs(sR))
        den = abs(sL) + abs(sR)
        mas = den < 1e-14 ? 0.0 : abs(sL + sR) / den

        amp_c = (abs(sig[h]) + abs(sig[h + 1])) / 2
        lo = max(2, round(Int, 0.15 * L))
        hi = max(lo + 2, round(Int, 0.4 * L))
        amp_s = sum(abs.(sig[lo:hi])) / (hi - lo + 1)
        env = amp_s < 1e-14 ? NaN : amp_c / amp_s

        # ★ 符号串：看清"墙在哪"。|sig|<0.02 记为 "."（振幅太小，符号是数值噪声）
        sigstr = join([abs(s) < 0.02 ? "." : (s > 0 ? "+" : "-") for s in sig])

        push!(out, (lam=lam, V=Float64(V), U=U, L=Int(Ls), sw=ns, chi=chi, e0=e0, qpi=qpi, mz2=mz2,
                    sL=sL, sR=sR, D=D, mas=mas, env=env, amp_c=amp_c, amp_s=amp_s,
                    sigstr=sigstr))
    end
    return out
end

function main_env()
    isempty(ARGS) && error("用法: julia --project=. dump_env.jl <目录> [λ] [U]")
    dir = ARGS[1]
    flam = length(ARGS) >= 2 ? tryparse(Float64, ARGS[2]) : nothing
    fU   = length(ARGS) >= 3 ? tryparse(Float64, ARGS[3]) : nothing

    rows = NamedTuple[]
    nfile = 0
    for f in sort(readdir(dir; join=true))
        endswith(f, ".jld2") || continue
        nfile += 1
        r = try
            rows_of(f)
        catch e
            nothing
        end
        r === nothing && continue
        append!(rows, r)
    end

    sel = [r for r in rows
           if (flam === nothing || (isfinite(r.lam) && abs(r.lam - flam) < 1e-9)) &&
              (fU   === nothing || (isfinite(r.U)   && abs(r.U   - fU)   < 1e-9))]
    isempty(sel) && (println("扫了 ", nfile, " 个 jld2，没有匹配 λ/ U 的点。"); return)

    sort!(sel, by = r -> (r.L, r.U, r.lam, r.V, r.sw))
    println("扫了 ", nfile, " 个 jld2，匹配 ", length(sel), " 点")
    @printf("%5s %5s %4s %4s %3s %6s %12s  %+7s %+7s %7s %5s %6s %7s %7s\n",
            "lam", "V", "U", "L", "sw", "chi", "E0", "stag_L", "stag_R", "D", "masym", "env", "amp_c", "amp_s")
    for r in sel
        @printf("%5.2f %5.2f %4.1f %4d %3d %6d %12.6f  %+7.4f %+7.4f %7.4f %5.3f %6.3f %7.4f %7.4f\n",
                r.lam, r.V, r.U, r.L, r.sw, r.chi, r.e0, r.sL, r.sR, r.D, r.mas, r.env, r.amp_c, r.amp_s)
        println("      sig: ", r.sigstr, "  | Qpi = ", r.qpi, "  | Mz2 = ", r.mz2)
    end
    println()
    println("判读：")
    println("  1) 先看 sig 串：只有一个符号翻转处 ⇒ 那是域壁(墙位)；整串在 \".\" 里乱抖 ⇒ 振幅太小，符号无意义。")
    println("     ★ 墙若落在站点 5–12 附近，amp_s 会被节点压低 ⇒ amp_s 的\"台阶\"可能是墙位移动，不是相变。")
    println("  2) amp_s 平台 ⇒ 体长程序；amp_s 持续爬升 ⇒ crossover；amp_s 朝中心衰减 ⇒ 边缘 Friedel。")
    println("  3) E0 相同的多行若只差 1e−3 而 sig 不同 ⇒ 简并的多态(亚稳)；E0 差大 ⇒ 有一个不是基态。")
    println("  4) sw<20 的行一律作废（§9.30）；masym≈0 ⇒ 镜像对称 ⇒ D 作废（§9.32）。")
end

main_env()
