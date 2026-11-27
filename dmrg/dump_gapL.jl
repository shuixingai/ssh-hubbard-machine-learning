# ============================================================================
# dump_gapL.jl —— 把 charge_gap 与 amp_s 打在一张表里（2026-11-24）
#
# 用途：判 spinful λ=0.85 的 PI-CDW 转变是「Ising 连续」还是「一阶」。
#
#   连续 (Ising, z=1)：gap_min(L) ~ 1/L     => log-log 斜率 ≈ -1
#   一阶 (相分离)    ：最低激发是畴壁在链上移动 => gap ~ 1/L^2，斜率 ≈ -2
#   附加证据：一阶在 V_c 处 sig 串会多出一个域壁（半链一个相位）
#
#   ⚠️ 斜率只有在**每个 L 都取到自己的 gap 极小 V** 时才有意义。
#   ⚠️ amp_s 是固定相对窗口(0.15L..0.4L)的肩部平均，**不用于标度分析**，
#      这里只作定性对照（标度要用 dump_env 里的 sig 串/剖面本身）。
#
# 用法：
#   julia --project=. dump_gapL.jl . 0.85 6.0
#   julia --project=. dump_gapL.jl . 0.85 6.0 3      # 只打印 L>=3? 不：第4参=最小 nsweeps
#
# 输出：每点一行（gap 为 NaN 说明该点当初是 --no-gap 跑的，需要重跑）
# ============================================================================

using JLD2, Printf

pick(d, names) = (for n in names; haskey(d, n) && return d[n]; end; nothing)

function rows_of(path::AbstractString)
    d = load(path)
    data = haskey(d, "data") ? d["data"] : d
    haskey(data, "density_profiles") || return nothing
    A  = data["density_profiles"]
    L  = size(A)[end]
    n  = length(A) ÷ L
    n < 1 && return nothing
    grid = reshape(Array(A), n, L)

    V    = pick(data, ("V",))
    Ls   = pick(data, ("L",))
    lams = pick(data, ("lam_arr", "lams"))
    Us   = pick(data, ("U_arr", "Us"))
    cg   = pick(data, ("charge_gap",))
    en   = pick(data, ("energies",))
    sw   = pick(data, ("nsweeps",))
    ch   = pick(data, ("max_bond_dim",))

    out = NamedTuple[]
    for k in 1:n
        lam = (lams === nothing || k > length(lams)) ? NaN : Float64(lams[k])
        U   = (Us   === nothing || k > length(Us))   ? NaN : Float64(Us[k])
        g   = (cg   === nothing || k > length(cg))   ? NaN : Float64(cg[k])
        chi = (ch   === nothing) ? 0   : Int(ch[k])
        ns  = (sw   === nothing) ? 0   : Int(sw)
        e0  = (en   === nothing) ? NaN : Float64(en[k])

        rho = [Float64(grid[k, r]) for r in 1:L]
        nu  = sum(rho) / L
        sig = [(rho[r] - nu) * (-1.0)^r for r in 1:L]
        lo  = max(2, round(Int, 0.15 * L))
        hi  = max(lo + 2, round(Int, 0.4 * L))
        amps = sum(abs.(sig[lo:hi])) / (hi - lo + 1)
        sigstr = join([abs(s) < 0.02 ? "." : (s > 0 ? "+" : "-") for s in sig])

        push!(out, (lam=lam, V=Float64(V), U=U, L=Int(Ls), sw=ns, chi=chi,
                    gap=g, e0=e0, amp_s=amps, sigstr=sigstr))
    end
    return out
end

function main_gap()
    isempty(ARGS) && error("用法: julia --project=. dump_gapL.jl <目录> [λ] [U] [min_nsweeps]")
    dir  = ARGS[1]
    flam = length(ARGS) >= 2 ? tryparse(Float64, ARGS[2]) : nothing
    fU   = length(ARGS) >= 3 ? tryparse(Float64, ARGS[3]) : nothing
    mnsw = length(ARGS) >= 4 ? something(tryparse(Int, ARGS[4]), 20) : 20

    rows = NamedTuple[]
    nfile = 0
    for f in sort(readdir(dir; join=true))
        endswith(f, ".jld2") || continue
        nfile += 1
        r = try
            rows_of(f)
        catch
            nothing
        end
        r === nothing && continue
        append!(rows, r)
    end

    sel = [r for r in rows
           if (flam === nothing || (isfinite(r.lam) && abs(r.lam - flam) < 1e-9)) &&
              (fU   === nothing || (isfinite(r.U)   && abs(r.U   - fU)   < 1e-9))]

    # 同 (L,V) 去重：一个 (L,V) 可能有多份文件（旧 --no-gap + 新带隙），优先带 gap 的
    best = Dict{Tuple{Int,Float64},NamedTuple}()
    for r in sel
        key = (r.L, round(r.V, digits=6))
        old = get(best, key, nothing)
        if old === nothing || (!isfinite(old.gap) && isfinite(r.gap))
            best[key] = r
        end
    end
    sel = sort(collect(values(best)), by = r -> (r.L, r.V))

    if isempty(sel)
        println("扫了 $nfile 个 jld2，没有匹配 λ/U 的点。"); return
    end

    println("扫了 $nfile 个 jld2，匹配 ", length(sel), " 点（同 L,V 已去重）")
    @printf("%5s %5s %4s %4s %6s %10s %12s %8s\n",
            "lam", "V", "U", "L", "chi", "gap", "E0", "amp_s")
    for r in sel
        flag = (r.sw < mnsw) ? "  [sw<" * string(mnsw) * " 作废]" : ""
        isnan(r.gap) && (flag *= "  [无 gap: 当初 --no-gap]")
        @printf("%5.2f %5.2f %4.1f %4d %6d %10.6f %12.6f %8.4f%s\n",
                r.lam, r.V, r.U, r.L, r.chi, r.gap, r.e0, r.amp_s, flag)
    end
    println()
    for r in sel
        println(@sprintf("  L=%d V=%.2f sig: %s", r.L, r.V, r.sigstr))
    end

    # —— gap vs L 的 log-log 斜率（按 V 分组，>=3 个 L 才算）——
    println()
    println("── gap_min(L) 双对数斜率（判据：-1 = Ising 连续，-2 = 一阶相分离）──")
    byV = Dict{Float64,Vector{Tuple{Int,Float64}}}()
    for r in sel
        isfinite(r.gap) && r.gap > 1e-9 || continue
        push!(get!(byV, round(r.V, digits=6), Tuple{Int,Float64}[]), (r.L, r.gap))
    end
    isempty(byV) && println("  （还没有带 gap 的数据，先跑 lam085_gapL.sh）")
    for V in sort(collect(keys(byV)))
        pts = sort(byV[V])
        length(pts) < 2 && continue
        xs = [log(Float64(p[1])) for p in pts]
        ys = [log(p[2]) for p in pts]
        mx, my = sum(xs) / length(xs), sum(ys) / length(ys)
        den = sum((xs .- mx) .^ 2)
        slope = den < 1e-12 ? NaN : sum((xs .- mx) .* (ys .- my)) / den
        lbl = length(pts) < 3 ? "  (仅 2 点，只看趋势)" : ""
        @printf("  V=%.2f  L=%s  slope=%+.2f%s\n",
                V, join([string(p[1]) for p in pts], ","), slope, lbl)
    end
    println()
    println("判读：")
    println("  1) 先看 V 依赖：gap 若在某个 V 有极小，那个 V 才是候选 V_c。")
    println("  2) 在每个 L 的 gap 极小 V 上取点，看斜率：-1 -> Ising 连续；-2 -> 一阶。")
    println("  3) 中间值（-1.3 ~ -1.7）不要硬判：先增加 L 或加密 V。")
    println("  4) sig 串：一阶在 V_c 会出现一个域壁（一侧 +，另一侧 -）；")
    println("     连续则整串符号一致、只是振幅变小。")
    println("  5) sw<20 一律作废；chi 突然变很大说明该点难收敛，要换 --maxdim。")
end

main_gap()
