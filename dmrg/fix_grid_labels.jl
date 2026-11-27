# fix_grid_labels.jl
# 修复 ssh_dmrg_qp.jl（2026-10-26 之前的版本）写出的 jld2 里 (λ,α,U) 标签错位。
#
# 病因：主循环 `for lam in lams, alpha in alphas, U in Us` 是 λ 最慢、U 最快，
# 而 `reshape(v,(nλ,nα,nU))` 按列主序（第一维最快）解释同一段内存 ⇒ 顺序相反。
# 读 X[i,j,k] 实际拿到 flat[i + (j-1)*nλ + (k-1)*nλ*nα]。
# 症状：E0 随 U 下降（物理上不可能）、同 λ 下三个 α 的 E0 散布达 14、沿 λ 呈 3 周期。
# 处理：数据本身完全有效，反解标签即可，不必重跑 DMRG。
#
# 用法:
#   julia --project=. fix_grid_labels.jl <in.jld2>              # -> <in>_labels_fixed.jld2
#   julia --project=. fix_grid_labels.jl <in.jld2> <out.jld2>
using JLD2, Printf

function main()
    isempty(ARGS) && error("用法: julia --project=. fix_grid_labels.jl <in.jld2> [out.jld2]")
    fn   = ARGS[1]
    fout = length(ARGS) >= 2 ? ARGS[2] : replace(fn, ".jld2" => "") * "_labels_fixed.jld2"

    f = JLD2.load(fn)
    d = Dict{String,Any}(haskey(f, "data") ? f["data"] : f)

    if get(d, "labels_fixed", false) === true
        println("这份文件已经修过（含 labels_fixed 标记），不再重复反解。退出。")
        return
    end

    nλ = length(d["lam_arr"]); nα = length(d["alpha_arr"]); nU = length(d["U_arr"])
    println("读入 $(fn)")
    println("  nλ=$(nλ)  nα=$(nα)  nU=$(nU)   L=$(get(d, "L", "?"))  keys=$(length(d))")
    issorted(d["U_arr"]) || error("U_arr 不是升序：$(d["U_arr"])，本脚本的单调性自检会失效，先确认。")

    # 排斥 Hubbard 的 Hellmann-Feynman 硬约束：dE0/dU = <Σ n↑n↓> >= 0
    function violations(E)
        n = 0
        for i in 1:nλ, j in 1:nα, k in 1:(nU - 1)
            E[i, j, k + 1] > E[i, j, k] || (n += 1)
        end
        n
    end

    E0 = d["energies"]
    println(@sprintf("  修正前：E0 随 U 严格上升的违例 = %d / %d", violations(E0), nλ * nα * (nU - 1)))
    println(@sprintf("          样本 E[1,1,:] = %s", string(round.(E0[1, 1, :], digits=6))))

    # 反解：旧数组按列主序展开 == 当年写入的一维顺序
    to_grid(v::AbstractArray)   = permutedims(reshape(v, (nU, nα, nλ)), (3, 2, 1))
    to_grid4(v::AbstractMatrix) = permutedims(reshape(v, (nU, nα, nλ, size(v, 2))), (3, 2, 1, 4))

    nfix = 0
    for k in collect(keys(d))
        v = d[k]
        v isa AbstractArray || continue
        ndims(v) >= 3 || continue
        size(v, 1) == nλ || error("键 $(k) 第 1 维 = $(size(v,1)) 不等于 nλ = $(nλ)，格式不符，停止。")
        if ndims(v) == 3
            d[k] = to_grid(v)
        elseif ndims(v) == 4
            d[k] = to_grid4(reshape(v, :, size(v, 4)))
        else
            error("键 $(k) 的维数是 $(ndims(v))，本脚本只处理 3D/4D，停止。")
        end
        nfix += 1
    end
    d["labels_fixed"] = true
    println("  反解数组 $(nfix) 个")

    E0 = d["energies"]
    v_after = violations(E0)
    println(@sprintf("  修正后：违例 = %d / %d", v_after, nλ * nα * (nU - 1)))
    println(@sprintf("          样本 E[1,1,:] = %s", string(round.(E0[1, 1, :], digits=6))))
    if v_after != 0
        println("  ⚠️ 仍有违例：这份文件不是那个 bug 造成的错位（或形状不对），请勿采用。")
    else
        println("  ✅ 自检 PASS：$(nλ*nα) 组 (λ,α) 的 E0 全部随 U 严格上升。")
    end

    jldsave(fout; data = d)
    println("已写出 -> $(fout)")
end

main()
