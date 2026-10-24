# qp_hop_check.jl — G0：Julia `qp_hoppings` vs Python `_hopping_amplitudes()` 对齐检查
# =============================================================================
# 用法（先由 Python 导出 hop 数组，再本脚本读入比较）：
#   python -c "import numpy as np, sys; sys.path.insert(0, r'..'); from ssh_model import SSHModel; \
#              m = SSHModel.from_quasiperiodic(20, 0.7, 1.0, 0.6, 0.6180339887498949, 0.0); \
#              np.savez('_qp_hop.npz', hop=np.array(m._hopping_amplitudes()))"
#   julia --project=. qp_hop_check.jl --npz _qp_hop.npz --L 20 --lam 0.6 --alpha 0.6180339887498949
#
# 判定：max|Δ| < 1e-13 视为一致。⚠️ 用 <1e-13 而非 ==0，因为 Julia 的 cos（OpenLibm）
# 与 numpy 的 cos（系统 libm）在最后一个 ulp 可能不同；约定/索引错误会差 O(1)，必被抓住。

include("ssh_dmrg.jl")

using NPZ

function main()
    npz = ""
    L = 20; v = 0.7; w = 1.0; lam = 0.6; alpha = 0.6180339887498949; phi = 0.0
    args = ARGS
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--npz"
            npz = args[i + 1]; i += 2
        elseif a == "--L"
            L = parse(Int, args[i + 1]); i += 2
        elseif a == "--v"
            v = parse(Float64, args[i + 1]); i += 2
        elseif a == "--w"
            w = parse(Float64, args[i + 1]); i += 2
        elseif a == "--lam"
            lam = parse(Float64, args[i + 1]); i += 2
        elseif a == "--alpha"
            alpha = parse(Float64, args[i + 1]); i += 2
        elseif a == "--phi"
            phi = parse(Float64, args[i + 1]); i += 2
        else
            error("unknown arg: $a")
        end
    end
    isempty(npz) && error("--npz required")

    hop_py = Vector{Float64}(npzread(npz)["hop"])
    hop_jl, _ = qp_hoppings(L, v, w, lam, alpha, phi)
    d = maximum(abs.(hop_jl .- hop_py))
    println("G0：Julia qp_hoppings vs Python _hopping_amplitudes")
    println("  L=$L v=$v w=$w λ=$lam α=$alpha φ=$phi")
    println("  length: $(length(hop_jl)) vs $(length(hop_py))")
    println("  max|Δ| = $(d)")
    println(d < 1e-13 ? "  ✅ 一致（< 1e-13）" : "  ❌ 不一致，检查约定/索引")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
