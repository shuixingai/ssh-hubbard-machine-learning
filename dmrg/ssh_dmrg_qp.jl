# ssh_dmrg_qp.jl — ★ 准周期 SSH-Hubbard DMRG 数据集生成器（Tier-2，P0–P2 改造）
# =============================================================================
# 复用 ssh_dmrg.jl 的 build_*/run_dmrg_for_sector/extract_*（旧线一个字节不改）。
# 新增：QP 网格 (λ, α, U) + 逐键 hopping + 观测量（电荷隙 / 密度剖面 / ξ_MB / 截断）
#       + 纪律（文件名网格指纹 sha8、seed=hash、--time-only 先计时）。
#
# 用法：
#   julia --project=. ssh_dmrg_qp.jl --L 20 --lams 0.3,0.6,0.9 --alphas golden --Us 0,1 --time-only
#   julia --project=. ssh_dmrg_qp.jl --L 20 --lams 0.3,0.6,0.9 --alphas golden,sqrt2 --Us 0,1
#
# G0 验证（逐位对齐 Python ssh_model._hopping_amplitudes()，见 qp_hop_check.jl）：
#   python -c "import numpy as np, sys; sys.path.insert(0, r'..'); from ssh_model import SSHModel; \
#              m = SSHModel.from_quasiperiodic(20, 0.7, 1.0, 0.6, 0.6180339887498949, 0.0); \
#              np.savez('_qp_hop.npz', hop=np.array(m._hopping_amplitudes()))"
#   julia --project=. qp_hop_check.jl --npz _qp_hop.npz --L 20 --lam 0.6 --alpha 0.6180339887498949

include("ssh_dmrg.jl")

using ITensors
using ITensorMPS
using JLD2
using LinearAlgebra
using Random
using Dates
using SHA
using NPZ

const ALPHA_GOLDEN = 0.6180339887498949
const ALPHA_SQRT2  = sqrt(2) - 1
const ALPHA_1PI    = 1 / pi

const ALPHA_NAMES = Dict(
    "golden" => ALPHA_GOLDEN,
    "sqrt2"  => ALPHA_SQRT2,
    "1pi"    => ALPHA_1PI,
)

# ══════════════════════════════════════════════════════════════════════
#  ★ 2026-11-07：交错相互作用 ΔU 的支持（ssh_dmrg.jl 一个字节不改）
#
#      H_ΔU = ΔU Σ_i (-1)^i n_{↑i} n_{↓i}
#
#  · 与 Python ssh_model.py 的 `DeltaU` 同一约定：0-based 站 i 上符号 (-1)^i，
#    +1 在 i 偶数 ⇒ 1-based 站 j 对应 i=j-1 ⇒ 符号 = isodd(j) ? +1 : -1
#  · U=0 时该项恒为 0 ⇒ **免费自检**：U=0 下 DeltaU 取任何值，E0 必须逐位不变
#  · 为什么是 ΔU 而不是单体交错势 Δ：Δ 在 2026-11-06 的 U=0 相图里已判死
#    （只是给体系加一条单调 mass 轴，无结构），而且会让 U=0 精确锚点失效。
#  · RunContext 提醒：ΔU 破坏多体 PH ⇒ PHerr 那两根免费误差条**失效**，
#    不要再拿 PHerr ~ 1e-9 当"口径对"的证据。
# ══════════════════════════════════════════════════════════════════════

function build_qp_hamiltonian(sites::Vector{<:Index}, hoppings, U::Float64;
                              V::Float64=0.0, DeltaU::Float64=0.0)
    N = length(sites)
    os = build_ssh_hubbard_hamiltonian(sites, 0.0, 0.0, U, V; hoppings=hoppings)
    if DeltaU != 0.0
        for j in 1:N
            sgn = isodd(j) ? 1.0 : -1.0
            os += DeltaU * sgn, "Nupdn", j
        end
    end
    return os
end

"""掺杂 CDW 乘积态：`nD` 个双占据 + `N−nD` 个空，尽可能交替排布。

★ 2026-11-10（memory §11.13）：半满时 `2k_F = π` 与格子公度 ⇒ 无公度调制是旁观者。
  掺到 `n = npart/L ≠ 1` 后 `2k_F = πn` 无公度 ⇒ 与调制 `2πα` 拍频 ⇒ 相位锁定/孤子晶格。
  这个函数只负责给 DMRG 一个**电子数正确、结构合理**的初态。

数量不平衡时，把多余的一方按等间距插入（≈ 把孤子摆成等间距）。
返回 `Vector{Bool}`，`true` = 双占据。
"""
function doped_cdw_occ(N::Int, nD::Int)
    0 <= nD <= N || error("doped_cdw_occ: nD=$nD 超出 [0, N=$N]")
    occ = [isodd(i) for i in 1:N]         # true = 双占据；1 号站为 D
    d = nD - count(identity, occ)
    d == 0 && return occ
    cand = d > 0 ? [i for i in 1:N if !occ[i]] : [i for i in 1:N if occ[i]]
    k = abs(d)
    k > length(cand) && error("doped_cdw_occ: N=$N nD=$nD 不可实现")
    idx = Int[]
    for m in 1:k
        push!(idx, clamp(round(Int, (m - 0.5) * length(cand) / k), 1, length(cand)))
    end
    idx = unique(idx)
    for c in 1:length(cand)
        length(idx) >= k && break
        c in idx || push!(idx, c)
    end
    for c in idx[1:k]
        occ[cand[c]] = !occ[cand[c]]
    end
    return occ
end

"""DeltaU == 0 且 init === :neel 时**直接转发** run_dmrg_for_sector（逐字节等价，旧数据可复现）；
否则用扩展 OpSum / 自定义初态，走同一套 DMRG 设置。

★ 2026-11-08 加 `init`（判 DMRG 是否卡在"对称但更高"的态里）：
   :neel     默认。逐站 Up/Dn 交替 —— 就是 run_dmrg_for_sector 的行为（逐行副本，不得改动）
   :cdw      奇数站 UpDn、偶数站 Emp（A 子格双占据）
   :cdw_alt  偶数站 UpDn、奇数站 Emp（另一个 CDW 分支）
   ⇒ 为什么需要：`randomMPS` 只随机化张量元素，**乘积初态是固定的**。若体系自发破缺
     （CDW），从对称的 Néel 初态出发，DMRG 会落到一个"反射对称但非能量最低"的态
     （中心 kink 或 cat）。用已破缺的初态重跑，E0 若掉下去就是亚稳。见记忆 §9.26。

⚠️ `:neel` 那一支是 run_dmrg_for_sector 的**逐行副本**，不得改动：
   一旦两者不一致，两批数据的 seed/初态就不同，不可比。"""
function run_sector_qp(sites::Vector{<:Index}, U::Float64;
                       V::Float64=0.0, DeltaU::Float64=0.0, init::Symbol=:neel,
                       npart::Union{Nothing,Int}=nothing,
                       hoppings=nothing, n_up=nothing, n_dn=nothing,
                       maxdim=[20, 60, 100, 200, 400, 600, 800, 1000],
                       nsweeps=8, cutoff=1e-8, noise_scale=1e-6,
                       outputlevel=0, seed=42)
    # ★ 2026-11-10：掺杂。npart = 目标总电子数（必须偶数以保 Sz=0）。
    #   nD = npart÷2 个双占据 + (N−nD) 个空 ⇒ 无单占据站，Sz 恒为 0。
    if npart !== nothing
        Nl = length(sites)
        iseven(npart) || error("npart 必须为偶数（Sz=0 扇区），收到 $npart")
        (0 <= npart <= 2Nl) || error("npart=$npart 超出 [0, 2L=$(2Nl)]")
        (npart ÷ 2 <= Nl) || error("npart=$npart 需要 $(npart ÷ 2) 个双占据 > L=$Nl")
        n_up = npart ÷ 2
        n_dn = npart ÷ 2
    end
    if DeltaU == 0.0 && init === :neel && npart === nothing
        return run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
            n_up=n_up, n_dn=n_dn, maxdim=maxdim, nsweeps=nsweeps,
            cutoff=cutoff, noise_scale=noise_scale,
            outputlevel=outputlevel, seed=seed)
    end
    N = length(sites)
    n_up === nothing && (n_up = N ÷ 2)
    n_dn === nothing && (n_dn = N ÷ 2)
    Random.seed!(seed)
    os = build_qp_hamiltonian(sites, hoppings, U; V=V, DeltaU=DeltaU)
    H = MPO(os, sites)
    state = fill("Emp", N)
    filled_up, filled_dn = 0, 0
    for j in 1:N
        if filled_up < n_up && filled_dn < n_dn
            if isodd(j)
                state[j] = "Up"; filled_up += 1
            else
                state[j] = "Dn"; filled_dn += 1
            end
        elseif filled_up < n_up
            state[j] = "Up"; filled_up += 1
        elseif filled_dn < n_dn
            state[j] = "Dn"; filled_dn += 1
        end
    end
    for j in 1:N
        if filled_up < n_up && state[j] == "Dn"
            state[j] = "UpDn"; filled_up += 1
        elseif filled_up < n_up && state[j] == "Emp"
            state[j] = "Up"; filled_up += 1
        end
        if filled_dn < n_dn && state[j] == "Up"
            state[j] = "UpDn"; filled_dn += 1
        elseif filled_dn < n_dn && state[j] == "Emp"
            state[j] = "Dn"; filled_dn += 1
        end
    end
    # ★ 2026-11-08：破缺初态（覆盖上面的 Néel 构型，只在 init !== :neel 时执行）
    # ★ 2026-11-10：npart !== nothing 时优先级最高 —— 直接摆掺杂 CDW（孤子等间距）。
    if npart !== nothing
        occ = doped_cdw_occ(N, npart ÷ 2)
        for j in 1:N
            state[j] = occ[j] ? "UpDn" : "Emp"
        end
        println("  ★ npart=$npart ⇒ $(npart ÷ 2) 个双占据 + $(N - npart ÷ 2) 个空 " *
                "(n=$(round(npart / N, digits=4)), 自检: 电子数=$(sum(occ) * 2), " *
                "墙数=$(count(j -> occ[j] == occ[j + 1], 1:(N - 1))) 应等于 |2nD−L|=$(abs(2 * (npart ÷ 2) - N)))")
    elseif init !== :neel
        (init === :cdw || init === :cdw_alt) ||
            error("init 只支持 :neel / :cdw / :cdw_alt，收到 $(init)")
        (n_up == N ÷ 2 && n_dn == N ÷ 2) ||
            error("init=$init 只支持半满（n_up = n_dn = N/2），当前 n_up=$n_up n_dn=$n_dn")
        shift = init === :cdw_alt ? 1 : 0
        for j in 1:N
            state[j] = isodd(j + shift) ? "UpDn" : "Emp"
        end
    end

    psi0 = randomMPS(sites, state, min(10, min(n_up + n_dn, 2N - n_up - n_dn) + 1))
    noise = [noise_scale * (0.1)^(s - 1) for s in 1:nsweeps]
    energy, psi = dmrg(H, psi0; nsweeps, maxdim, cutoff=cutoff,
                       noise=noise, outputlevel=outputlevel)
    return energy, psi
end

function parse_alpha(s::AbstractString)
    t = strip(s)
    return haskey(ALPHA_NAMES, t) ? ALPHA_NAMES[t] : parse(Float64, t)
end

parse_alphas(s::AbstractString) = [parse_alpha(a) for a in split(s, ",")]
parse_floats(s::AbstractString) = [parse(Float64, x) for x in split(s, ",")]


# ── 观测量 ────────────────────────────────────────────────────────────────

function max_bond_dim(psi::MPS)
    N = length(psi)
    return maximum(dim(linkind(psi, b)) for b in 1:(N - 1))
end

function extract_density_profile(psi::MPS, sites::Vector{<:Index})
    return Vector(expect(psi, "Ntot"))
end

function extract_correlation_length(psi::MPS, sites::Vector{<:Index}; n_fit::Int=6)
    """ξ_MB：connected density-density C(i,j)=⟨n_i n_j⟩−⟨n_i⟩⟨n_j⟩ 的指数衰减拟合。

    取中间行，拟合 log|C(mid, mid+r)| vs r (r=1..n_fit)。返回 ξ（晶格单位）；退化则 NaN。
    ⚠️ 初版：单行拟合，SSH 二聚化可能带振荡包络，后续可换多行平均/复本征值。
    """
    N = length(psi)
    mid = N ÷ 2
    C = correlation_matrix(psi, "Ntot", "Ntot")   # ⟨n_i n_j⟩
    n = expect(psi, "Ntot")                        # ⟨n_i⟩
    rmax = min(n_fit, N - mid - 1)
    rmax < 3 && return NaN
    r = 1:rmax
    y = [abs(C[mid, mid + rr] - n[mid] * n[mid + rr]) for rr in r]
    keep = findall(x -> x > 1e-10, y)
    length(keep) < 3 && return NaN
    rk = Float64.(collect(r)[keep])
    lr = log.(y[keep])
    X = hcat(ones(length(rk)), -rk)               # lr ≈ a − r/ξ
    coef = X \ lr
    return 1.0 / max(coef[2], 1e-12)
end

# ── (c) 体量观测量：只取中心区，避开 λ<λ_topo 的边模（2026-10-24）──────────
#
# 动机：λ < λ_topo = √(1−(2v/w−1)²) 时链子是拓扑相，半满费米面坐在零能边模上。
# 全链平均的 δn / δB / docc 与中心 cut 的 SvN 会被两端边模污染；这里再给一套
# **只取中心区**的版本（两端各去掉 n_edge 站/键）作对照。
# 归一化：除以**区内格点数**（不是 L），所以 dln_mid 与全链 δn 不可直接比大小，
# 只能同口径互比（U=0 精确表 qp_u0_exact.jl 用的是同一归一化）。

"""两端各去掉 n_edge 个格点/键，返回 (site_lo, site_hi, bond_lo, bond_hi)。"""
function bulk_window(L::Int, n_edge::Int)
    s_lo, s_hi = n_edge + 1, L - n_edge
    b_lo, b_hi = n_edge + 1, L - n_edge - 1
    return s_lo, s_hi, b_lo, b_hi
end

function extract_staggered_charge_mid(psi::MPS, sites::Vector{<:Index}; n_edge::Int)
    """中心区 δn = ⟨(-1)^i n_i⟩，除以区内格点数。"""
    N = length(psi)
    s_lo, s_hi, _, _ = bulk_window(N, n_edge)
    s_hi < s_lo && return NaN
    n_all = expect(psi, "Ntot")
    total = 0.0
    for i in s_lo:s_hi
        total += (-1.0)^i * n_all[i]
    end
    return total / (s_hi - s_lo + 1)
end

"""从已算好的 C_up / C_dn 直接取 δB（全链 n_edge=0，中心区 n_edge>0）。

B_i = ⟨c†_{i↑}c_{i+1↑} + h.c.⟩ + (↓) = 2·Re(C_up[i,i+1] + C_dn[i,i+1])
与 extract_bond_alternation（逐键建 MPO）逐位一致——已实测 |Δ| = 0.0。
"""
function bond_alt_from_C(Cup, Cdn; N::Int, n_edge::Int=0)
    b_lo, b_hi = n_edge + 1, N - n_edge - 1
    b_hi < b_lo && return NaN
    total = 0.0
    for i in b_lo:b_hi
        total += (-1.0)^i * 2.0 * real(Cup[i, i + 1] + Cdn[i, i + 1])
    end
    return total / (b_hi - b_lo + 1)
end

function extract_bond_alternation_mid(psi::MPS, sites::Vector{<:Index}; n_edge::Int)
    N = length(psi)
    Cup = correlation_matrix(psi, "Cdagup", "Cup")
    Cdn = correlation_matrix(psi, "Cdagdn", "Cdn")
    return bond_alt_from_C(Cup, Cdn; N=N, n_edge=n_edge)
end

"""中心区 docc = ⟨n_{i↑}n_{i↓}⟩ 平均（单站算符 expect，一次拿全链再取区）。"""
function extract_double_occupancy_mid(psi::MPS, sites::Vector{<:Index}; n_edge::Int)
    N = length(psi)
    s_lo, s_hi, _, _ = bulk_window(N, n_edge)
    s_hi < s_lo && return NaN
    docc_all = expect(psi, "Nupdn")
    return sum(docc_all[s_lo:s_hi]) / (s_hi - s_lo + 1)
end

"""电荷通道的 S(π)：`Qπ = (1/L²) Σ_{ij} (−1)^{i+j} ⟨(n_i−ν)(n_j−ν)⟩`，ν = 1（半满）。

★ 这是**二次型**（对角算符的平方）：cat 与破缺态给同一个值（交叉项 ∝ 两态交叠 ≈ 0）
  ⇒ **对"DMRG 有没有自发破缺"免疫**。这正是它与 δn_mid / D / stag_L 的根本区别。
判读：长程 CDW ⇒ Qπ 跳上去并停住；无长程序 ⇒ Qπ ≈ O(1/L)，随 V 缓变。
（自旋通道的现成对应量 = `stag_mag_sq`，已存在每个 jld2 里，但从未读过。）
"""
function extract_charge_stag_sq(psi::MPS, sites::Vector{<:Index}; nu::Float64=1.0)
    N = length(psi)
    C  = correlation_matrix(psi, "Ntot", "Ntot")   # ⟨n_i n_j⟩
    nb = expect(psi, "Ntot")                       # 逐点 ⟨n_i⟩（半满时不等于 1）
    total = 0.0
    for i in 1:N, j in 1:N
        conn = C[i, j] - nu * nb[j] - nu * nb[i] + nu * nu
        total += (-1.0)^(i + j) * conn
    end
    return total / (N * N)
end

# Δc = E0(N+1) + E0(N−1) − 2·E0(N)，N = 半满总电子数 L（+1/−1 走 up 自旋）。
# e0_half：主循环已算过的半满能量，传入可省掉一次完整 DMRG（--gap 从 4× 降到 3×），
#          同时保证 Δc 与存档的 energies 用同一个 E0（否则两个不同的噪声种子会差 1e-4 量级）。
#
# ★ 2026-10-27 加内建误差条（和 δn_mid 同性质）：二分格点 + 半满下的粒子-空穴（手征）
#   变换 c_{nσ} -> (−1)^n c†_{nσ} 把 N 扇区送到 2L−N，并给出 PH(H) = H + U(L−N)。
#   代入 N = L+1 得 E(N=L−1) = E(N=L+1) − U，**精确成立** ⇒ `ep − em − U ≡ 0`。
#   于是 |ep − em − U| 就是一点 Δc 的纯数值误差，不必再额外跑收敛扫描就知道可信不可信。
function run_charge_gap(sites::Vector{<:Index}, hoppings, U::Float64, V::Float64,
                        maxdim, nsweeps, cutoff, seed_base; e0_half=nothing)
    L = length(sites)
    n = L ÷ 2
    e0 = e0_half === nothing ?
         run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                             n_up=n, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                             cutoff=cutoff, seed=hash((seed_base, :half)))[1] :
         Float64(e0_half)
    ep, _ = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                                n_up=n + 1, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                                cutoff=cutoff, seed=hash((seed_base, :plus)))
    em, _ = run_dmrg_for_sector(sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
                                n_up=n - 1, n_dn=n, maxdim=maxdim, nsweeps=nsweeps,
                                cutoff=cutoff, seed=hash((seed_base, :minus)))
    return ep + em - 2.0 * e0, e0, ep, em
end


# ── ★ 2026-11-03：U≠0 的「体隙」标尺（闸门 2 / 问题 A 的唯一堵点）──────────
#
# 背景：U=0 侧 `bulk_gap = ε_{n+2} − ε_{n−1}` 是**跨过边模对**的体隙，它在 U=0 是
#   真实可算的（qp_u0_exact.jl 全网格），而且它的**极小位置随 L 单调移向 λ_topo**
#   （L=32/50/80/120 → >0.96 / 0.94 / 0.92 / 0.91）。U≠0 侧此前完全没有对应量
#   （jld2 里 bulk_gap 恒为 NaN），于是闸门 2（U=0 与 U≠0 是否同一把尺子）必然失败，
#   问题 A（U 把 λ_topo 推多少）无从问起。
#
# 本函数给的就是这个延拓，而且**不是临时拼的量**：定义
#
#       bulk_gap_mb = [E0(N+4) + E0(N−4) − E0(N+2) − E0(N−2)] / 2
#
#   U=0 时逐项对账：Σ_{1..n+2} − Σ_{1..n+1} = ε_{n+2}，
#                   Σ_{1..n−2} − Σ_{1..n−1} = −ε_{n−1}
#   ⇒ 上式 = ε_{n+2} − ε_{n−1} = bulk_gap **逐位相同**。所以它是 bulk_gap 的严格
#   延拓（U=0 极限回归），不是另起一把尺子。
#
# 扇区口径（★ 必须是**平衡扇区** n_up = n_dn = n+k，即加 ↑↓ 对）：
#   +k 对 ⇒ 总粒子数 N = L + 2k。U=0 时 E0(N) = 2Σ_{1..n}ε、E0(L+2k) = 2Σ_{1..n+k}ε
#   ⇒ 上式 = ε_{n+2} − ε_{n−1} = bulk_gap **逐位相同**。
#
#   ⚠️ 不能用 Δc 那个「只加 ↑ 电子」的口径（n_up=n+k, n_dn=n）：那样
#   E0(L+2k) = Σ_{1..n+k}ε + Σ_{1..n}ε，上式退化成 (ε_{n+3}+ε_{n+4}+ε_{n−1}+ε_{n−2})/2
#   —— 四个能级求和，与体隙无关。**2026-11-03 烟测实测就是这个坑**：
#   up-only 口径给 Δbulk_mb=2.139 vs bulk_gap=1.167（L=12, λ=0.30），且 PHerr 依然
#   1e-8 —— 说明 PH 只能验扇区配对，**验不了口径对不对**，只有 U=0 的 bulk_gap 锚点能。
#
#   PH（手征）变换 (n_up,n_dn) -> (L−n_up, L−n_dn) 把 +k 对送到 −k 对，
#   并给出 **E(L−2k) = E(L+2k) − 2k·U 精确成立** ⇒ 两根免费误差条：
#       asym2 = ep2 − em2 − 2U ≡ 0        asym4 = ep4 − em4 − 4U ≡ 0
#   和 §9.5 的 gap_asym = ep − em − U 是同一套逻辑（PH 只要求二分格点 + 纯 on-site U，
#   V≠0 时会被破坏 ⇒ 只在 V=0 下当误差条用）。
#
# ✅ 平衡扇区的物理好处：+4 扇区是 S_z=0 的「加两对 ↑↓」，正是体激发的对象，
#   没有「强自旋极化」的解释问题。代价：偏离半满 4 个电子，纠缠比 up-only 略高
#   ⇒ 看打印的 χ_ladder 是否顶格。
#
# 成本：N 之外再跑 4 个扇区（N±2、N±4）。配合 --gap（N±1）一共 7 个扇区 ≈ 7× 单点。
function run_gap_ladder(sites::Vector{<:Index}, hoppings, U::Float64, V::Float64,
                        maxdim, nsweeps, cutoff, seed_base)
    L = length(sites)
    n = L ÷ 2
    # dk = 加的「↑↓ 对」数：dk=1 ⇒ N+2，dk=2 ⇒ N+4（平衡扇区，n_up = n_dn）
    sector(dk) = run_dmrg_for_sector(
        sites, 0.0, 0.0, U; V=V, hoppings=hoppings,
        n_up=n + dk, n_dn=n + dk, maxdim=maxdim, nsweeps=nsweeps,
        cutoff=cutoff, seed=hash((seed_base, :gapladder, dk)))
    ep2, psi_p2 = sector(1)
    em2, psi_m2 = sector(-1)
    ep4, psi_p4 = sector(2)
    em4, psi_m4 = sector(-2)
    chi = maximum(max_bond_dim(p) for p in (psi_p2, psi_m2, psi_p4, psi_m4))
    return (bulk_gap_mb = 0.5 * (Float64(ep4) + Float64(em4) - Float64(ep2) - Float64(em2)),
            ep2 = Float64(ep2), em2 = Float64(em2),
            ep4 = Float64(ep4), em4 = Float64(em4),
            chi = chi)
end


"""中心若干键的平均纠缠熵（2026-10-25）。

为什么必须平均：单键 SvN 有 2 站周期的振荡——同一个物理态，切在强键（w 键）
与切在弱键（v 键）相差 0.37–0.75（U=0 精确验证，L=200：λ=0.3 时 2.83 vs 2.08，
λ=0.99 时 1.97 vs 1.60）。而 `N÷2` 这个默认键在 L=50 是第 25 键（弱键），
在 L=80 是第 40 键（强键），于是**不同 L 的 SvN 根本不可比**：
U=0 精确表里 λ=0.3 的 "2.13 → 2.83 → 2.86" 全是这个假象，中心 9 键平均后
L=50..200 是 2.42/2.50/2.51/2.51/2.50（极差 3.7%）。

返回 (平均 SvN, 中心键 SvN, 中心键纠缠谱)。
"""
function extract_entanglement_window(psi::MPS, n_max::Int=20; n_bonds::Int=9)
    N = length(psi)
    b0 = N ÷ 2
    h = n_bonds ÷ 2
    bs = [b for b in (b0 - h):(b0 + h) if 1 <= b <= N - 1]
    isempty(bs) && return (NaN, NaN, zeros(n_max))
    vals = Float64[]
    center_SvN = NaN
    center_spec = zeros(n_max)
    for b in bs
        orthogonalize!(psi, b + 1)
        li = linkind(psi, b)
        _, S_diag, _ = svd(psi[b + 1], li)
        lam = Vector(diag(S_diag))
        lam = lam[lam .> 1e-14]
        p = lam .^ 2
        p = p ./ sum(p)
        s = -sum(p .* log.(max.(p, 1e-30)))
        push!(vals, s)
        if b == b0
            center_SvN = s
            ec = sort(-log.(max.(p, 1e-30)))
            n = min(length(ec), n_max)
            center_spec[1:n] = ec[1:n]
        end
    end
    return (sum(vals) / length(vals), center_SvN, center_spec)
end


# ── 文件名指纹（P1-1）─────────────────────────────────────────────────────

function grid_sha(L, v, w, phi, V, lams, alphas, Us)
    s = string("L=", L, ";v=", v, ";w=", w, ";phi=", phi, ";V=", V,
               ";lams=", join(lams, ","), ";alphas=", join(alphas, ","),
               ";Us=", join(Us, ","))
    return bytes2hex(sha1(s))[1:8]
end


# ── 数据集生成 ─────────────────────────────────────────────────────────────

function generate_dataset_qp(; L=20, v=0.7, w=1.0, phi=0.0,
                             lams=[0.3, 0.6, 0.9],
                             alphas=[ALPHA_GOLDEN],
                             Us=[0.0, 1.0],
                             V=0.0,
                             DeltaU=0.0,      # ★ 2026-11-07：交错相互作用 ΔU Σ(-1)^i n↑n↓
                             seed_offset=0,   # ★ 2026-11-08：多 seed 收敛检验（0 = 旧行为）
                             init=:neel,      # ★ 2026-11-08：初态 :neel / :cdw / :cdw_alt
                             npart=nothing,   # ★ 2026-11-10：目标电子数（掺杂，偶数；必须配 --no-gap）
                             n_eig_save=20,
                             maxdim=[20, 60, 100, 200, 400, 600, 800, 1000],
                             nsweeps=8, cutoff=1e-8,
                             compute_gap=true,
                             compute_bulk_gap=false,   # ★ 2026-11-03：7 扇区体隙阶梯
                             n_edge=nothing,
                             save_path=nothing, verbose=true)
    nλ, nα, nU = length(lams), length(alphas), length(Us)
    n_total = nλ * nα * nU

    # ★ 2026-11-10：掺杂只跑基态。电荷隙/体隙阶梯都按半满 L/2 建扇区，掺杂下无意义。
    if npart !== nothing
        (compute_gap || compute_bulk_gap) &&
            error("npart 只支持 --no-gap（且不能用 --bulk-gap）：隙阶梯按半满扇区构造，掺杂下无意义")
        iseven(npart) || error("npart 必须为偶数（Sz=0），收到 $npart")
        (0 <= npart <= 2L) || error("npart=$npart 超出 [0, 2L=$(2L)]")
    end

    # (c) 中心区窗口 + 拓扑阈值（2026-10-24）
    n_edge = n_edge === nothing ? max(2, round(Int, 0.10 * L)) : n_edge
    lam_topo = sqrt(max(0.0, 1.0 - (2.0 * v / w - 1.0)^2))
    if verbose
        println("="^70)
        println("Quasiperiodic SSH-Hubbard DMRG (Tier-2)")
        println("="^70)
        println("Grid: $(nλ)×$(nα)×$(nU) = $(n_total) points")
        println("  L=$L  v=$v  w=$w  φ=$phi  V=$V")
        if npart !== nothing
            println("  ★ npart = $npart  ⇒ n = $(round(npart / L, digits=4))（掺杂）")
            println("     · 2k_F = πn = $(round(pi * npart / L, digits=4))；调制 q_m = 2πα")
            println("     · 拍频 |2k_F − q_m (mod 2π)| 的周期应该 < L，否则看不见拍频")
            println("     · 破 PH ⇒ ρ_i 不再恒等于 1，密度观测量复活")
        end
        if DeltaU != 0.0
            println("  ★ ΔU = $DeltaU  ⇒ H_ΔU = ΔU Σ_i (-1)^i n↑ᵢn↓ᵢ（交错相互作用）")
            println("     · 破坏多体 PH ⇒ PHerr 误差条失效，别再拿 1e-9 当口径证据")
            println("     · U=0 时 ΔU 的一阶效应恒零 ⇒ ΔE0 ∝ −ΔU²、δn ∝ ΔU（这才是自检）")
            println("     · 强制 --no-gap 且不许 --bulk-gap（那两个扇区助手不认识 ΔU）")
        end
        println("  λ ∈ {$(join(lams, ", "))}")
        println("  α ∈ {$(join(alphas, ", "))}")
        println("  U ∈ {$(join(Us, ", "))}")
        println("  DMRG: maxdim=$(maxdim[end]), nsweeps=$nsweeps, cutoff=$cutoff")
        if nsweeps < 20
            println("  ⚠️ nsweeps=$nsweeps < 20：会**不收敛**（§9.30），文件名带 _sw$nsweeps 后缀")
        end
        if seed_offset != 0
            println("  ★ seed-offset = $seed_offset（多 seed 收敛检验；0 = 与旧数据逐位一致）")
        end
        if init !== :neel
            println("  ★ init = $init（破缺初态 ⇒ 判 DMRG 是否卡在「对称但更高」的态里）")
        end
        println("  charge gap: $(compute_gap)   bulk_gap_mb 阶梯(7 扇区): $(compute_bulk_gap)   中心区窗口: 两端各去 $n_edge 站")
        println("  λ_topo = √(1−(2v/w−1)²) = $(round(lam_topo, digits=10))")
        for lam in lams
            println("    λ=$(lam): " *
                    (lam < lam_topo ? "拓扑相（有零能边模，半满坐在边模上）" :
                                      "平凡/有隙（半满落在体带内）"))
        end
        if any(u -> u == 0.0, Us)
            println("  ⚠️ Us 含 0.0：U=0 且 λ<λ_topo 时 DMRG 会退化（cat 态、χ 暴涨、E0 不下滑到位）。")
            println("     U=0 整行请用 qp_u0_exact.jl（精确自由费米子，秒级）。")
        end
        println()
        flush(stdout)   # ★ 2026-11-04：输出重定向到文件时 Julia 是块缓冲。不加这句，
                        #   日志会长时间只有 "nohup: ignoring input" 一行，看起来像卡死
                        #   （实测 4.5 h、6.4 核跑满、日志 1 行）。flush 之后日志本身就是
                        #   实时检查点，不必等末尾的 jldsave。
    end

    energies = zeros(n_total)
    ent_spectra = zeros(n_total, n_eig_save)
    ent_entropies = zeros(n_total)
    staggered_charge = zeros(n_total)
    bond_alternation = zeros(n_total)
    double_occup = zeros(n_total)
    stag_mag_sq = zeros(n_total)
    n_stag_sq = zeros(n_total)              # ★ 2026-11-09：电荷通道 S(π)，对破缺免疫（见函数注释）
    xi_mb = zeros(n_total)
    charge_gap = fill(NaN, n_total)
    gap_ep = fill(NaN, n_total)             # E0(N=L+1)
    gap_em = fill(NaN, n_total)             # E0(N=L−1)
    gap_asym = fill(NaN, n_total)           # ep − em − U：PH 对称性 ⇒ 恒为 0，非零即纯误差
    # ★ 2026-11-03：U≠0 体隙阶梯（N±2, N±4）。见 run_gap_ladder 的注释。
    bulk_gap_mb = fill(NaN, n_total)        # = [E(N+4)+E(N−4)−E(N+2)−E(N−2)]/2，U=0 时 ≡ bulk_gap
    gap_ep2 = fill(NaN, n_total)            # E0(N+2)
    gap_em2 = fill(NaN, n_total)            # E0(N−2)
    gap_ep4 = fill(NaN, n_total)            # E0(N+4)
    gap_em4 = fill(NaN, n_total)            # E0(N−4)
    gap_asym2 = fill(NaN, n_total)          # ep2 − em2 − 2U：PH ⇒ 恒为 0
    gap_asym4 = fill(NaN, n_total)          # ep4 − em4 − 4U：PH ⇒ 恒为 0
    gap_chi_max = zeros(Int, n_total)       # 阶梯里四个扇区的最大 χ（判废用）
    max_bond_dims = zeros(Int, n_total)
    density_profiles = zeros(n_total, L)

    # (c) 中心区观测量 + 收敛报警器（2026-10-24）
    stag_charge_mid = fill(NaN, n_total)
    bond_alt_mid = fill(NaN, n_total)
    bond_alt_corr = fill(NaN, n_total)      # 廉价全链版，烟测与 bond_alternation 对账
    docc_mid = fill(NaN, n_total)
    # ★ 2026-11-08：局部交错幅度 mean_i |ρ_i − ρ_{i+1}|/2。
    #   为什么需要它：全链 Σ(−1)^i n_i（= stagger/δn）对**相位滑移**完全失明 ——
    #   V=3 实测 ρ 两端是 ±0.92 的 (2,0) CDW、中心一个域壁，两半符号相反 ⇒ δn 抵消到 1e-3，
    #   而 A_local = 0.58（差 450 倍）。见记忆 §9.24。CDW 标签一律用 A_local。
    a_local = fill(NaN, n_total)
    ent_entropies_win = fill(NaN, n_total)   # 中心 9 键平均 SvN（跨 L 可比）
    n_bonds_sv = 9
    bulk_gap = fill(NaN, n_total)           # U=0 精确才有；U≠0 留 NaN
    chi_capped = zeros(Bool, n_total)       # max_bond_dim 顶到 cap ⇒ 该点判废
    lam_topo_arr = fill(lam_topo, n_total)
    is_topo = [lam < lam_topo for lam in lams for _ in alphas for _ in Us]

    sites = siteinds("Electron", L; conserve_qns=true)

    t_start = now()
    idx = 0
    for lam in lams, alpha in alphas, U in Us
        idx += 1
        hoppings, _ = qp_hoppings(L, v, w, lam, alpha, phi)
        seed_base = (L, v, w, lam, alpha, phi, U)
        # ★ 2026-11-08：多 seed 收敛检验（判 V=3 那个中心 kink 是基态还是亚稳）。
        #   offset = 0 时 dmrg_seed 与旧版**逐位相同** ⇒ 旧数据仍可复现。
        dmrg_seed = seed_offset == 0 ? hash(seed_base) : hash((seed_base, seed_offset))

        e0, psi = run_sector_qp(
            sites, U; V=V, DeltaU=DeltaU, init=init, npart=npart, hoppings=hoppings,
            maxdim=maxdim, nsweeps=nsweeps, cutoff=cutoff,
            outputlevel=0, seed=dmrg_seed,
        )
        energies[idx] = e0
        max_bond_dims[idx] = max_bond_dim(psi)

        ent_spec, SvN = extract_entanglement(psi, n_eig_save)
        ent_spectra[idx, :] = ent_spec
        ent_entropies[idx] = SvN
        # 中心 9 键平均（单键 SvN 有 2 站振荡，跨 L 不可比；见函数注释）
        svn_win, _, _ = extract_entanglement_window(psi, n_eig_save; n_bonds=n_bonds_sv)
        ent_entropies_win[idx] = svn_win

        staggered_charge[idx] = extract_staggered_charge(psi, sites)
        bond_alternation[idx] = extract_bond_alternation(psi, sites)
        double_occup[idx] = extract_double_occupancy(psi, sites)
        stag_mag_sq[idx] = extract_staggered_mag_sq(psi, sites)
        n_stag_sq[idx]  = extract_charge_stag_sq(psi, sites;
                                                 nu = npart === nothing ? 1.0 : npart / L)
        density_profiles[idx, :] = extract_density_profile(psi, sites)
        # ★ 抗相位滑移的 CDW 序参量（见 a_local 声明处注释）
        a_local[idx] = sum(abs(density_profiles[idx, r] - density_profiles[idx, r + 1]) / 2
                           for r in 1:(L - 1)) / (L - 1)
        xi_mb[idx] = extract_correlation_length(psi, sites)

        # ── (c) 中心区观测量 + 收敛报警（2026-10-24）──
        stag_charge_mid[idx] = extract_staggered_charge_mid(psi, sites; n_edge=n_edge)
        # Cup/Cdn 只算一次，全链与中心区共用（省掉两次 O(L²χ³) 关联矩阵）
        Cup_tmp = correlation_matrix(psi, "Cdagup", "Cup")
        Cdn_tmp = correlation_matrix(psi, "Cdagdn", "Cdn")
        bond_alt_corr[idx] = bond_alt_from_C(Cup_tmp, Cdn_tmp; N=L)
        bond_alt_mid[idx] = bond_alt_from_C(Cup_tmp, Cdn_tmp; N=L, n_edge=n_edge)
        docc_mid[idx] = extract_double_occupancy_mid(psi, sites; n_edge=n_edge)
        chi_capped[idx] = max_bond_dims[idx] >= maxdim[end]

        # U=0 有精确锚点：DMRG 误差与体隙直接算出来（DMRG 本身不可信，只作对照）
        # ★ 2026-11-08：ΔU≠0 时自由费米子 ED **不对应同一个哈密顿量**，锚点必须关掉，
        #   否则会打出 DMRG−ED=-1.66 这种无意义的数（2026-11-07 烟测踩到过）。
        if verbose && U == 0.0 && DeltaU != 0.0
            println("      [U=0 精确锚] N/A —— ΔU≠0，自由费米子 ED 不是同一个哈密顿量")
        end
        if U == 0.0 && DeltaU == 0.0
            hff = zeros(L, L)
            for j in 1:(L - 1)
                hff[j, j + 1] = -hoppings[j]
                hff[j + 1, j] = -hoppings[j]
            end
            evff = sort(eigvals(Symmetric(hff)))
            nf = L ÷ 2
            if nf - 1 >= 1 && nf + 2 <= L
                bulk_gap[idx] = evff[nf + 2] - evff[nf - 1]
            end
            e0_exact = 2.0 * sum(@view evff[1:nf])
            if verbose
                println("      [U=0 精确锚] E0_ED=$(round(e0_exact, digits=12))  " *
                        "DMRG−ED=$(round(e0 - e0_exact, sigdigits=3))  " *
                        "dEc_ED=$(round(evff[nf + 1] - evff[nf], sigdigits=6))  " *
                        "bulk_gap=$(round(bulk_gap[idx], sigdigits=6))")
            end
        end

        # ★ 2026-11-07：DeltaU≠0 时 run_charge_gap / run_gap_ladder 用的还是
        #   不带 ΔU 的 Hamiltonian ⇒ 会静默给出错值。必须硬挡，不能只警告。
        if DeltaU != 0.0 && (compute_gap || compute_bulk_gap)
            error("DeltaU≠0 时 charge_gap / bulk_gap_mb 的扇区助手不认识 ΔU，" *
                  "会静默给出错误的值。请加 --no-gap 且不要 --bulk-gap。")
        end

        if compute_gap
            charge_gap[idx], _, gap_ep[idx], gap_em[idx] = run_charge_gap(
                sites, hoppings, U, V, maxdim, nsweeps, cutoff, seed_base;
                e0_half=e0)
            gap_asym[idx] = gap_ep[idx] - gap_em[idx] - U
        end

        # ★ 2026-11-03：U≠0 体隙阶梯（4 个额外扇区）。两根 PH 误差条免费。
        if compute_bulk_gap
            lad = run_gap_ladder(sites, hoppings, U, V, maxdim, nsweeps, cutoff, seed_base)
            bulk_gap_mb[idx] = lad.bulk_gap_mb
            gap_ep2[idx] = lad.ep2; gap_em2[idx] = lad.em2
            gap_ep4[idx] = lad.ep4; gap_em4[idx] = lad.em4
            gap_asym2[idx] = lad.ep2 - lad.em2 - 2.0 * U
            gap_asym4[idx] = lad.ep4 - lad.em4 - 4.0 * U
            gap_chi_max[idx] = lad.chi
            # ★ 口径自检：U=0 时 bulk_gap_mb 必须逐位等于自由费米子的 bulk_gap。
            #   PH 只能验扇区配对（up-only 与 balanced 都能过），**只有这个锚点能验口径**
            #   —— 2026-11-03 的 up-only 错误就是靠它抓出来的。
            if verbose && U == 0.0 && isfinite(bulk_gap[idx])
                dev = abs(lad.bulk_gap_mb - bulk_gap[idx])
                println("          [体隙口径自检] |Δbulk_mb − bulk_gap(精确)| = " *
                        "$(round(dev, sigdigits=2))" *
                        (dev > 1e-5 ? "   ❌ 口径不一致，勿用" : "   ✅"))
            end
        end

        # 每点都打：小切片任务（例如 7 个 λ 的 χ 地形图）需要逐点可见，
        # 54 点全网格也只有 108 行，不值得为省这点输出牺牲可诊断性。
        if verbose
            elapsed = Dates.value(now() - t_start) / 1000
            pct = idx / n_total * 100
            eta = elapsed / idx * (n_total - idx)
            println("  [$(lpad(idx, 4))/$(n_total)] $(round(pct, digits=1))% " *
                    "elapsed $(round(elapsed, digits=0))s ETA $(round(eta, digits=0))s | " *
                    "λ=$lam α=$(round(alpha, digits=4)) U=$U φ=$(round(phi, digits=4)) | " *
                    "E0=$(round(e0, digits=6)) SvN=$(round(SvN, digits=4)) " *
                    "SvN9=$(round(ent_entropies_win[idx], digits=4)) " *
                    "χ=$(max_bond_dims[idx]) ξ_MB=$(round(xi_mb[idx], digits=3)) " *
                    "Δc=$(round(charge_gap[idx], digits=5)) " *
                    "PHerr=$(round(gap_asym[idx], sigdigits=2))")
            println("          中心区: δn_mid=$(round(stag_charge_mid[idx], sigdigits=4)) " *
                    "δB_mid=$(round(bond_alt_mid[idx], sigdigits=4)) " *
                    "docc_mid=$(round(docc_mid[idx], sigdigits=4)) " *
                    "A_ρ=$(round(a_local[idx], sigdigits=4))" *
                    (chi_capped[idx] ? "   ⚠️χ 顶到 cap=$(maxdim[end]) ⇒ 该点判废" : ""))
            if compute_bulk_gap
                println("          体隙阶梯: Δbulk_mb=$(round(bulk_gap_mb[idx], digits=5)) " *
                        "PHerr2=$(round(gap_asym2[idx], sigdigits=2)) " *
                        "PHerr4=$(round(gap_asym4[idx], sigdigits=2)) " *
                        "χ_ladder=$(gap_chi_max[idx])" *
                        (gap_chi_max[idx] >= maxdim[end] ? "   ⚠️阶梯 χ 顶到 cap ⇒ 体隙判废" : ""))
            end
            flush(stdout)   # ★ 2026-11-04：每个点结束立刻落盘到日志（上面已解释）
        end
    end

    # ★★ 2026-10-26 修：reshape 的标签错位 bug
    # 主循环是 `for lam in lams, alpha in alphas, U in Us`，即 λ 最慢、U 最快；
    # 而 Julia 的 reshape 按列主序（第一维最快）填充。直接 reshape(v,(nλ,nα,nU))
    # 会让 (λ,α,U) 标签整体错位 —— 实测后果：E0 随 U *下降*（物理上不可能），
    # 同一 λ 下 α 造成的 E0 散布达 14（真值 ≈ 0.3）。正确做法：先按 (nU,nα,nλ)
    # reshape，再倒序 permutedims 回 (nλ,nα,nU)。已用例证网格逐位验证。
    to_grid(v) = permutedims(reshape(v, (nU, nα, nλ)), (3, 2, 1))
    to_grid4(v) = permutedims(reshape(v, (nU, nα, nλ, size(v, 2))), (3, 2, 1, 4))

    data = Dict(
        "lam_arr" => collect(lams),
        "alpha_arr" => collect(alphas),
        "U_arr" => collect(Us),
        "phi" => phi, "v" => v, "w" => w, "V" => V,
        "energies" => to_grid(energies),
        "ent_spectra" => to_grid4(ent_spectra),
        "ent_entropies" => to_grid(ent_entropies),
        "ent_entropies_win" => to_grid(ent_entropies_win),
        "n_bonds_sv" => n_bonds_sv,
        "staggered_charge" => to_grid(staggered_charge),
        "bond_alternation" => to_grid(bond_alternation),
        "double_occupancy" => to_grid(double_occup),
        "stag_mag_sq" => to_grid(stag_mag_sq),
        "n_stag_sq" => to_grid(n_stag_sq),
        "xi_MB" => to_grid(xi_mb),
        "charge_gap" => to_grid(charge_gap),
        # 2026-10-27：PH 对称性给的内建误差条（ep − em − U 恒为 0）
        "charge_gap_ep" => to_grid(gap_ep),
        "charge_gap_em" => to_grid(gap_em),
        "charge_gap_asym" => to_grid(gap_asym),
        # ★ 2026-11-03：U≠0 体隙阶梯（7 扇区）。bulk_gap_mb 在 U=0 时 ≡ bulk_gap。
        "bulk_gap_mb" => to_grid(bulk_gap_mb),
        "gap_ep2" => to_grid(gap_ep2), "gap_em2" => to_grid(gap_em2),
        "gap_ep4" => to_grid(gap_ep4), "gap_em4" => to_grid(gap_em4),
        "gap_asym2" => to_grid(gap_asym2), "gap_asym4" => to_grid(gap_asym4),
        "gap_chi_max" => to_grid(gap_chi_max),
        "gap_ladder" => compute_bulk_gap,
        "max_bond_dim" => to_grid(max_bond_dims),
        "density_profiles" => to_grid4(density_profiles),
        # (c) 中心区体量观测量（2026-10-24）
        "stag_charge_mid" => to_grid(stag_charge_mid),
        "bond_alt_mid" => to_grid(bond_alt_mid),
        "bond_alt_corr" => to_grid(bond_alt_corr),
        "docc_mid" => to_grid(docc_mid),
        # ★ 2026-11-08：抗相位滑移的 CDW 序参量（δn_mid 在域壁态上会抵消，别用它）
        "a_local" => to_grid(a_local),
        "bulk_gap" => to_grid(bulk_gap),
        "chi_capped" => to_grid(chi_capped),
        "lam_topo" => lam_topo_arr[1],
        "is_topo" => to_grid(is_topo),
        "n_edge" => n_edge,
        "L" => L, "n_eig_save" => n_eig_save,
        "maxdim" => maxdim, "nsweeps" => nsweeps, "cutoff" => cutoff,
    )

    if save_path !== nothing
        jldsave(save_path; data)
        verbose && println("\nSaved -> $(save_path)")
    end

    elapsed_total = Dates.value(now() - t_start) / 1000
    verbose && println("  Total: $(round(elapsed_total, digits=1))s " *
                       "($(round(elapsed_total / n_total, digits=2))s/point)")
    return data
end


# ── CLI ────────────────────────────────────────────────────────────────────

function main_qp()
    L = 20
    lams = [0.3, 0.6, 0.9]
    alphas = [ALPHA_GOLDEN]
    Us = [0.0, 1.0]
    V = 0.0
    DeltaU = 0.0              # ★ 2026-11-07：交错相互作用（正负交替的 U）
    seed_offset = 0           # ★ 2026-11-08：多 seed 收敛检验；0 ⇒ 与旧数据逐位一致
    init = :neel              # ★ 2026-11-08：初态形态（neel | cdw | cdw_alt）
    npart = nothing           # ★ 2026-11-10：目标电子数（掺杂）；nothing = 半满 L
    phi = 0.0
    time_only = false
    no_gap = false
    bulk_gap_on = false       # ★ 2026-11-03：--bulk-gap，多跑 N±2 / N±4 四个扇区
    n_eig_save = 20
    maxdim = [20, 60, 100, 200, 400, 600, 800, 1000]
    nsweeps = 20   # ★ 2026-11-08：必须 ≥20。nsweeps=8 在 V=2/V=3 都**没收敛**：
                   #   V=3,λ=0.85：8 sweeps 给 50.753007（墙被推到边上，D=0.199）
                   #               20 sweeps 给 50.739397（墙@16，D=0.594）—— 差 0.0136 且形态是错的
    cutoff = 1e-8
    n_edge = nothing          # (c) 中心区窗口：两端各去掉的格点数

    args = ARGS
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--L"
            L = parse(Int, args[i + 1]); i += 2
        elseif a == "--lams"
            lams = parse_floats(args[i + 1]); i += 2
        elseif a == "--alphas"
            alphas = parse_alphas(args[i + 1]); i += 2
        elseif a == "--Us"
            Us = parse_floats(args[i + 1]); i += 2
        elseif a == "--V"
            V = parse(Float64, args[i + 1]); i += 2
        elseif a == "--DeltaU"
            DeltaU = parse(Float64, args[i + 1]); i += 2
        elseif a == "--seed-offset"
            seed_offset = parse(Int, args[i + 1]); i += 2
        elseif a == "--init"
            v = Symbol(args[i + 1])
            v in (:neel, :cdw, :cdw_alt) || error("--init 只接受 neel | cdw | cdw_alt")
            init = v; i += 2
        elseif a == "--npart"
            npart = parse(Int, args[i + 1]); i += 2
        elseif a == "--phi"
            phi = parse(Float64, args[i + 1]); i += 2
        elseif a == "--maxdim"
            maxdim = parse.(Int, split(args[i + 1], ",")); i += 2
        elseif a == "--nsweeps"
            nsweeps = parse(Int, args[i + 1]); i += 2
        elseif a == "--time-only"
            time_only = true; i += 1
        elseif a == "--no-gap"
            no_gap = true; i += 1
        elseif a == "--gap"
            no_gap = false; i += 1    # 容错别名：电荷隙默认就是开的
        elseif a == "--bulk-gap"
            bulk_gap_on = true; i += 1
        elseif a == "--edge-sites"
            n_edge = parse(Int, args[i + 1]); i += 2
        elseif a == "--help"
            println("Usage: julia ssh_dmrg_qp.jl [options]")
            println("  --L <int>         sites (default 20, even)")
            println("  --lams <csv>        λ list (default 0.3,0.6,0.9)")
            println("  --alphas <csv>      α list: golden|sqrt2|1pi|0.37|0.7549|any-float (default golden)")
            println("  --Us <csv>          U list (default 0,1)")
            println("  --V <float>         NN Coulomb V (default 0)")
            println("  --DeltaU <float>   ★ 交错相互作用 ΔU Σ_i (-1)^i n↑ᵢn↓ᵢ（默认 0）")
            println("                      破坏多体 PH（PHerr 误差条失效）；等价于 Delta + 一份相互作用")
            println("                      ⇒ U=0 时一阶效应为零（ΔE0 ∝ −ΔU²）；强制 --no-gap、禁 --bulk-gap")
            println("  --seed-offset <int>★ 换初始态随机种子（默认 0 = 旧行为，逐位可复现）")
            println("  --npart <int>     ★ 目标总电子数（偶数，Sz=0）。默认 nothing = 半满 N=L")
            println("                      掺杂 ⇒ 2k_F=πn 无公度 ⇒ 与调制 2πα 拍频（memory §11.13）")
            println("                      ⚠️ 必须配 --no-gap；文件名加 _N<npart> 防覆盖半满数据")
            println("                      用途：判 DMRG 是否卡在亚稳（同一点跑 0/1/2 比 E0）")
            println("  --init <sym>       ★ 初态：neel(默认) | cdw | cdw_alt")
            println("                      cdw/cdw_alt = 电荷密度波乘积态（奇偶格交替 2,0 / 0,2）")
            println("                      用途：换「破缺」初态，判 DMRG 是否卡在对称但更高的态里")
            println("                      三种初态同 E0 ⇒ 该态是（至少局域）全局最低；某个更低 ⇒ 有更低分支")
            println("  --phi <float>       phase (default 0)")
            println("  --maxdim <csv>      bond-dim schedule (default 20,60,100,200,400,600,800,1000)")
            println("  --nsweeps <int>     sweeps (default 8)")
            println("  --time-only         single-point timing, no save")
            println("  --no-gap            skip charge-gap (faster)")
            println("  --bulk-gap          ★ 多跑 N±2/N±4 四个扇区，给 U≠0 体隙")
            println("                      bulk_gap_mb=[E(N+4)+E(N−4)−E(N+2)−E(N−2)]/2")
            println("                      （U=0 时 ≡ bulk_gap；含 PHerr2/PHerr4 两根免费误差条）")
            println("                      成本 ≈ 7× 单点（含 --gap 的 N±1）；输出文件名带 _bg")
            println("  --edge-sites <int>  (c) 中心区两端各去掉的格点数 (默认 max(2, round(0.10L)))")
            return
        else
            error("unknown arg: $a")
        end
    end

    v, w = 0.7, 1.0   # ML 线固定 v/w=0.7, w=1（能量单位）

    if time_only
        hoppings, _ = qp_hoppings(L, v, w, lams[1], alphas[1], phi)
        sites = siteinds("Electron", L; conserve_qns=true)
        t0 = now()
        e0, psi = run_sector_qp(
            sites, Us[1]; V=V, DeltaU=DeltaU, hoppings=hoppings, npart=npart,
            maxdim=maxdim, nsweeps=nsweeps, cutoff=cutoff,
            outputlevel=0, seed=hash((L, v, w, lams[1], alphas[1], phi, Us[1])),
        )
        el = Dates.value(now() - t0) / 1000
        println("单点计时：L=$L λ=$(lams[1]) α=$(alphas[1]) U=$(Us[1]) -> " *
                "E0=$e0, $(round(el, digits=1))s, χ=$(max_bond_dim(psi))")
        return
    end

    sha8 = grid_sha(L, v, w, phi, V, lams, alphas, Us)
    # ★ 2026-11-03：--bulk-gap 与同参数普通跑的 sha8 相同，必须加后缀区分，
    #   否则会覆盖已有 jld2（sha8 只含 L/v/w/phi/V/lams/alphas/Us）。
    # ★ 2026-11-08：同理，nsweeps 也不在 sha8 里 ⇒ 不同收敛深度会静默覆盖同一文件
    #   （本次事故：nsweeps=8 的一条覆盖掉了 nsweeps=20 的 ccacfb19）。
    #   默认 20 不带后缀（与既有数据集同名），非 20 才加 `_sw<N>`。
    tag = (bulk_gap_on ? "_bg" : "") * (DeltaU != 0.0 ? "_dU$(DeltaU)" : "") *
          (seed_offset != 0 ? "_so$(seed_offset)" : "") *
          (init === :neel ? "" : "_init$(init)") *
          (npart === nothing ? "" : "_N$(npart)") *
          (nsweeps == 20 ? "" : "_sw$(nsweeps)")
    save_path = joinpath(@__DIR__,
        "dmrg_qp_L$(L)_v$(v)_w$(w)_nl$(length(lams))_na$(length(alphas))_nU$(length(Us))_$(sha8)$(tag).jld2")
    generate_dataset_qp(; L=L, v=v, w=w, phi=phi, lams=lams, alphas=alphas, Us=Us,
                        V=V, DeltaU=DeltaU, seed_offset=seed_offset, init=init, npart=npart,
                        n_eig_save=n_eig_save, maxdim=maxdim, nsweeps=nsweeps,
                        cutoff=cutoff, compute_gap=!no_gap, compute_bulk_gap=bulk_gap_on,
                        n_edge=n_edge, save_path=save_path)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_qp()
end
