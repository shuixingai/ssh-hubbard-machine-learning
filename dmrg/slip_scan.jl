# slip_scan.jl —— 纸笔检查的可执行版：CDW 相滑移（域壁）位置的**二阶半经典势** W(j)
#
# 背景（memory 11.13）：我们想拿"墙位"当 label。但如果墙位能用二阶微扰理论
# （把域壁当粒子、把调制的局域跃迁当势）算出来，那它就是**闭式**的 ⇒ 按 master
# constraint 直接死，不必跑 DMRG。这个脚本就是把那个二阶估计算出来。
#
# 参考态 |0>：CDW 乘积态（D=双占据，H=空），在 bond j 处插一个相滑移。
# 相滑移 = 站点 j 与 j+1 同类型（因为 D/H 的交替在这里断了）。
#
# 经典能量：E0 = U·#D + V·Σ_bonds n_i n_{i+1}（乘积态没有动能，动能是虚过程）
# 二阶修正：E(j) = E0 - Σ_{单跳} |t_b|² / (E_n - E0)
#   · 只在 (D,H) 键上单跳不阻塞（(H,H) 没电子，(D,D) 跳上去变 3 电子被禁）
#   · 自旋两个通道各算一次
#
# 用法：julia slip_scan.jl [L] [λ] [φ] [U]
#   默认 L=32 λ=0.85 φ=0 U=4（= 我们已有 DMRG 数据的设置）

using Printf

const V_HOP = 0.7
const W_HOP = 1.0
const ALPHA = 0.6180339887498949

"""bond j 连接站点 j 和 j+1；j 奇 = v 键，j 偶 = w 键（w_n 在 bond 2n 上）。"""
bond_t(j, lam, phi) = isodd(j) ? V_HOP : W_HOP * (1 + lam * cos(2pi * ALPHA * (j ÷ 2) + phi))

"""相滑移在 bond j 的参考态。站点 j 与 j+1 同类型，之后继续交替。"""
function refstate(L, j)
    up = zeros(Bool, L)
    dn = zeros(Bool, L)
    tj = isodd(j) ? 2 : 0                 # 站点 j 的类型（2=D, 0=H）
    for i in 1:L
        typ = i <= j ? (isodd(i) ? 2 : 0) : (isodd(i - j) ? tj : 2 - tj)
        if typ == 2
            up[i] = true
            dn[i] = true
        end
    end
    return up, dn
end

nelec(up, dn) = sum(up) + sum(dn)

function eclass(up, dn, U, V)
    L = length(up)
    e = 0.0
    for i in 1:L
        if up[i] && dn[i]
            e += U
        end
    end
    for j in 1:(L - 1)
        e += V * (Int(up[j]) + Int(dn[j])) * (Int(up[j + 1]) + Int(dn[j + 1]))
    end
    return e
end

"""二阶能量 W(j)。参考态电子数必须等于目标 N（半满时 N=L，只有偶数 j 合法）。"""
function W2(j, L, lam, phi, U, V)
    up, dn = refstate(L, j)
    e0 = eclass(up, dn, U, V)
    corr = 0.0
    for b in 1:(L - 1)
        t = bond_t(b, lam, phi)
        for (i, k) in ((b, b + 1), (b + 1, b))
            for spin in 1:2
                u = copy(up)
                d = copy(dn)
                src = spin == 1 ? u : d
                dst = spin == 1 ? u : d
                src[i] || continue
                (Int(u[k]) + Int(d[k])) >= 2 && continue
                src[i] = false
                if spin == 1
                    u[k] = true
                else
                    d[k] = true
                end
                de = eclass(u, d, U, V) - e0
                abs(de) < 1e-9 && (de = 1e-9)
                corr += t^2 / de
            end
        end
    end
    return e0 - corr
end

function main_slip()
    L   = length(ARGS) >= 1 ? parse(Int, ARGS[1])   : 32
    lam = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.85
    phi = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 0.0
    U   = length(ARGS) >= 4 ? parse(Float64, ARGS[4]) : 4.0

    println("L=$L  λ=$lam  φ=$phi  U=$U  v=$V_HOP  w=$W_HOP  α=$ALPHA")
    println("半满 ⇒ 只有偶数 j 合法（奇数 j 会多出 2 个电子）")
    println()
    @printf("%6s  %10s  %6s   %s\n", "V", "argmin W(j)", "W_min", "W(j) 最小的 5 个 j（升序）")

    for V in (2.0, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 3.0)
        js = [j for j in 2:2:(L - 2) if nelec(refstate(L, j)...) == L]
        isempty(js) && (println("V=$V: 没有合法 j（L 必须为偶数）"); continue)
        ws = [W2(j, L, lam, phi, U, V) for j in js]
        order = sortperm(ws)
        best = js[order[1]]
        @printf("%6.2f  %10d  %10.6f   ", V, best, ws[order[1]])
        println(join(["j=$(js[o])" for o in order[1:min(5, end)]], "  "))
    end
end

main_slip()
