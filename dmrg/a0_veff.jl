# A0: is the effective bandwidth of a quasiperiodic BOND-modulated chain analytic in lambda?
#
# Model: half-filled spinless chain, t_n = t (1 + lam cos(2*pi*beta*n + phi)), OBC, t = 1.
# beta = F_{n-1}/F_n with L = F_n  (standard Fibonacci approximant).
#
# Estimator (conversion-factor free): the level spacing averaged around E_F,
#     delta(lam) = <eps[m+1+k] - eps[m+1-k]> / (2k),   m = L/2
# and the RATIO  R(lam) = delta(lam)/delta(0).
# If t_eff = t (1 + kappa lam^2) then R = 1 + kappa lam^2.
# We also try R - 1 = a|lam| to see whether the |lam| term is present.
#
# E0(lam) (half-filled ground-state energy) is printed as a cross-check.

using LinearAlgebra, Printf

fs = Int[1, 1]
while fs[end] < 20000
    push!(fs, fs[end] + fs[end-1])
end
Ls = [987, 1597, 2584, 4181]
phis = [0.0, pi/4, pi/2, 3pi/4]
lams = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85]

function spectrum(L, beta, lam, phi)
    e = [ -(1.0 + lam * cos(2pi * beta * n + phi)) for n in 1:L-1 ]
    return eigvals(SymTridiagonal(zeros(L), e))
end

function stats(eps)
    L = length(eps)
    m = L ÷ 2
    k = max(8, round(Int, 0.01 * L))
    delta = (eps[m+1+k] - eps[m+1-k]) / (2k)
    E0 = sum(eps[1:m])
    return delta, E0
end

betas = Dict(L => fs[findfirst(==(L), fs)-1] / fs[findfirst(==(L), fs)] for L in Ls)

println("L, phi-averaged delta(lam)/delta(0)  (OBC, t=1)")
println("each row: lam  " * join(["L=$L" for L in Ls], "     "))

R = Dict{Tuple{Int,Float64}, Float64}()
d0 = Dict{Int, Float64}()
for L in Ls
    ds = [stats(spectrum(L, betas[L], 0.0, 0.0))[1] for _ in 1:1]
    d0[L] = ds[1]
end

for lam in lams
    rowv = Float64[]
    for L in Ls
        vals = [stats(spectrum(L, betas[L], lam, phi))[1] for phi in phis]
        r = (sum(vals) / length(vals)) / d0[L]
        push!(rowv, r)
        R[(L, lam)] = r
    end
    @printf("lam=%.2f   ", lam)
    for L in Ls
        @printf("%9.6f  ", R[(L, lam)])
    end
    println()
end

println()
println("=== fit R-1 = a*lam^2  vs  R-1 = b*|lam|  (least squares, lam <= 0.6) ===")
sub = [l for l in lams if l <= 0.6 + 1e-9]
for L in Ls
    y2 = [R[(L, l)] - 1.0 for l in sub]
    x2 = [l^2 for l in sub]
    x1 = [abs(l) for l in sub]
    a = sum(x2 .* y2) / sum(x2 .* x2)
    b = sum(x1 .* y2) / sum(x1 .* x1)
    r2a = 1 - sum((y2 .- a .* x2).^2) / sum((y2 .- sum(y2)/length(y2)).^2)
    r2b = 1 - sum((y2 .- b .* x1).^2) / sum((y2 .- sum(y2)/length(y2)).^2)
    @printf("L=%5d   kappa (lam^2 fit) = %+9.5f   R^2=%7.5f   |   b (|lam| fit) = %+9.5f   R^2=%7.5f\n",
            L, a, r2a, b, r2b)
end

println()
println("=== residual test at the LARGEST L (does lam^2 alone describe it?) ===")
L = Ls[end]
y2 = [R[(L, l)] - 1.0 for l in sub]; x2 = [l^2 for l in sub]
a = sum(x2 .* y2) / sum(x2 .* x2)
for l in lams
    pred = a * l^2
    @printf("lam=%.2f   R-1 = %+9.6f   a*lam^2 = %+9.6f   resid = %+9.6f\n",
            l, R[(L, l)] - 1.0, pred, R[(L, l)] - 1.0 - pred)
end

println()
println("=== E0(lam) - E0(0), half filling, per site, vs lam^2 (sign check) ===")
for L in [Ls[end]]
    E00 = stats(spectrum(L, betas[L], 0.0, 0.0))[2]
    for lam in [0.3, 0.6, 0.85]
        Es = [stats(spectrum(L, betas[L], lam, phi))[2] for phi in phis]
        dE = (sum(Es) / length(Es) - E00) / L
        @printf("L=%d  lam=%.2f   dE0/L = %+12.7f   dE0/L/lam^2 = %+12.7f\n", L, lam, dE, dE / lam^2)
    end
end
