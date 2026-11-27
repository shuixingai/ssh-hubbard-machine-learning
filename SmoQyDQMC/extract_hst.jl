using Serialization
import SmoQyDQMC

const RUN_ROOT = joinpath(@__DIR__, "runs")
const PREFIX = "hubbard_square_U4.00_tp0.00_mu0.00_L4_b2.00"

sim = SmoQyDQMC.SimulationInfo(
    filepath = RUN_ROOT,
    datafolder_prefix = PREFIX,
    sID = 1
)

checkpoint, _ = SmoQyDQMC.read_jld2_checkpoint(sim)
hst = checkpoint["hst_parameters"]

out = joinpath(RUN_ROOT, "hst_last.jls")
serialize(out, (
    s = hst.s,
    L = 4,
    β = 2.0,
    Δτ = 0.1,
    U = 4.0,
    μ = 0.0
))

println("saved ", out, "  size(s)=", size(hst.s))