import SmoQyDQMC

const PKGROOT = dirname(dirname(pathof(SmoQyDQMC)))
include(joinpath(PKGROOT, "tutorials", "hubbard_square.jl"))

const RUN_ROOT = joinpath(@__DIR__, "runs")
mkpath(RUN_ROOT)

run_simulation(;
    sID = 1,
    U = 4.0,
    t′ = 0.0,
    μ = 0.0,
    L = 4,
    β = 2.0,
    N_therm = 500,
    N_measurements = 1000,
    N_bins = 20,
    N_updates = 5,
    Δτ = 0.1,
    seed = 1234,
    filepath = RUN_ROOT
)

println("Pilot finished. Look for global_stats.csv (sgn) under: ", RUN_ROOT)