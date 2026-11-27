using MPI
import SmoQyDQMC

const PKGROOT = dirname(dirname(pathof(SmoQyDQMC)))
include(joinpath(PKGROOT, "tutorials", "hubbard_square_checkpoint.jl"))

const RUN_ROOT = joinpath(@__DIR__, "runs")
mkpath(RUN_ROOT)

MPI.Init()
try
    run_simulation(MPI.COMM_WORLD;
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
        checkpoint_freq = 0.02,
        runtime_limit = Inf,
        Δτ = 0.1,
        seed = 1234,
        filepath = RUN_ROOT
    )
finally
    MPI.Finalize()
end

println("Checkpoint run finished. Next: julia extract_hst.jl")