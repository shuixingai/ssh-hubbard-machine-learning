# c_route_audit.jl -- READ-ONLY audit of existing DMRG JLD2 outputs for route C.
#
# What this is
# ------------
# Loads existing .jld2 files and prints schema / parameter coverage / chi-cap
# metadata / raw entanglement-spectrum clusters. It NEVER writes a phase label
# and never runs DMRG.
#
# What this is NOT
# ----------------
# It cannot say whether any C-route label is physically valid. A schema report
# is a bookkeeping check, not a physics result.
#
# Why clustering is re-implemented here instead of reusing read_ent_spectra.jl
# --------------------------------------------------------------------------
# read_ent_spectra.jl is a standalone CLI: it calls main() at top level, so
# `include`-ing it would immediately execute it and parse this script's ARGS.
# It also prints the (already refuted) Li-Haldane multiplicity interpretation.
# This audit therefore only reports raw cluster sizes / adjacent gaps and does
# no symmetry interpretation at all. Use read_ent_spectra.jl directly when the
# multiplicity reading is what you want.
#
# Usage
# -----
#   julia --project=. c_route_audit.jl [--tol 1e-3] file1.jld2 [more.jld2 ...]
#
# 2026-11-22 revision (fixes over the first version):
#   - missing-field message no longer claims U_arr is absent when it is present;
#     QP axes, convergence metadata and chi-cap flags are reported separately.
#   - chi_capped may be a scalar or an array (both handled).
#   - maxdim may be a scalar or an array (both handled); at-cap test uses >= and
#     is skipped when maxdim is absent (previously compared against `missing`).
#   - clustering tolerance is a CLI option instead of a hard-coded literal.

using JLD2
using Printf
using Statistics

const GRID_PLAIN_FIELDS = ("L", "npart", "V")
const CONV_FIELDS = ("maxdim", "nsweeps", "cutoff")
const QP_AXIS_FIELDS = ("lam_arr", "alpha_arr", "U_arr")
const UNIFORM_AXIS_FIELDS = ("t1_arr", "t2_arr", "U_arr")

unwrap_root(d) = haskey(d, "data") ? d["data"] : d

function finite_stats(x)
    if x isa Real
        return isfinite(x) ? @sprintf("scalar %g", x) : "scalar nonfinite"
    end
    y = Float64[v for v in x if v isa Real && isfinite(v)]
    isempty(y) && return "none"
    @sprintf("n=%d min=%.6g median=%.6g max=%.6g",
             length(y), minimum(y), median(y), maximum(y))
end

# maxdim can be stored as an Int or as a growth schedule; normalise to a scalar.
function cap_value(d)
    haskey(d, "maxdim") || return nothing
    m = d["maxdim"]
    m isa AbstractArray && (isempty(m) && return nothing)
    return m isa AbstractArray ? maximum(m) : m
end

as_bool_vec(x) = x isa AbstractArray ? x : [x]
is_true(x) = x isa Bool && x

function spectrum_clusters(es; tol=1e-3, nlevels=12)
    x = sort(Float64[v for v in es if v isa Real && isfinite(v)])
    isempty(x) && return Int[], Float64[], NaN
    x = x[1:min(length(x), nlevels)]
    clusters = Int[]
    gaps = Float64[]
    n = 1
    for i in 2:length(x)
        gap = x[i] - x[i-1]
        push!(gaps, gap)
        if gap <= tol
            n += 1
        else
            push!(clusters, n)
            n = 1
        end
    end
    push!(clusters, n)
    ent_gap = isempty(gaps) ? NaN : maximum(gaps)
    return clusters, gaps, ent_gap
end

function print_presence(d, names)
    for name in names
        println(rpad("  " * name, 24), haskey(d, name) ? "present" : "MISSING")
    end
end

# Infer how many parameter points the file claims, from whichever axis arrays
# it stores. Used to cross-check `energies` and the leading dims of
# `ent_spectra` (a mismatch means points are missing or axes are transposed).
function expected_grid_size(d)
    if haskey(d, "lam_arr")
        names = ("lam_arr", "alpha_arr", "U_arr")
    elseif haskey(d, "t1_arr") && haskey(d, "t2_arr")
        names = ("t1_arr", "t2_arr", "U_arr")
    else
        return nothing, String[]
    end
    present = [n for n in names if haskey(d, n) && d[n] isa AbstractArray]
    isempty(present) && return nothing, String[]
    return prod(length(d[n]) for n in present), present
end

function audit_grid(d, path; tol=1e-3)
    println("\n=== GRID DATA: ", path, " ===")

    println("basic fields (informational; MISSING is not an error):")
    print_presence(d, GRID_PLAIN_FIELDS)
    println("convergence metadata:")
    print_presence(d, CONV_FIELDS)

    missing_axes = [n for n in QP_AXIS_FIELDS if !haskey(d, n)]
    if isempty(missing_axes)
        println("QP axes: all present -> this file does carry QP (lambda, alpha, U) coverage")
    else
        println("QP axes: missing ", join(missing_axes, ", "))
        println("Interpretation: without lam_arr / alpha_arr this is NOT a QP dataset,",
                " whatever else it contains.")
    end

    if all(n -> haskey(d, n), UNIFORM_AXIS_FIELDS) && !haskey(d, "alpha_arr")
        println("Candidate role: uniform 1D SSH-Hubbard reference only",
                " (supports schema QA / calibration, not QP or 2D claims).")
    end

    grid, axes = expected_grid_size(d)
    if grid === nothing
        println("coverage: cannot infer a grid (need lam_arr/alpha_arr or t1_arr/t2_arr)")
    else
        desc = join([string(n, "=", length(d[n])) for n in axes], " x ")
        main = "coverage: grid " * desc * " = $grid points"
        if haskey(d, "energies")
            ne = length(d["energies"])
            println(main, "; energies n=$ne -> ", ne == grid ? "consistent" :
                    "MISMATCH (missing or extra points)")
        else
            println(main, "; no energies field to compare")
        end
        if haskey(d, "ent_spectra")
            s = size(d["ent_spectra"])
            k = min(length(s) - 1, length(axes))
            lead = s[1:k]
            want = Tuple(length(d[a]) for a in axes[1:k])
            println(rpad("  ent_spectra axes", 22), "leading dims $(lead) vs grid $(want) -> ",
                    lead == want ? "consistent" : "MISMATCH (check axis order)")
        end
    end

    for name in ("t1_arr", "t2_arr", "lam_arr", "alpha_arr", "U_arr",
                 "L", "V", "npart", "phi", "nsweeps", "cutoff", "maxdim")
        haskey(d, name) || continue
        println(rpad(name, 22), repr(d[name]))
    end

    haskey(d, "energies") && println(rpad("energies", 22), finite_stats(d["energies"]))

    capval = cap_value(d)
    chi = haskey(d, "max_bond_dim") ? d["max_bond_dim"] :
          haskey(d, "bond_dims") ? d["bond_dims"] : nothing
    if chi === nothing
        println(rpad("chi cap", 22), "unknown; no saved bond-dimension field")
    elseif !(chi isa AbstractArray)
        println(rpad("chi max", 22), repr(chi), " (scalar field)")
    else
        println(rpad("chi", 22), finite_stats(chi))
        if haskey(d, "chi_capped")
            cap = as_bool_vec(d["chi_capped"])
            ncapped = count(is_true, cap)
            println(rpad("chi cap", 22), "maxdim=$capval, flag says capped at $ncapped/$(length(cap)) points")
        elseif capval === nothing
            println(rpad("chi cap", 22), "no maxdim field; cannot test the cap")
        else
            atcap = count(x -> x isa Real && x >= capval, chi)
            println(rpad("chi cap", 22),
                    "maxdim=$capval, at-cap=$atcap/$(length(chi)) entries (proxy; no chi_capped flag)")
        end
    end

    if haskey(d, "ent_spectra")
        es = d["ent_spectra"]
        println(rpad("ent_spectra", 22), "size=$(size(es))")
        idx = ntuple(_ -> 1, ndims(es) - 1)
        spec = vec(es[idx..., :])
        clusters, gaps, egap = spectrum_clusters(spec; tol=tol)
        println("first entry: low-level cluster sizes ", clusters)
        println("first entry: adjacent gaps ", round.(gaps, sigdigits=4))
        println("first entry: largest adjacent gap among the listed levels = ",
                round(egap, sigdigits=5), " (diagnostic only, NOT a phase label)")
        for name in ("n_bonds_sv", "n_edge", "phi")
            haskey(d, name) && println(rpad(name, 22), repr(d[name]))
        end
        println("cut warning: check bond parity / window metadata before comparing",
                " entanglement spectra across L.")
    else
        println("ent_spectra: absent; this file cannot support an entanglement-spectrum audit")
    end
end

function audit_rows(d, path)
    println("\n=== ROW/WINDOW DATA: ", path, " ===")
    println("This is a window/estimator scan, not a phase-label dataset.")
    for name in ("L", "pot", "BETA", "rmax", "maxdim", "nsweeps")
        haskey(d, name) && println(rpad(name, 22), repr(d[name]))
    end
    haskey(d, "rows") || return
    rows = d["rows"]
    isempty(rows) && return
    println(rpad("rows", 22), length(rows))
    println("row fields: ", propertynames(rows[1]))
    for name in propertynames(rows[1])
        vals = [getproperty(r, name) for r in rows]
        if all(v -> v isa Real, vals)
            println("  ", rpad(string(name), 18), finite_stats(vals))
        end
    end
    hasproperty(rows[1], :lam) && println("unique lambda: ", sort(unique(r.lam for r in rows)))
    hasproperty(rows[1], :phi) && println("unique phi: ", sort(unique(r.phi for r in rows)))
    hasproperty(rows[1], :C) && println("C length: ", length(rows[1].C),
                                         " correlation samples per row")
    println("Caveat: top-level maxdim/nsweeps are 1 in this legacy scan schema;",
            " do not treat them as DMRG convergence metadata.")
end

function main()
    tol = 1e-3
    files = String[]
    i = 1
    while i <= length(ARGS)
        a = ARGS[i]
        if a == "--tol"
            i + 1 > length(ARGS) && error("--tol needs a value")
            tol = parse(Float64, ARGS[i + 1])
            i += 2
        elseif startswith(a, "--")
            error("unknown option: $a")
        else
            push!(files, a)
            i += 1
        end
    end
    isempty(files) && error("Usage: julia --project=. c_route_audit.jl [--tol 1e-3] file1.jld2 ...")

    for path in files
        if !isfile(path)
            println("\n=== MISSING: ", path, " ===")
            continue
        end
        root = unwrap_root(load(path))
        if haskey(root, "rows")
            audit_rows(root, path)
        else
            audit_grid(root, path; tol=tol)
        end
    end
    println("\nNo phase labels were generated.",
            " This script audits schema / coverage / convergence metadata only.")
end

main()
