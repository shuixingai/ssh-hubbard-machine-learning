# wallpos.jl  (v4)  compact CDW phase-slip reader for the phi-scan
#
# usage:  julia --project=. wallpos.jl [lam] [V]
#   no args      -> every file, no filter
#   one arg      -> only that lam
#   two args     -> only that lam and that V
#
# At half filling nu = 1, so  sig_i = (rho_i - nu) * (-1)^i  is the staggered
# charge.  A single domain wall shows up as EXACTLY ONE sign flip of sig.
# L sites => L-1 bonds; the mirror-invariant bond is L/2, so "d" is measured
# from there (L=32 -> bond 16).
#
# v4: THE ACTUAL BUG.  Every one of these files was written by
#     `jldsave(fn; data = dict)`, so the TOP LEVEL holds a single key "data"
#     and everything (V, phi, lam_arr, density_profiles, ...) lives one level
#     down.  `haskey(top, "density_profiles")` is therefore false for EVERY
#     file -- that is why v1 printed "(no matching rows)" and v3 reported
#     "no density_profiles" 80 times.  dump_rho.jl has always unwrapped this
#     (`data = haskey(d,"data") ? d["data"] : d`, its line 40); wallpos did not.
# v3: everything inside main(), because a top-level `for` is SOFT scope and
#     `nall += 1` created a new local -> UndefVarError.  (v2 never ran.)
# v2: whole per-file block in try/catch; summary block first.

using JLD2, Printf

const LAMF = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : nothing
const VF   = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : nothing
const LO   = 5     # ignore this many sites at each end when hunting flips

sigstr(s) = String(join((abs(x) < 0.02 ? '.' : (x > 0 ? '+' : '-')) for x in s))

# 8-hex-char grid hash inside the filename, else the bare name
function tagof(fn)
    for t in split(replace(fn, ".jld2" => ""), '_')
        (length(t) == 8 && all(c -> c in '0':'9' || c in 'a':'f', t)) && return String(t)
    end
    return replace(fn, ".jld2" => "")
end

function one_row(d, a, b, c, lams, alph, Us, V, phi, tag)
    rho4 = d["density_profiles"]
    rho = try Vector{Float64}(rho4[a, b, c, :]) catch; return nothing end
    L  = length(rho)
    nu = sum(rho) / L
    s  = [ (rho[i] - nu) * (isodd(i) ? -1.0 : 1.0) for i in 1:L ]
    lo = min(LO, max(1, L ÷ 4))
    hi = L - lo
    mir = L ÷ 2
    flips = Int[]
    for k in lo:hi
        (abs(s[k]) < 1e-6 || abs(s[k + 1]) < 1e-6) && continue
        sign(s[k]) != sign(s[k + 1]) && push!(flips, k)
    end
    kmin = lo + argmin(abs.(s[lo:hi])) - 1
    dstr = isempty(flips) ? "none" :
           join([(flips[j] - mir > 0 ? "+" : "") * string(flips[j] - mir) for j in eachindex(flips)], ",")
    E0  = try Float64(d["energies"][a, b, c]) catch; NaN end
    chi = try Int(d["max_bond_dim"][a, b, c]) catch; 0 end
    return @sprintf("%-8s phi=%.3f lam=%.3f a=%.4f U=%.1f V=%.2f L=%d n=%.4f chi=%4d E0=%12.6f | wall=%-6s d=%-7s min|s|@%2d | %s",
                    tag, phi, lams[a], alph[b], Us[c], V, L, nu, chi, E0,
                    isempty(flips) ? "none" : join(flips, ","), dstr, kmin, sigstr(s))
end

function main()
    rows  = Tuple{Float64, Float64, String}[]
    diags = String[]
    inv   = Tuple{Float64, Float64, Float64}[]
    nall = 0
    nok  = 0

    for fn in sort(filter(f -> endswith(f, ".jld2"), readdir()))
        nall += 1
        raw = try
            JLD2.load(fn)
        catch
            nothing
        end
        if raw === nothing
            push!(diags, "  [load fail]  $fn")
            continue
        end
        nok += 1
        d = haskey(raw, "data") ? raw["data"] : raw        # <-- the v4 fix
        if !haskey(d, "density_profiles")
            push!(diags, "  [no density_profiles]  $fn   (top keys=$(length(keys(raw))), wrapped=$(haskey(raw, "data")))")
            continue
        end
        V    = try Float64(d["V"])   catch; NaN end
        phi  = try Float64(d["phi"]) catch; NaN end
        lams = try Vector{Float64}(d["lam_arr"])   catch; Float64[] end
        alph = try Vector{Float64}(d["alpha_arr"]) catch; Float64[] end
        Us   = try Vector{Float64}(d["U_arr"])     catch; Float64[] end
        tag  = tagof(fn)
        got  = 0

        for a in eachindex(lams), b in eachindex(alph), c in eachindex(Us)
            (LAMF !== nothing && abs(lams[a] - LAMF) > 1e-9) && continue
            push!(inv, (lams[a], V, phi))
            (VF !== nothing && abs(V - VF) > 1e-9) && continue
            str = one_row(d, a, b, c, lams, alph, Us, V, phi, tag)
            str === nothing && continue
            push!(rows, (lams[a], phi, str))
            got += 1
        end

        got == 0 && push!(diags, @sprintf("  [no row]  %s   V=%s phi=%s lam=%s", fn, V, phi, lams))
    end

    # ------------- summary first (so `| head` still shows the diagnosis) -------
    println("wallpos v4 -- filter:  lam = ", LAMF === nothing ? "any" : LAMF,
            "   V = ", VF === nothing ? "any" : VF)
    println("files scanned=$nall  loaded=$nok  rows=$(length(rows))")
    println()
    if !isempty(inv)
        sort!(unique!(inv))
        same = all(t -> t[1] ≈ inv[1][1], inv)
        println(same ? "inventory of (V, phi) present at lam=$(inv[1][1]):" :
                       "inventory of (lam, V, phi) present:")
        for t in inv
            println(same ? @sprintf("   V=%.2f  phi=%.3f", t[2], t[3]) :
                           @sprintf("   lam=%.3f  V=%.2f  phi=%.3f", t[1], t[2], t[3]))
        end
        println()
    end
    if !isempty(diags)
        println("skipped / unmatched:")
        foreach(println, diags)
        println()
    end

    sort!(rows, by = r -> (r[1], r[2]))
    if isempty(rows)
        println("(no matching rows)")
    else
        println("wall = bond of the single sign flip of sig ;  d = displacement from the mirror-invariant bond L/2")
        println("(sig threshold for '.': |sig| < 0.02)")
        println()
        foreach(r -> println(r[3]), rows)
    end
end

main()
