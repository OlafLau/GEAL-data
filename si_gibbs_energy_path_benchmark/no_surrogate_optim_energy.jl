using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

include("../../src/Surrogates.jl")
include("../../src/Predictors.jl")
include("../../src/Sampling.jl")
include("../../src/Blackboxs.jl")
include("../../src/Frameworks.jl")

using .Surrogates
using .Predictors
using .Sampling
using .Blackboxs
using .Frameworks
using CSV
using DataFrames
using LaTeXStrings
using Optim
using Plots
using Printf
using Roots

const PARAMS = (αA=1.0, αB=0.5, χN=5.0)
const TOL = 1e-8
const MAX_ITERS = 20
const OUTDIR = @__DIR__
const HEATMAP_NGRID = 1200

const OPTIM_SOLVERS = [
    ("BFGS", Optim.BFGS()),
    ("LBFGS", Optim.LBFGS()),
    ("GradientDescent", Optim.GradientDescent()),
    ("ConjugateGradient", Optim.ConjugateGradient()),
]

function csv_escape(x)
    s = string(x)
    if occursin(",", s) || occursin("\"", s) || occursin("\n", s)
        return "\"" * replace(s, "\"" => "\"\"") * "\""
    end
    return s
end

function write_csv(path, header, rows)
    open(path, "w") do io
        println(io, join(header, ","))
        for row in rows
            println(io, join(csv_escape.(row), ","))
        end
    end
end

function gibbs_value(F_ca, F_cb, ϕ0, pa, pb)
    if pa >= ϕ0 || pb <= ϕ0 || pa >= pb
        return Inf
    end
    va = (pb - ϕ0) / (pb - pa)
    vb = 1.0 - va
    return va * F_ca(pa) + vb * F_cb(pb)
end

function default_ge_phi0(search_range_a, search_range_b)
    pa0 = (search_range_a[1] + search_range_a[end]) / 2.0
    pb0 = (search_range_b[1] + search_range_b[end]) / 2.0
    return (pa0 + pb0) / 2.0
end

function write_true_gibbs_heatmap(path, params; ngrid=HEATMAP_NGRID, ϕ0)
    F_true = ϕ -> fh_free_energy(ϕ, params.αA, params.αB, params.χN)
    open(path, "w") do io
        println(io, "phi_alpha,phi_beta,G")
        for pa in range(1e-4, ϕ0 - 1e-4, length=ngrid)
            for pb in range(ϕ0 + 1e-4, 1.0 - 1e-4, length=ngrid)
                pa >= pb && continue
                G = gibbs_value(F_true, F_true, ϕ0, pa, pb)
                println(io, join((pa, pb, G), ","))
            end
        end
    end
end

function run_direct_optim_track(solver_name, solver_algo, true_Gstar)
    initial_ϕs = generate_initial_points_from_spinodal(PARAMS; buffer=1e-4)
    search_a = range(initial_ϕs[1][1] + 1e-5, initial_ϕs[1][end] - 1e-5, length=100)
    search_b = range(initial_ϕs[2][1] + 1e-5, initial_ϕs[2][end] - 1e-5, length=100)

    ϕ0 = default_ge_phi0(search_a, search_b)
    lower = [search_a[1], search_b[1]]
    upper = [search_a[end], search_b[end]]
    initial_guess = [(search_a[1] + search_a[end]) / 2.0, (search_b[1] + search_b[end]) / 2.0]
    initial_guess[1] = clamp(initial_guess[1], lower[1] + 1e-5, ϕ0 - 1e-5)
    initial_guess[2] = clamp(initial_guess[2], ϕ0 + 1e-5, upper[2] - 1e-5)

    F_true = ϕ -> fh_free_energy(ϕ, PARAMS.αA, PARAMS.αB, PARAMS.χN)
    μ_true = ϕ -> fh_chemical_potential(ϕ, PARAMS.αA, PARAMS.αB, PARAMS.χN)

    eval_calls = Ref(0)
    rows = []

    function G_tracked(x)
        pa, pb = x[1], x[2]
        G = gibbs_value(F_true, F_true, ϕ0, pa, pb)
        eval_calls[] += 2
        push!(rows, (
            "direct_optim",
            solver_name,
            length(rows) + 1,
            eval_calls[],
            pa,
            pb,
            G,
            abs(G - true_Gstar),
        ))
        return G
    end

    function G_grad!(grad, x)
        pa, pb = x[1], x[2]
        if pa >= ϕ0 || pb <= ϕ0 || pa >= pb
            grad[1] = 0.0
            grad[2] = 0.0
            return
        end
        va = (pb - ϕ0) / (pb - pa)
        vb = 1.0 - va
        slope = (F_true(pb) - F_true(pa)) / (pb - pa)
        grad[1] = va * (μ_true(pa) - slope)
        grad[2] = vb * (μ_true(pb) - slope)
    end

    status = "not_converged"
    iterations = 0
    final_pa, final_pb, final_G = NaN, NaN, NaN

    try
        res = optimize(
            G_tracked,
            G_grad!,
            lower,
            upper,
            initial_guess,
            Fminbox(solver_algo),
            Optim.Options(g_abstol=TOL, iterations=MAX_ITERS),
        )
        iterations = Optim.iterations(res)
        final_pa, final_pb = Optim.minimizer(res)
        final_G = Optim.minimum(res)
        status = Optim.converged(res) ? "converged" : "not_converged"
    catch err
        @warn "Direct Optim failed" solver_name err
        status = "failed"
    end

    summary = (
        "direct_optim",
        solver_name,
        status,
        iterations,
        eval_calls[],
        final_pa,
        final_pb,
        final_G,
        abs(final_G - true_Gstar),
    )

    return rows, summary
end

function run_surrogate_reference(true_Gstar)
    initial_ϕs = generate_initial_points_from_spinodal(PARAMS; buffer=1e-4)
    (pa_pred, pb_pred), Fg_pred, hist = run_surrogate_loop(
        PARAMS;
        initial_ϕs=initial_ϕs,
        predictor=:ge,
        sampling_strategy="OPS",
        tol=TOL,
        max_iters=MAX_ITERS,
        ground_true=true,
        verbose=false,
        solver_algo=Optim.BFGS(),
        surrogate_func=chs_surrogate,
    )

    search_a0 = range(initial_ϕs[1][1] + 1e-5, initial_ϕs[1][end] - 1e-5, length=100)
    search_b0 = range(initial_ϕs[2][1] + 1e-5, initial_ϕs[2][end] - 1e-5, length=100)
    ϕ0 = default_ge_phi0(search_a0, search_b0)
    F_true = ϕ -> fh_free_energy(ϕ, PARAMS.αA, PARAMS.αB, PARAMS.χN)

    rows = []
    for i in eachindex(hist["phi_a"])
        pa = hist["phi_a"][i]
        pb = hist["phi_b"][i]
        G = gibbs_value(F_true, F_true, ϕ0, pa, pb)
        push!(rows, (
            "surrogate_CHS_OPS",
            "BFGS",
            i,
            hist["blackbox_calls"][i],
            pa,
            pb,
            G,
            abs(G - true_Gstar),
        ))
    end

    summary = (
        "surrogate_CHS_OPS",
        "BFGS",
        "converged",
        hist["iters"],
        isempty(hist["blackbox_calls"]) ? 0 : hist["blackbox_calls"][end],
        pa_pred,
        pb_pred,
        isempty(rows) ? NaN : rows[end][7],
        isempty(rows) ? NaN : rows[end][8],
    )

    return rows, summary
end

function plot_energy_convergence(path)
    df = CSV.read(path, DataFrame)
    df = df[isfinite.(df.energy_error) .& (df.energy_error .> 0), :]

    colors = Dict(
        "BFGS" => :royalblue,
        "LBFGS" => :crimson,
        "GradientDescent" => :darkorange,
        "ConjugateGradient" => :forestgreen,
        "CHS-OPS-BFGS" => :magenta,
    )
    markers = Dict(
        "BFGS" => :circle,
        "LBFGS" => :diamond,
        "GradientDescent" => :utriangle,
        "ConjugateGradient" => :rect,
        "CHS-OPS-BFGS" => :pentagon,
    )
    linestyles = Dict(
        "BFGS" => :solid,
        "LBFGS" => :dash,
        "GradientDescent" => :dot,
        "ConjugateGradient" => :dashdot,
        "CHS-OPS-BFGS" => :solid,
    )

    default(
        fontfamily="Computer Modern",
        framestyle=:box,
        grid=true,
        gridalpha=0.25,
        tickfontsize=8,
        guidefontsize=10,
        legendfontsize=7,
        dpi=300,
    )

    plt = plot(
        xlabel="Function / blackbox evaluations",
        ylabel=L"|G-G^*|",
        yscale=:log10,
        legend=:topright,
        size=(720, 500),
        margin=5Plots.mm,
    )

    direct_order = ["BFGS", "LBFGS", "GradientDescent", "ConjugateGradient"]
    for solver in direct_order
        sdf = df[(df.method .== "direct_optim") .& (df.solver .== solver), :]
        sort!(sdf, :step)
        isempty(sdf) && continue
        plot!(
            plt,
            sdf.evaluations,
            sdf.energy_error;
            label=solver,
            color=colors[solver],
            marker=markers[solver],
            markersize=3.5,
            markerstrokewidth=0.5,
            linewidth=1.6,
            linestyle=linestyles[solver],
        )
    end

    sdf = df[df.method .== "surrogate_CHS_QS", :]
    sort!(sdf, :step)
    if !isempty(sdf)
        label = "CHS-OPS-BFGS"
        plot!(
            plt,
            sdf.evaluations,
            sdf.energy_error;
            label=label,
            color=colors[label],
            marker=markers[label],
            markersize=5,
            markerstrokewidth=0.5,
            linewidth=1.8,
            linestyle=linestyles[label],
        )
    end

    for ext in ("png", "pdf", "svg")
        savefig(plt, joinpath(OUTDIR, "no_surrogate_optim_energy_convergence.$ext"))
    end
end

function main()
    true_pa, true_pb, _, _ = solve_gce_root(
        x -> fh_free_energy(x, PARAMS.αA, PARAMS.αB, PARAMS.χN),
        x -> fh_chemical_potential(x, PARAMS.αA, PARAMS.αB, PARAMS.χN),
        collect(range(1e-4, 1.0 - 1e-4, length=50000));
        method=Roots.Bisection(),
    )

    initial_ϕs = generate_initial_points_from_spinodal(PARAMS; buffer=1e-4)
    search_a0 = range(initial_ϕs[1][1] + 1e-5, initial_ϕs[1][end] - 1e-5, length=100)
    search_b0 = range(initial_ϕs[2][1] + 1e-5, initial_ϕs[2][end] - 1e-5, length=100)
    ϕ0 = default_ge_phi0(search_a0, search_b0)
    F_true = ϕ -> fh_free_energy(ϕ, PARAMS.αA, PARAMS.αB, PARAMS.χN)
    true_Gstar = gibbs_value(F_true, F_true, ϕ0, true_pa, true_pb)

    metadata_rows = [
        ("alpha_A", PARAMS.αA),
        ("alpha_B", PARAMS.αB),
        ("chiN", PARAMS.χN),
        ("benchmark_source", "test_solver/test_benchmark.jl"),
        ("surrogate_reference", "chs_surrogate + OPS + BFGS(GE)"),
        ("tolerance", TOL),
        ("max_iters", MAX_ITERS),
        ("true_phi_alpha", true_pa),
        ("true_phi_beta", true_pb),
        ("gibbs_overall_phi0", ϕ0),
        ("true_Gstar", true_Gstar),
    ]
    write_csv(joinpath(OUTDIR, "no_surrogate_optim_energy_metadata.csv"), ["key", "value"], metadata_rows)

    write_true_gibbs_heatmap(
        joinpath(OUTDIR, "no_surrogate_optim_heatmap_grid.csv"),
        PARAMS;
        ngrid=HEATMAP_NGRID,
        ϕ0=ϕ0,
    )

    track_rows = []
    summary_rows = []

    for (solver_name, solver_algo) in OPTIM_SOLVERS
        rows, summary = run_direct_optim_track(solver_name, solver_algo, true_Gstar)
        append!(track_rows, rows)
        push!(summary_rows, summary)
        println(@sprintf(
            "[direct %s] status=%s iterations=%d evals=%d final_error=%.4e",
            solver_name,
            summary[3],
            summary[4],
            summary[5],
            summary[9],
        ))
    end

    rows, summary = run_surrogate_reference(true_Gstar)
    append!(track_rows, rows)
    push!(summary_rows, summary)
    println(@sprintf(
        "[surrogate CHS-OPS-BFGS] iterations=%d calls=%d final_error=%.4e",
        summary[4],
        summary[5],
        summary[9],
    ))

    track_path = joinpath(OUTDIR, "no_surrogate_optim_energy_track.csv")
    write_csv(
        track_path,
        ["method", "solver", "step", "evaluations", "phi_alpha", "phi_beta", "G", "energy_error"],
        track_rows,
    )
    write_csv(
        joinpath(OUTDIR, "no_surrogate_optim_energy_summary.csv"),
        ["method", "solver", "status", "iterations", "evaluations", "phi_alpha", "phi_beta", "G", "energy_error"],
        summary_rows,
    )

    plot_energy_convergence(track_path)

    println("Saved:")
    println("  ", track_path)
    println("  ", joinpath(OUTDIR, "no_surrogate_optim_energy_summary.csv"))
    println("  ", joinpath(OUTDIR, "no_surrogate_optim_heatmap_grid.csv"))
    println("  ", joinpath(OUTDIR, "no_surrogate_optim_energy_convergence.png"))
    println("  ", joinpath(OUTDIR, "no_surrogate_optim_energy_convergence.pdf"))
    println("  ", joinpath(OUTDIR, "no_surrogate_optim_energy_convergence.svg"))
end

main()
