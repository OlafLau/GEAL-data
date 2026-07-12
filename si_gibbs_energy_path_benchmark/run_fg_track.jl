using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

include("../../src/Surrogates.jl")
include("../../src/Predictors.jl")
include("../../src/Sampling.jl")
include("../../src/Blackboxs.jl")

using .Surrogates
using .Predictors
using .Sampling
using .Blackboxs
using Optim
using Roots
using Printf

const PARAMS = (αA=1.0, αB=0.5, χN=5.0)
const OUTDIR = @__DIR__
const SEARCH_GRID = collect(range(1e-4, 1.0 - 1e-4, length=1000))

const SOLVERS = [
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

function solve_ge_point(F_ca, mu_ca, F_cb, mu_cb, search_range_a, search_range_b;
    method=Optim.BFGS(),
    initial_guess=nothing,
)
    if initial_guess === nothing
        pa0 = (search_range_a[1] + search_range_a[end]) / 2.0
        pb0 = (search_range_b[1] + search_range_b[end]) / 2.0
        initial_guess = [pa0, pb0]
    else
        initial_guess = copy(initial_guess)
    end

    ϕ0 = (initial_guess[1] + initial_guess[2]) / 2.0
    lower = [search_range_a[1], search_range_b[1]]
    upper = [search_range_a[end], search_range_b[end]]

    function G(x)
        return gibbs_value(F_ca, F_cb, ϕ0, x[1], x[2])
    end

    function g!(G_grad, x)
        pa, pb = x[1], x[2]
        if pa >= ϕ0 || pb <= ϕ0 || pa >= pb
            G_grad[1] = 0.0
            G_grad[2] = 0.0
            return
        end
        va = (pb - ϕ0) / (pb - pa)
        vb = 1.0 - va
        slope = (F_cb(pb) - F_ca(pa)) / (pb - pa)
        G_grad[1] = va * (mu_ca(pa) - slope)
        G_grad[2] = vb * (mu_cb(pb) - slope)
    end

    initial_guess[1] = clamp(initial_guess[1], lower[1] + 1e-5, ϕ0 - 1e-5)
    initial_guess[2] = clamp(initial_guess[2], ϕ0 + 1e-5, upper[2] - 1e-5)

    try
        res = optimize(
            G,
            g!,
            lower,
            upper,
            initial_guess,
            Fminbox(method),
            Optim.Options(g_abstol=1e-10),
        )

        if Optim.converged(res)
            pa_pred, pb_pred = Optim.minimizer(res)
            mu_pred = (F_cb(pb_pred) - F_ca(pa_pred)) / (pb_pred - pa_pred)
            Fg_pred = F_ca(pa_pred) - mu_pred * pa_pred
            G_pred = gibbs_value(F_ca, F_cb, ϕ0, pa_pred, pb_pred)
            return (Float64(pa_pred), Float64(pb_pred), Float64(mu_pred), Float64(Fg_pred), Float64(G_pred), true)
        end
        return (NaN, NaN, NaN, NaN, NaN, false)
    catch err
        @warn "GE optimization failed" method err
        return (NaN, NaN, NaN, NaN, NaN, false)
    end
end

function true_gibbs_heatmap_rows(params; ngrid=300, ϕ0)
    rows = []
    for pa in range(1e-4, ϕ0 - 1e-4, length=ngrid)
        for pb in range(ϕ0 + 1e-4, 1.0 - 1e-4, length=ngrid)
            pa >= pb && continue
            G = gibbs_value(
                ϕ -> fh_free_energy(ϕ, params.αA, params.αB, params.χN),
                ϕ -> fh_free_energy(ϕ, params.αA, params.αB, params.χN),
                ϕ0,
                pa,
                pb,
            )
            push!(rows, (pa, pb, G))
        end
    end
    return rows
end

function run_solver_track(solver_name, solver_algo;
    params=PARAMS,
    max_active_iters=20,
    tol=1e-8,
)
    initial_ϕs = generate_initial_points_from_spinodal(params; buffer=1e-4)
    ϕ_evaluated_a = Float64[]
    ϕ_evaluated_b = Float64[]
    Fc_evaluated_a = Float64[]
    Fc_evaluated_b = Float64[]
    mu_evaluated_a = Float64[]
    mu_evaluated_b = Float64[]

    ϕ_next_a = collect(initial_ϕs[1])
    ϕ_next_b = collect(initial_ϕs[2])
    last_pa, last_pb = NaN, NaN
    cumulative_calls = 0

    outer_rows = []
    sample_rows = []

    for active_iter in 1:max_active_iters
        new_a = copy(ϕ_next_a)
        new_b = copy(ϕ_next_b)

        if !isempty(new_a)
            Fc_new, mu_new, _ = evaluate_fh_blackbox(new_a, params)
            append!(ϕ_evaluated_a, new_a)
            append!(Fc_evaluated_a, Fc_new)
            append!(mu_evaluated_a, mu_new)
            active_iter > 1 && (cumulative_calls += length(new_a))
            for (ϕ, F, μ) in zip(new_a, Fc_new, mu_new)
                push!(sample_rows, (solver_name, active_iter, "alpha", ϕ, F, μ, cumulative_calls))
            end
        end

        if !isempty(new_b)
            Fc_new, mu_new, _ = evaluate_fh_blackbox(new_b, params)
            append!(ϕ_evaluated_b, new_b)
            append!(Fc_evaluated_b, Fc_new)
            append!(mu_evaluated_b, mu_new)
            active_iter > 1 && (cumulative_calls += length(new_b))
            for (ϕ, F, μ) in zip(new_b, Fc_new, mu_new)
                push!(sample_rows, (solver_name, active_iter, "beta", ϕ, F, μ, cumulative_calls))
            end
        end

        perm_a = sortperm(ϕ_evaluated_a)
        ϕ_evaluated_a = ϕ_evaluated_a[perm_a]
        Fc_evaluated_a = Fc_evaluated_a[perm_a]
        mu_evaluated_a = mu_evaluated_a[perm_a]

        perm_b = sortperm(ϕ_evaluated_b)
        ϕ_evaluated_b = ϕ_evaluated_b[perm_b]
        Fc_evaluated_b = Fc_evaluated_b[perm_b]
        mu_evaluated_b = mu_evaluated_b[perm_b]

        F_ca, mu_ca = chs_surrogate(ϕ_evaluated_a, (Fc_evaluated_a, mu_evaluated_a); grad=true)
        F_cb, mu_cb = chs_surrogate(ϕ_evaluated_b, (Fc_evaluated_b, mu_evaluated_b); grad=true)

        search_a = range(ϕ_evaluated_a[1] + 1e-5, ϕ_evaluated_a[end] - 1e-5, length=100)
        search_b = range(ϕ_evaluated_b[1] + 1e-5, ϕ_evaluated_b[end] - 1e-5, length=100)

        pa, pb, μ, Fg, Gmin, converged = solve_ge_point(
            F_ca, mu_ca, F_cb, mu_cb, search_a, search_b;
            method=solver_algo,
        )
        ϕ0 = default_ge_phi0(search_a, search_b)
        G_true = (isnan(pa) || isnan(pb)) ? NaN : gibbs_value(
            ϕ -> fh_free_energy(ϕ, params.αA, params.αB, params.χN),
            ϕ -> fh_free_energy(ϕ, params.αA, params.αB, params.χN),
            ϕ0,
            pa,
            pb,
        )

        push!(outer_rows, (
            solver_name,
            active_iter,
            converged ? "converged" : "not_converged",
            pa,
            pb,
            μ,
            Fg,
            Gmin,
            G_true,
            cumulative_calls,
            length(ϕ_evaluated_a),
            length(ϕ_evaluated_b),
        ))

        println(@sprintf(
            "[%s] active_iter=%d status=%s pa=%.8f pb=%.8f G=%.12g calls=%d",
            solver_name,
            active_iter,
            converged ? "ok" : "fail",
            pa,
            pb,
            Gmin,
            cumulative_calls,
        ))

        if !isnan(pa) && !isnan(pb) && !isnan(last_pa) && !isnan(last_pb)
            abs(pa - last_pa) < tol && abs(pb - last_pb) < tol && break
        end
        last_pa, last_pb = pa, pb

        ϕ_next_a = sample_next_points([pa], ϕ_evaluated_a; strategy="OPS")
        ϕ_next_b = sample_next_points([pb], ϕ_evaluated_b; strategy="OPS")
    end

    return outer_rows, sample_rows
end

function main()
    initial_ϕs = generate_initial_points_from_spinodal(PARAMS; buffer=1e-4)
    heatmap_search_a = range(initial_ϕs[1][1] + 1e-5, initial_ϕs[1][end] - 1e-5, length=100)
    heatmap_search_b = range(initial_ϕs[2][1] + 1e-5, initial_ϕs[2][end] - 1e-5, length=100)
    heatmap_ϕ0 = default_ge_phi0(heatmap_search_a, heatmap_search_b)

    true_pa, true_pb, true_mu, true_Fg = solve_gce_root(
        x -> fh_free_energy(x, PARAMS.αA, PARAMS.αB, PARAMS.χN),
        x -> fh_chemical_potential(x, PARAMS.αA, PARAMS.αB, PARAMS.χN),
        collect(range(1e-4, 1.0 - 1e-4, length=50000));
        method=Roots.Bisection(),
    )

    metadata_rows = [
        ("alpha_A", PARAMS.αA),
        ("alpha_B", PARAMS.αB),
        ("chiN", PARAMS.χN),
        ("surrogate", "CHS"),
        ("sampling", "OPS"),
        ("gibbs_overall_phi0", heatmap_ϕ0),
        ("true_phi_alpha", true_pa),
        ("true_phi_beta", true_pb),
        ("true_mu", true_mu),
        ("true_Fg", true_Fg),
    ]
    write_csv(joinpath(OUTDIR, "fg_track_metadata.csv"), ["key", "value"], metadata_rows)
    write_csv(
        joinpath(OUTDIR, "fg_heatmap_grid.csv"),
        ["phi_alpha", "phi_beta", "G"],
        true_gibbs_heatmap_rows(PARAMS; ϕ0=heatmap_ϕ0),
    )

    all_outer_rows = []
    all_sample_rows = []

    for (solver_name, solver_algo) in SOLVERS
        outer_rows, sample_rows = run_solver_track(solver_name, solver_algo)
        append!(all_outer_rows, outer_rows)
        append!(all_sample_rows, sample_rows)
    end

    write_csv(
        joinpath(OUTDIR, "fg_track_active_iterations.csv"),
        [
            "solver",
            "active_iter",
            "status",
            "phi_alpha",
            "phi_beta",
            "mu",
            "Fg",
            "G_surrogate",
            "G_true",
            "additional_blackbox_calls",
            "n_alpha_labels",
            "n_beta_labels",
        ],
        all_outer_rows,
    )

    write_csv(
        joinpath(OUTDIR, "fg_track_samples.csv"),
        ["solver", "active_iter", "branch", "phi", "F", "mu", "additional_blackbox_calls"],
        all_sample_rows,
    )

    println("\nSaved:")
    println("  ", joinpath(OUTDIR, "fg_track_metadata.csv"))
    println("  ", joinpath(OUTDIR, "fg_heatmap_grid.csv"))
    println("  ", joinpath(OUTDIR, "fg_track_active_iterations.csv"))
    println("  ", joinpath(OUTDIR, "fg_track_samples.csv"))
end

main()
