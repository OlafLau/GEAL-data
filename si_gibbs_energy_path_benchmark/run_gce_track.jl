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
using Roots
using Printf

const PARAMS = (αA=1.0, αB=0.5, χN=5.0)
const OUTDIR = @__DIR__

const SOLVERS = [
    ("Bisection", Roots.Bisection()),
    ("Order1", Roots.Order1()),
    ("A42", Roots.A42()),
    ("Brent", Roots.Brent()),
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

function solve_gce_point(F_ca, mu_ca, F_cb, mu_cb, ϕ_evaluated_a, ϕ_evaluated_b; method)
    ra = (ϕ_evaluated_a[1] + 1e-5, ϕ_evaluated_a[end] - 1e-5)
    rb = (ϕ_evaluated_b[1] + 1e-5, ϕ_evaluated_b[end] - 1e-5)

    fine_a = range(ra[1], ra[2], length=200)
    fine_b = range(rb[1], rb[2], length=200)
    mus_a = mu_ca.(fine_a)
    mus_b = mu_cb.(fine_b)
    μ_low = max(minimum(mus_a), minimum(mus_b))
    μ_up = min(maximum(mus_a), maximum(mus_b))

    pa, pb, μ, Fg = solve_gce_root(
        F_ca,
        mu_ca,
        F_cb,
        mu_cb,
        ra,
        rb,
        μ_low,
        μ_up;
        method=method,
    )

    return pa, pb, μ, Fg, ra, rb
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

        pa, pb, μ, Fg, ra, rb = solve_gce_point(
            F_ca,
            mu_ca,
            F_cb,
            mu_cb,
            ϕ_evaluated_a,
            ϕ_evaluated_b;
            method=solver_algo,
        )

        search_a = range(ra[1], ra[2], length=100)
        search_b = range(rb[1], rb[2], length=100)
        ϕ0 = default_ge_phi0(search_a, search_b)
        G_surrogate = (isnan(pa) || isnan(pb)) ? NaN : gibbs_value(F_ca, F_cb, ϕ0, pa, pb)
        G_true = (isnan(pa) || isnan(pb)) ? NaN : gibbs_value(
            ϕ -> fh_free_energy(ϕ, params.αA, params.αB, params.χN),
            ϕ -> fh_free_energy(ϕ, params.αA, params.αB, params.χN),
            ϕ0,
            pa,
            pb,
        )

        status = (!isnan(pa) && !isnan(pb)) ? "converged" : "failed"
        push!(outer_rows, (
            solver_name,
            active_iter,
            status,
            pa,
            pb,
            μ,
            Fg,
            G_surrogate,
            G_true,
            cumulative_calls,
            length(ϕ_evaluated_a),
            length(ϕ_evaluated_b),
        ))

        println(@sprintf(
            "[%s] active_iter=%d status=%s pa=%.8f pb=%.8f Gtrue=%.12g calls=%d",
            solver_name,
            active_iter,
            status,
            pa,
            pb,
            G_true,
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
        ("predictor", "GCE"),
        ("gibbs_overall_phi0", heatmap_ϕ0),
        ("true_phi_alpha", true_pa),
        ("true_phi_beta", true_pb),
        ("true_mu", true_mu),
        ("true_Fg", true_Fg),
    ]
    write_csv(joinpath(OUTDIR, "fg_gce_track_metadata.csv"), ["key", "value"], metadata_rows)

    if !isfile(joinpath(OUTDIR, "fg_heatmap_grid.csv"))
        write_csv(
            joinpath(OUTDIR, "fg_heatmap_grid.csv"),
            ["phi_alpha", "phi_beta", "G"],
            true_gibbs_heatmap_rows(PARAMS; ϕ0=heatmap_ϕ0),
        )
    end

    all_outer_rows = []
    all_sample_rows = []
    for (solver_name, solver_algo) in SOLVERS
        outer_rows, sample_rows = run_solver_track(solver_name, solver_algo)
        append!(all_outer_rows, outer_rows)
        append!(all_sample_rows, sample_rows)
    end

    write_csv(
        joinpath(OUTDIR, "fg_gce_track_active_iterations.csv"),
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
        joinpath(OUTDIR, "fg_gce_track_samples.csv"),
        ["solver", "active_iter", "branch", "phi", "F", "mu", "additional_blackbox_calls"],
        all_sample_rows,
    )

    println("\nSaved:")
    println("  ", joinpath(OUTDIR, "fg_gce_track_metadata.csv"))
    println("  ", joinpath(OUTDIR, "fg_gce_track_active_iterations.csv"))
    println("  ", joinpath(OUTDIR, "fg_gce_track_samples.csv"))
end

main()
