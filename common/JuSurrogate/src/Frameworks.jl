module Frameworks

export run_surrogate_loop

using ..Surrogates
using ..Predictors
using ..Sampling
using ..Blackboxs

# Query the oracle, fit the surrogate, solve for coexistence and select the next samples.
function run_surrogate_loop(params;
    initial_ϕs=[0.01, 0.5, 0.99],
    max_iters=50,
    tol=1e-6,
    surrogate_func=chs_surrogate,
    predictor=:ge,
    sampling_strategy="OPS",
    search_range=collect(range(1e-4, 1.0 - 1e-4, length=1000)),
    verbose=true,
    ground_true=false,
    ground_true_solver_algo=nothing,
    solver_algo=nothing,
    blackbox_func=evaluate_fh_blackbox)

    bb_a = blackbox_func isa Tuple ? blackbox_func[1] : blackbox_func
    bb_b = blackbox_func isa Tuple ? blackbox_func[2] : blackbox_func

    ϕ_evaluated_a = Float64[]
    Fc_evaluated_a = Float64[]
    mu_evaluated_a = Float64[]

    ϕ_evaluated_b = Float64[]
    Fc_evaluated_b = Float64[]
    mu_evaluated_b = Float64[]

    history = Dict{String,Any}(
        "phi_a" => Float64[],
        "phi_b" => Float64[],
        "mu" => Float64[],
        "iters" => 0,
        "blackbox_calls" => Int[],
        "new_phi_evals" => Vector{Float64}[],
        "new_Fc_evals" => Vector{Float64}[],
        "new_mu_evals" => Vector{Float64}[]
    )

    last_pa, last_pb = NaN, NaN
    pa_pred, pb_pred = NaN, NaN
    mu_pred, Fg_pred = NaN, NaN

    cumulative_calls = 0

    true_pa_gt, true_pb_gt = NaN, NaN
    if ground_true
        if blackbox_func == evaluate_fh_blackbox
            true_solver_kwargs = ground_true_solver_algo === nothing ? NamedTuple() : (method=ground_true_solver_algo,)
            true_pa_gt, true_pb_gt, _, _ = solve_gce_root(
                x -> fh_free_energy(x, params.αA, params.αB, params.χN),
                x -> fh_chemical_potential(x, params.αA, params.αB, params.χN),
                collect(range(1e-4, 1.0 - 1e-4, length=50000));
                true_solver_kwargs...
            )
        else
            @warn "Ground truth dense root finding currently only analytically supports single F-H model. Disabling ground_true mode."
            ground_true = false
        end
    end

    initial_a = initial_ϕs isa Tuple ? collect(initial_ϕs[1]) : copy(initial_ϕs)
    initial_b = initial_ϕs isa Tuple ? collect(initial_ϕs[2]) : copy(initial_ϕs)
    ϕ_next_a = copy(initial_a)
    ϕ_next_b = copy(initial_b)

    for iter in 1:max_iters
        new_ϕ_to_eval_a = copy(ϕ_next_a)
        new_ϕ_to_eval_b = copy(ϕ_next_b)

        iter_new_phi = Float64[]
        iter_new_Fc = Float64[]
        iter_new_mu = Float64[]

        if !isempty(new_ϕ_to_eval_a)
            Fc_new_a, mu_new_a, _ = bb_a(new_ϕ_to_eval_a, params)
            append!(ϕ_evaluated_a, new_ϕ_to_eval_a)
            append!(Fc_evaluated_a, Fc_new_a)
            append!(mu_evaluated_a, mu_new_a)
            if iter > 1
                cumulative_calls += length(new_ϕ_to_eval_a)
                append!(iter_new_phi, new_ϕ_to_eval_a)
                append!(iter_new_Fc, Fc_new_a)
                append!(iter_new_mu, mu_new_a)
            end
        end

        if !isempty(new_ϕ_to_eval_b)
            Fc_new_b, mu_new_b, _ = bb_b(new_ϕ_to_eval_b, params)
            append!(ϕ_evaluated_b, new_ϕ_to_eval_b)
            append!(Fc_evaluated_b, Fc_new_b)
            append!(mu_evaluated_b, mu_new_b)
            if iter > 1
                cumulative_calls += length(new_ϕ_to_eval_b)
                append!(iter_new_phi, new_ϕ_to_eval_b)
                append!(iter_new_Fc, Fc_new_b)
                append!(iter_new_mu, mu_new_b)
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

        F_ca_surr, mu_ca_surr = surrogate_func(ϕ_evaluated_a, (Fc_evaluated_a, mu_evaluated_a); grad=true)
        F_cb_surr, mu_cb_surr = surrogate_func(ϕ_evaluated_b, (Fc_evaluated_b, mu_evaluated_b); grad=true)

        ra = (ϕ_evaluated_a[1] + 1e-5, ϕ_evaluated_a[end] - 1e-5)
        rb = (ϕ_evaluated_b[1] + 1e-5, ϕ_evaluated_b[end] - 1e-5)
        fine_a = range(ra[1], ra[2], length=200)
        fine_b = range(rb[1], rb[2], length=200)
        mus_a_surr = mu_ca_surr.(fine_a)
        mus_b_surr = mu_cb_surr.(fine_b)
        μ_low = max(minimum(mus_a_surr), minimum(mus_b_surr))
        μ_up  = min(maximum(mus_a_surr), maximum(mus_b_surr))

        if predictor == :gce
            if solver_algo !== nothing
                pa_pred, pb_pred, mu_pred, Fg_pred = solve_gce_root(F_ca_surr, mu_ca_surr, F_cb_surr, mu_cb_surr, ra, rb, μ_low, μ_up; method=solver_algo)
            else
                pa_pred, pb_pred, mu_pred, Fg_pred = solve_gce_root(F_ca_surr, mu_ca_surr, F_cb_surr, mu_cb_surr, ra, rb, μ_low, μ_up)
            end
        elseif predictor == :ge
            search_a = range(ϕ_evaluated_a[1] + 1e-5, ϕ_evaluated_a[end] - 1e-5, length=100)
            search_b = range(ϕ_evaluated_b[1] + 1e-5, ϕ_evaluated_b[end] - 1e-5, length=100)
            if solver_algo !== nothing
                pa_pred, pb_pred, mu_pred, Fg_pred = solve_ge_optim(F_ca_surr, mu_ca_surr, F_cb_surr, mu_cb_surr, search_a, search_b; method=solver_algo)
            else
                pa_pred, pb_pred, mu_pred, Fg_pred = solve_ge_optim(F_ca_surr, mu_ca_surr, F_cb_surr, mu_cb_surr, search_a, search_b)
            end
        else
            error("Unknown predictor: $predictor. Use :gce or :ge")
        end

        push!(history["phi_a"], pa_pred)
        push!(history["phi_b"], pb_pred)
        push!(history["mu"], mu_pred)
        push!(history["blackbox_calls"], cumulative_calls)
        push!(history["new_phi_evals"], iter_new_phi)
        push!(history["new_Fc_evals"], iter_new_Fc)
        push!(history["new_mu_evals"], iter_new_mu)
        history["iters"] = iter

        if verbose
            if isnan(pa_pred)
                println("Iter $iter: No coexistence prediction.")
            else
                println("Iter $iter: Predicted ϕ_α=$(round(pa_pred, digits=6)), ϕ_β=$(round(pb_pred, digits=6)), μ=$mu_pred")
            end
        end

        if !isnan(pa_pred) && !isnan(pb_pred)
            if ground_true && !isnan(true_pa_gt) && !isnan(true_pb_gt)
                res_norm = sqrt((pa_pred - true_pa_gt)^2 + (pb_pred - true_pb_gt)^2)
                if res_norm < tol
                    if verbose
                        println("Converged at iteration $(iter) with GT residual $(round(res_norm, sigdigits=4))")
                    end
                    break
                end
            elseif !isnan(last_pa) && !isnan(last_pb)
                if abs(pa_pred - last_pa) < tol && abs(pb_pred - last_pb) < tol
                    if verbose
                        println("Converged at iteration $(iter)!")
                    end
                    break
                end
            end
        end

        last_pa = pa_pred
        last_pb = pb_pred

        ϕ_next_a = sample_next_points([pa_pred], ϕ_evaluated_a, strategy=sampling_strategy)
        ϕ_next_b = sample_next_points([pb_pred], ϕ_evaluated_b, strategy=sampling_strategy)
        if verbose
            println(" -> Sampling logic asks Phase A bb: $ϕ_next_a, Phase B bb: $ϕ_next_b")
        end
    end

    return (pa_pred, pb_pred), Fg_pred, history
end

end # module
