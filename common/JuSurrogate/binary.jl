for source in ("Surrogates", "Predictors", "Sampling", "Blackboxs", "Frameworks")
    include(joinpath("src", source * ".jl"))
end
using .Blackboxs, .Frameworks
using Roots

params = (αA=1.0, αB=0.5, χN=5.0)
initial = generate_initial_points_from_spinodal(params, buffer=1e-4)
compositions, Fg, history = run_surrogate_loop(
    params; initial_ϕs=initial, predictor=:gce, solver_algo=Roots.Bisection(),
    sampling_strategy="OPS", tol=1e-10, ground_true=true, verbose=false
)
println("Coexistence compositions = ", compositions)
