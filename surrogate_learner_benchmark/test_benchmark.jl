# Kriging 插值方法 Benchmark
# 对比 chs_surrogate、sciml_kriging_surrogate、sciml_gek_surrogate 的收敛性能
# 计算设置与 test_benchmark.jl 保持一致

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
using Roots
using Optim

params = (αA=1.0, αB=0.5, χN=5.0)

# 1. Ground Truth
true_pa, true_pb, _, _ = solve_gce_root(
    x -> fh_free_energy(x, params.αA, params.αB, params.χN),
    x -> fh_chemical_potential(x, params.αA, params.αB, params.χN),
    collect(range(1e-4, 1.0 - 1e-4, length=50000));
    method=Roots.Bisection()
)
println("==> Exact Ground Truth Binodals: pa=$true_pa, pb=$true_pb\n")

# 2. 初始打点
phi_initial = generate_initial_points_from_spinodal(params, buffer=1e-4)

# 3. 待测试的 Kriging 插值方法
interpolators = [
    ("chs_surrogate", chs_surrogate),
    ("sciml_kriging_surrogate", sciml_kriging_surrogate),
    ("sciml_gek_surrogate", sciml_gek_surrogate),
]

solvers = [
    ("Bisection",     :gce, Roots.Bisection()),
    # ("root(Order1)",  :gce, Roots.Order1()),
    # ("A42",           :gce, Roots.A42()),
    # ("Brent",         :gce, Roots.Brent()),
    # ("BFGS", :ge, Optim.BFGS()),
    # ("LBFGS",         :ge,  Optim.LBFGS()),
    # ("GradientDescent",  :ge, Optim.GradientDescent()),
    # ("ConjugateGradient", :ge, Optim.ConjugateGradient()),
]

csv_file = joinpath(@__DIR__, "kriging_benchmark.csv")
open(csv_file, "w") do io
    write(io, "Interpolator,Solver,PredictorType,Status,Iterations,FinalResidual,BlackboxCalls,Residuals\n")

    for (intp_name, intp_func) in interpolators
        for (solv_name, pred_type, solv_algo) in solvers
            println("Testing: Interpolator = [$intp_name], Solver = [$solv_name], Predictor = [$pred_type]")

            try
                (pa_pred, pb_pred), Fg_pred, hist = run_surrogate_loop(
                    params;
                    initial_ϕs=phi_initial,
                    predictor=pred_type,
                    sampling_strategy="OPS",
                    tol=1e-10,
                    max_iters=50,
                    ground_true=true,
                    verbose=false,
                    solver_algo=solv_algo,
                    surrogate_func=intp_func
                )

                res_array = sqrt.((hist["phi_a"] .- true_pa) .^ 2 .+ (hist["phi_b"] .- true_pb) .^ 2)
                iters = hist["iters"]
                final_res = isempty(res_array) ? NaN : res_array[end]
                status = "Success"

                calls_str = "\"" * string(hist["blackbox_calls"]) * "\""
                res_str = "\"" * string(res_array) * "\""

                write(io, "$intp_name,$solv_name,$pred_type,$status,$iters,$final_res,$calls_str,$res_str\n")
                println("  -- [Success] Iters: $iters, FinalResidual: $(round(final_res, sigdigits=4)), BB_Calls: $(hist["blackbox_calls"][end])")
            catch e
                println("  -- [Failed]: $(typeof(e))")
                write(io, "$intp_name,$solv_name,$pred_type,Failed,0,NaN,\"[]\",\"[]\"\n")
            end
        end
    end
end

println("\n[Complete] Kriging benchmark finished. Saved to: $csv_file")
