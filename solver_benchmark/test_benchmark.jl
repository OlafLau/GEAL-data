# 设置环境变量或从宿主获取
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

# 1. 精准解析的 Ground Truth 作为误差参照点
true_pa, true_pb, _, _ = solve_gce_root(
    x -> fh_free_energy(x, params.αA, params.αB, params.χN),
    x -> fh_chemical_potential(x, params.αA, params.αB, params.χN),
    collect(range(1e-4, 1.0 - 1e-4, length=50000));
    method=Roots.Bisection()
)
println("==> Exact Ground Truth Binodals: pa=$true_pa, pb=$true_pb\n")

# 2. 在黑盒及框架运行前，智能生成打点位置 (利用最新编写的 Spinodal 边界点法)
phi_initial = generate_initial_points_from_spinodal(params, buffer=1e-4)

# 3. 待考察的插值方法
interpolators = [
    # ("linear_surrogate", linear_surrogate),
    # ("cubic_surrogate", cubic_surrogate),
    # ("quadratic_surrogate", quadratic_surrogate),
    # ("kriging_surrogate", kriging_surrogate),
    # ("idw_surrogate", idw_surrogate),
    ("chs_surrogate", chs_surrogate),
    # ("natural_neighbor_surrogate", natural_neighbor_surrogate),
    # ("Scipy_Linear_Surrogate", scipy_linear_surrogate),
    # ("Scipy_Cubic_Surrogate", scipy_cubic_surrogate),
    # ("Scipy_Kriging_Surrogate", scipy_kriging_surrogate),
    # ("Scipy_IDW_Surrogate", scipy_idw_surrogate),
    # ("Scipy_NatNeigh_Surrogate", scipy_natural_neighbor_surrogate)
]

# 4. 待考察的求解算法与求解途径
solvers = [
    ("Bisection", :gce, Roots.Bisection()),
    ("root(Order1)", :gce, Roots.Order1()),
    ("A42", :gce, Roots.A42()),
    ("Brent", :gce, Roots.Brent()),
    ("BFGS", :ge, Optim.BFGS()),
    ("LBFGS", :ge, Optim.LBFGS()),
    ("GradientDescent", :ge, Optim.GradientDescent()),
    ("ConjugateGradient", :ge, Optim.ConjugateGradient())
]

csv_file = joinpath(@__DIR__, "solver_benchmark.csv")
open(csv_file, "w") do io
    write(io, "Solver,PredictorType,Interpolator,Status,Iterations,FinalResidual,BlackboxCalls,Residuals\n")

    for (intp_name, intp_func) in interpolators
        for (solv_name, pred_type, solv_algo) in solvers
            println("Testing: Solver = [$solv_name], Predictor = [$(pred_type)], Interpolator = [$intp_name]")

            try
                (pa_pred, pb_pred), Fg_pred, hist = run_surrogate_loop(
                    params;
                    initial_ϕs=phi_initial,
                    predictor=pred_type,
                    sampling_strategy="QS",
                    # sampling_strategy="OPS",
                    tol=1e-8,
                    max_iters=20,
                    ground_true=true,
                    verbose=false,
                    solver_algo=solv_algo,
                    surrogate_func=intp_func
                )

                # 提取历史的真实真理残差序列 (取消 log10 映射，直接保存真实绝对大小)
                # use norm2 to define residual
                res_array = sqrt.((hist["phi_a"] .- true_pa) .^ 2 .+ (hist["phi_b"] .- true_pb) .^ 2)

                # 使用引号转义序列里的逗号，避免破坏 CSV
                calls_str = "\"" * string(hist["blackbox_calls"]) * "\""
                res_str = "\"" * string(res_array) * "\""
                status = "Success"
                iters = hist["iters"]
                final_res = isempty(res_array) ? NaN : res_array[end]

                write(io, "$solv_name,$pred_type,$intp_name,$status,$iters,$final_res,$calls_str,$res_str\n")
                println("  -- [Success] Iters: $iters, FinalResidual: $(round(final_res, sigdigits=4)), BB_Calls: $(hist["blackbox_calls"][end])")
            catch e
                println("  -- [Failed]: ", typeof(e))
                status = "Failed"
                write(io, "$solv_name,$pred_type,$intp_name,$status,0,NaN,\"[]\",\"[]\"\n")
            end
        end
    end
end

println("\n[Complete] All algorithm tests finished. Benchmark saved to: ", csv_file)
