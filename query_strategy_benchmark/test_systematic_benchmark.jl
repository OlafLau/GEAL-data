# Sampling 策略系统性 Benchmark
# 对每个精度等级 (tol = 1e-4 ~ 1e-10)，扫描 χN = 3.5:0.5:7.5，
# 统计各采样策略达到该精度所需的平均黑盒评估次数 N̄_f。
# 固定：CHS 插值 + BFGS(GE) 求解器，αA=1.0, αB=0.5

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

# ====== 参数设置 ======
αA = 1.0
αB = 0.5
chiN_range = 3.5:0.5:7.5
tol_levels = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10]
sampling_strategies = ["OPS", "BS", "TS", "QS", "RS"]

# 固定的插值与求解器
intp_func = chs_surrogate
solv_algo = Optim.BFGS()
pred_type = :ge
max_iters = 50

# ====== 输出 CSV ======
csv_detail = joinpath(@__DIR__, "sampling_systematic_detail.csv")
csv_summary = joinpath(@__DIR__, "sampling_systematic_summary.csv")

# --- 明细表：每个 (strategy, tol, χN) 组合一行 ---
open(csv_detail, "w") do io
    write(io, "SamplingStrategy,Tolerance,ChiN,Status,Iterations,FinalResidual,TotalBlackboxCalls\n")

    for strat in sampling_strategies
        for tol in tol_levels
            for χN in chiN_range
                params = (αA=αA, αB=αB, χN=χN)
                phi_initial = generate_initial_points_from_spinodal(params, buffer=1e-4)

                label = "[$strat] tol=$(tol) χN=$(χN)"
                print("Testing: $label ... ")

                try
                    (pa_pred, pb_pred), Fg_pred, hist = run_surrogate_loop(
                        params;
                        initial_ϕs=phi_initial,
                        predictor=pred_type,
                        sampling_strategy=strat,
                        tol=tol,
                        max_iters=max_iters,
                        ground_true=true,
                        verbose=false,
                        solver_algo=solv_algo,
                        surrogate_func=intp_func
                    )

                    # 计算真值参照
                    true_pa, true_pb, _, _ = solve_gce_root(
                        x -> fh_free_energy(x, αA, αB, χN),
                        x -> fh_chemical_potential(x, αA, αB, χN),
                        collect(range(1e-4, 1.0 - 1e-4, length=50000));
                        method=Roots.Bisection()
                    )
                    final_res = sqrt((pa_pred - true_pa)^2 + (pb_pred - true_pb)^2)
                    iters = hist["iters"]
                    total_calls = isempty(hist["blackbox_calls"]) ? 0 : hist["blackbox_calls"][end]

                    status = final_res <= tol ? "Converged" : "MaxIter"
                    write(io, "$strat,$tol,$χN,$status,$iters,$final_res,$total_calls\n")
                    println("$status (Nf=$total_calls, res=$(round(final_res, sigdigits=3)))")
                catch e
                    write(io, "$strat,$tol,$χN,Failed,0,NaN,0\n")
                    println("Failed: ", typeof(e))
                end
            end
        end
    end
end
println("\n[完成] 明细数据已保存: $csv_detail")

# --- 汇总表：对每个 (strategy, tol) 计算 N̄_f ---
using CSV, DataFrames

df = CSV.read(csv_detail, DataFrame)

open(csv_summary, "w") do io
    write(io, "SamplingStrategy,Tolerance,MeanNf,StdNf,ConvergedCount,TotalCount\n")

    for strat in sampling_strategies
        for tol in tol_levels
            subset = filter(row -> row.SamplingStrategy == strat && row.Tolerance == tol, df)
            converged = filter(row -> row.Status == "Converged", subset)

            total_count = nrow(subset)
            conv_count = nrow(converged)

            if conv_count > 0
                nf_values = converged.TotalBlackboxCalls
                mean_nf = sum(nf_values) / length(nf_values)
                std_nf = conv_count > 1 ? sqrt(sum((nf_values .- mean_nf) .^ 2) / (conv_count - 1)) : 0.0
            else
                mean_nf = NaN
                std_nf = NaN
            end

            write(io, "$strat,$tol,$mean_nf,$std_nf,$conv_count,$total_count\n")
        end
    end
end
println("[完成] 汇总数据已保存: $csv_summary")
