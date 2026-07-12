module Frameworks

export run_surrogate_loop

using ..Surrogates
using ..Predictors
using ..Sampling
using ..Blackboxs

"""
    run_surrogate_loop(params; kwargs...)

完整的代理模型加速自洽场（或黑箱）相图寻根循环框架。

## 参数
- `params`: 黑箱函数（如 F-H 解析模型或真实 SCFT）所需的参数（例如 (αA=1.0, αB=0.5, χN=5.0)）

## 关键字参数 (kwargs)
- `initial_ϕs`: 初始打点位置（默认为 [0.001, 0.999] 或者均匀粗网格）
- `max_iters`: 最大迭代次数（默认 50）
- `tol`: 两次迭代组分间距的收敛判断容差（默认 1e-6）
- `surrogate_func`: 代理模型生成器，接受 (coords, values; grad=true)，默认为 `chs_surrogate`
- `predictor`: 求解器选择，支持 `:gce` (全域求根) 和 `:ge` (全局极小化)，默认为 `:ge`
- `sampling_strategy`: 采样策略，支持 `"OPS"`, `"BS"`, `"TS"`, `"QS"`, `"RS"`，默认为 `"OPS"`
- `search_range`: Predictor 工作的连续搜索域（默认 range(1e-4, 1.0 - 1e-4, length=1000)）
- `verbose`: 是否打印每步迭代信息（默认 true）

## 返回值
- `(ϕ_pred, Fg_pred, history)`
  - `ϕ_pred`: 最终收敛的 (ϕ_α, ϕ_β) 元组
  - `Fg_pred`: 最终环境的巨正则自由能 Fg
  - `history`: 字典，保存了迭代过程的指标 `history["phi_a"]` 等。
"""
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

    # ===== 黑盒提取逻辑（统一视为独立的两套体系进行处理） =====
    bb_a = blackbox_func isa Tuple ? blackbox_func[1] : blackbox_func
    bb_b = blackbox_func isa Tuple ? blackbox_func[2] : blackbox_func

    # 历史档案：保存已经被 Blackbox 评估过的真实已知点 (ϕ_i -> Fc, mu)
    ϕ_evaluated_a = Float64[]
    Fc_evaluated_a = Float64[]
    mu_evaluated_a = Float64[]

    ϕ_evaluated_b = Float64[]
    Fc_evaluated_b = Float64[]
    mu_evaluated_b = Float64[]

    # 追踪预测轨迹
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

    # 上一轮的预测点（用于测试收敛状态）
    last_pa, last_pb = NaN, NaN
    pa_pred, pb_pred = NaN, NaN
    mu_pred, Fg_pred = NaN, NaN

    cumulative_calls = 0

    true_pa_gt, true_pb_gt = NaN, NaN
    if ground_true
        if blackbox_func == evaluate_fh_blackbox
            # 如果启用了绝对真理解收敛，且为 F-H 模型，提前使用密集网格解出真正的 F-H 解析解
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

    # 第一波：对用户给定的 initial_ϕs 进行真实的黑盒计算初始化
    initial_a = initial_ϕs isa Tuple ? collect(initial_ϕs[1]) : copy(initial_ϕs)
    initial_b = initial_ϕs isa Tuple ? collect(initial_ϕs[2]) : copy(initial_ϕs)
    ϕ_next_a = copy(initial_a)
    ϕ_next_b = copy(initial_b)

    for iter in 1:max_iters
        # 1. 评估 (Black-Box)
        # 将刚刚生成的打点请求发送给真实评估器
        # 将刚刚生成的打点请求发送给真实评估器 (根据指令已彻底取消距离筛选拦截)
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

        # 2. 拟合 (Surrogate)
        # 拟合双重 Surrogate 模型代理
        F_ca_surr, mu_ca_surr = surrogate_func(ϕ_evaluated_a, (Fc_evaluated_a, mu_evaluated_a); grad=true)
        F_cb_surr, mu_cb_surr = surrogate_func(ϕ_evaluated_b, (Fc_evaluated_b, mu_evaluated_b); grad=true)

        # 3. 求解 (Prediction)
        ra = (ϕ_evaluated_a[1] + 1e-5, ϕ_evaluated_a[end] - 1e-5)
        rb = (ϕ_evaluated_b[1] + 1e-5, ϕ_evaluated_b[end] - 1e-5)
        # μ 搜索窗口必须来自代理模型自身的梯度范围，而非物理黑盒值
        # （自然样条等无导数约束的代理，边界斜率与物理值不符，不能用 mu_evaluated 定义范围）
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

        # 记录踪迹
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
                println("Iter $iter: Predictor failed to find two phases (Single Phase or NaN generated).")
            else
                println("Iter $iter: Predicted ϕ_α=$(round(pa_pred, digits=6)), ϕ_β=$(round(pb_pred, digits=6)), μ=$mu_pred")
            end
        end

        # 4. 判断收敛判定 (Convergence Check)
        if !isnan(pa_pred) && !isnan(pb_pred)
            if ground_true && !isnan(true_pa_gt) && !isnan(true_pb_gt)
                # 使用当前预测结果与权威真理的 2-范数残差作为收敛条件
                res_norm = sqrt((pa_pred - true_pa_gt)^2 + (pb_pred - true_pb_gt)^2)
                if res_norm < tol
                    if verbose
                        println("Converged at iteration $(iter) with GT residual $(round(res_norm, sigdigits=4))")
                    end
                    break
                end
            elseif !isnan(last_pa) && !isnan(last_pb)
                # 默认模式：使用两次迭代之间的漂移作为收敛条件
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

        # 5. 生成新样本点 (Sampling)
        # 统一按照异相模式处理：分别为 α 和 β 的预测点在各自的局部档案附近独立的生成下一轮请求点
        ϕ_next_a = sample_next_points([pa_pred], ϕ_evaluated_a, strategy=sampling_strategy)
        ϕ_next_b = sample_next_points([pb_pred], ϕ_evaluated_b, strategy=sampling_strategy)
        if verbose
            println(" -> Sampling logic asks Phase A bb: $ϕ_next_a, Phase B bb: $ϕ_next_b")
        end
    end

    return (pa_pred, pb_pred), Fg_pred, history
end

end # module
