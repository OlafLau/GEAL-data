module Predictors

using Roots
using Optim

export solve_gce_root, solve_ge_optim

# === 基础映射函数 (manuscript Eq.3-5) ===
"""μ → ϕ: 在区间 rng 内扫描代理化学势曲线，找到真实变号子区间后求精确根"""
function μ2ϕ(μ, mu_c, rng; npts=200)
    xs = range(rng[1], rng[2]; length=npts)
    fs = mu_c.(xs) .- μ
    for i in 1:length(fs)-1
        if fs[i] * fs[i+1] <= 0
            return find_zero(ϕ -> mu_c(ϕ) - μ, (xs[i], xs[i+1]))
        end
    end
    # 若扫描整个区间均无变号，说明当前代理的化学势不覆盖该 μ，无法求解
    error("μ2ϕ: 在区间 $(rng) 内未找到 mu_c(ϕ) = $μ 的根，当前代理模型不覆盖该化学势值")
end

"""ϕ → Fg: Legendre 变换 Fg = F(ϕ) - μ(ϕ)·ϕ"""
ϕ2Fg(ϕ, F_c, mu_c) = F_c(ϕ) - mu_c(ϕ) * ϕ

"""μ → Fg: 在指定相范围内完成 μ→ϕ→Fg 映射链"""
μ2Fg(μ, F_c, mu_c, rng) = ϕ2Fg(μ2ϕ(μ, mu_c, rng), F_c, mu_c)

"""
    phase_ranges(mu_c, search_range)
自动检测 μ(ϕ) 的 spinodal 极值点，划分 α/β 相搜索区间。
α 相: [ϕ_start, ϕ_spinodal_max]（μ(ϕ) 单调递增的左支）
β 相: [ϕ_spinodal_min, ϕ_end]（μ(ϕ) 单调递增的右支）
返回: (rng_α, rng_β, (μ_lo, μ_hi)) 或 nothing。
"""
function phase_ranges(mu_c, search_range)
    # 安全求值，跳过可能外推失败的点
    mus = [
        try
            mu_c(x)
        catch
            NaN
        end for x in search_range
    ]
    any(isnan, mus) && (mus = collect(skipmissing(replace(mus, NaN => missing))))
    length(mus) < 3 && return nothing
    dmu = diff(mus)
    # 局部极大: μ(ϕ) 从递增变递减 → α/unstable 分界
    i_max = findfirst(i -> dmu[i] >= 0 && dmu[i+1] < 0, 1:length(dmu)-1)
    # 局部极小: μ(ϕ) 从递减变递增 → unstable/β 分界
    i_min = findlast(i -> dmu[i] < 0 && dmu[i+1] >= 0, 1:length(dmu)-1)
    (i_max === nothing || i_min === nothing) && return nothing
    rng_α = (search_range[1], search_range[i_max+1])
    rng_β = (search_range[i_min+1], search_range[end])
    μ_lo = mus[i_min+1]   # μ(ϕ) 局部极小值
    μ_hi = mus[i_max+1]   # μ(ϕ) 局部极大值
    return rng_α, rng_β, (μ_lo, μ_hi)
end

# === GCE 求根法 ===

"""
    solve_gce_root(F_c, mu_c, search_range; method=Bisection())
单函数版本：同一自由能曲线（如 DIS-DIS 共存）。
自动检测 spinodal 分割 α/β 相区间，用 find_zero 单根搜索避免根分配歧义。
"""
function solve_gce_root(F_c, mu_c, search_range; method=Bisection())
    try
        res = phase_ranges(mu_c, search_range)
        res === nothing && return (NaN, NaN, NaN, NaN)
        rng_α, rng_β, (μ_lo, μ_hi) = res
        μ_hi <= μ_lo && return (NaN, NaN, NaN, NaN)

        # 在 ϕ 空间均匀采样 μ 值作为测试点
        idx = round.(Int, range(1, length(search_range), length=100))
        mus_sampled = [
            try
                mu_c(search_range[j])
            catch
                NaN
            end for j in idx
        ]
        m_tests = sort(filter(m -> !isnan(m) && μ_lo + 1e-8 < m < μ_hi - 1e-8, mus_sampled))
        isempty(m_tests) && return (NaN, NaN, NaN, NaN)

        # ΔFg(μ) = Fg_α(μ) - Fg_β(μ)，各相在各自区间内求根
        function delta_Fg(m)
            try
                return μ2Fg(m, F_c, mu_c, rng_α) - μ2Fg(m, F_c, mu_c, rng_β)
            catch
                return NaN
            end
        end

        dF_vals = [delta_Fg(mt) for mt in m_tests]

        # 寻找变号区间
        bracket = nothing
        for i in 1:length(dF_vals)-1
            if !isnan(dF_vals[i]) && !isnan(dF_vals[i+1]) && dF_vals[i] * dF_vals[i+1] <= 0
                bracket = (m_tests[i], m_tests[i+1])
                break
            end
        end
        bracket === nothing && return (NaN, NaN, NaN, NaN)

        mu_pred = find_zero(delta_Fg, bracket, method)
        pa_pred = μ2ϕ(mu_pred, mu_c, rng_α)
        pb_pred = μ2ϕ(mu_pred, mu_c, rng_β)
        Fg_pred = ϕ2Fg(pa_pred, F_c, mu_c)
        return (pa_pred, pb_pred, mu_pred, Fg_pred)
    catch
        return (NaN, NaN, NaN, NaN)
    end
end

"""
    solve_gce_root(F_ca, mu_ca, F_cb, mu_cb, search_range; method=Bisection())
双函数版本：两个独立的自由能表面（如有序相-无序相共存）。
各相有独立的自由能函数，分别在全域搜索。
"""
function solve_gce_root(F_ca, mu_ca, F_cb, mu_cb, ra, rb, mu_low, mu_up; method=Bisection())
    if mu_up <= mu_low || isnan(mu_low)
        return (NaN, NaN, NaN, NaN)
    end

    Fgdiff = m -> μ2Fg(m, F_ca, mu_ca, ra) - μ2Fg(m, F_cb, mu_cb, rb)

    v_low = Fgdiff(mu_low + 1e-12)
    v_up = Fgdiff(mu_up - 1e-12)
    if isnan(v_low) || isnan(v_up) || v_low * v_up > 0
        return (NaN, NaN, NaN, NaN)
    end

    mu_sol = find_zero(Fgdiff, (mu_low + 1e-12, mu_up - 1e-12), method; xatol=2 * eps())

    pa_sol = μ2ϕ(mu_sol, mu_ca, ra)
    pb_sol = μ2ϕ(mu_sol, mu_cb, rb)
    Fg_sol = ϕ2Fg(pa_sol, F_ca, mu_ca)

    return (pa_sol, pb_sol, mu_sol, Fg_sol)
end

# === GE 优化法 ===

"""
    solve_ge_optim(F_c, mu_c, search_range; initial_guess=nothing, method=BFGS())
使用 Gibbs 系综(GE)条件通过 Optim 极小化总自由能(Lever Rule)。
F_c: 代理模型返回的自由能函数
mu_c: 代理模型返回的偏导（化学势）函数
search_range: 提供域边界以设置约束（比如 range(0.01, 0.99, length=100)）
method: 指定内部优化算法，支持 BFGS() (默认), LBFGS(), GradientDescent(), ConjugateGradient() 等。
返回: (ϕ_α, ϕ_β, μ, Fg) 或在无解时返回 NaN 元组。
"""
function solve_ge_optim(F_c, mu_c, search_range; initial_guess=nothing, method=BFGS())
    return solve_ge_optim(F_c, mu_c, F_c, mu_c, search_range, search_range; initial_guess=initial_guess, method=method)
end

function solve_ge_optim(F_ca, mu_ca, F_cb, mu_cb, search_range_a, search_range_b; initial_guess=nothing, method=BFGS())
    if initial_guess === nothing
        pa0 = (search_range_a[1] + search_range_a[end]) / 2.0
        pb0 = (search_range_b[1] + search_range_b[end]) / 2.0
        initial_guess = [pa0, pb0]
    end

    ϕ_0 = (initial_guess[1] + initial_guess[2]) / 2.0

    lower = [search_range_a[1], search_range_b[1]]
    upper = [search_range_a[end], search_range_b[end]]

    function G(x)
        pa, pb = x[1], x[2]
        if pa >= ϕ_0 || pb <= ϕ_0 || pa >= pb
            return Inf
        end
        va = (pb - ϕ_0) / (pb - pa)
        vb = 1.0 - va
        return va * F_ca(pa) + vb * F_cb(pb)
    end

    function g!(G_grad, x)
        pa, pb = x[1], x[2]
        if pa >= ϕ_0 || pb <= ϕ_0 || pa >= pb
            G_grad[1] = 0.0
            G_grad[2] = 0.0
            return
        end
        va = (pb - ϕ_0) / (pb - pa)
        vb = 1.0 - va
        slope = (F_cb(pb) - F_ca(pa)) / (pb - pa)

        G_grad[1] = va * (mu_ca(pa) - slope)
        G_grad[2] = vb * (mu_cb(pb) - slope)
    end

    initial_guess[1] = clamp(initial_guess[1], lower[1] + 1e-5, ϕ_0 - 1e-5)
    initial_guess[2] = clamp(initial_guess[2], ϕ_0 + 1e-5, upper[2] - 1e-5)

    try
        res = optimize(G, g!, lower, upper, initial_guess, Fminbox(method), Optim.Options(g_abstol=1e-10))

        if Optim.converged(res)
            pa_pred, pb_pred = Optim.minimizer(res)
            mu_pred = (F_cb(pb_pred) - F_ca(pa_pred)) / (pb_pred - pa_pred)
            Fg_pred = F_ca(pa_pred) - mu_pred * pa_pred
            return (pa_pred, pb_pred, mu_pred, Fg_pred)
        end
    catch
    end

    return (NaN, NaN, NaN, NaN)
end

end # module
