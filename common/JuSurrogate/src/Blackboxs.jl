module Blackboxs

using Roots
using PhaseDiagram

export evaluate_fh_blackbox, fh_free_energy, fh_chemical_potential, fh_spinodals
export evaluate_scft_blackbox, scft_free_energy
export generate_initial_points_from_spinodal

"""
    fh_free_energy(ϕA, αA, αB, χN)

计算二组分(1D) Flory-Huggins 模型的单位体积正则混合自由能 Fc。
为了防止数值溢出，对边界浓度做极小量截断保护。
"""
function fh_free_energy(ϕA::Real, αA::Real, αB::Real, χN::Real)
    # 限制 ϕA 的范围，避免 log(0) 带来的 Inf/NaN
    pA = clamp(ϕA, 1e-15, 1.0 - 1e-15)
    pB = 1.0 - pA
    return (pA * log(pA)) / αA + (pB * log(pB)) / αB + χN * pA * pB
end

"""
    fh_chemical_potential(ϕA, αA, αB, χN)

计算二组分(1D) Flory-Huggins 模型的有效交换化学势 μ (即 ∂Fc/∂ϕA)。
"""
function fh_chemical_potential(ϕA::Real, αA::Real, αB::Real, χN::Real)
    pA = clamp(ϕA, 1e-15, 1.0 - 1e-15)
    pB = 1.0 - pA
    return (1.0 + log(pA)) / αA - (1.0 + log(pB)) / αB + χN * (1.0 - 2.0 * pA)
end

"""
    fh_spinodals(αA, αB, χN)

计算二组分(1D) Flory-Huggins 模型的两个 Spinodal 拐点（正则自由能二阶导数为 0 的点）。
如果体系不存在相分离（即二阶导数恒大于0），则返回空数组。
"""
function fh_spinodals(αA::Real, αB::Real, χN::Real)
    # F_c 的二阶导数公式: 1/(αA * ϕA) + 1/(αB * (1-ϕA)) - 2χN = 0
    d2F(p) = 1.0 / (αA * p) + 1.0 / (αB * (1.0 - p)) - 2.0 * χN

    # 极小值保护搜索
    rts = find_zeros(d2F, 1e-6, 1.0 - 1e-6)
    return rts
end

"""
    generate_initial_points_from_spinodal(params; buffer=1e-4)

利用 F-H 模型解析的 Spinodal จุด来自动生成异相共存（稀相与浓相）的初始探测点。
- 稀相初始点：`[buffer, (buffer + min_s)/2, min_s]`
- 浓相初始点：`[max_s, (max_s + 1 - buffer)/2, 1 - buffer]`

由于在 `0` 和 `1` 处出现对数奇点，框架采用 `buffer=1e-4` 等极小量来回避。
返回：`Tuple(phi_initial_a, phi_initial_b)`
"""
function generate_initial_points_from_spinodal(params; buffer=1e-4)
    rts = fh_spinodals(params.αA, params.αB, params.χN)
    
    if isempty(rts) || length(rts) < 2
        @warn "未在当前参数下找到两个 Spinodal 点（可能处于单相区或发生错误），退回默认网格。"
        return ([buffer, 0.1, 0.2], [0.8, 0.9, 1.0 - buffer])
    end
    
    min_s = minimum(rts)
    max_s = maximum(rts)
    
    # 稀相和浓相的 4 点等间隔打点：
    phi_initial_a = collect(range(buffer, min_s, length=4))
    phi_initial_b = collect(range(max_s, 1.0 - buffer, length=4))
    
    return (phi_initial_a, phi_initial_b)
end

"""
    evaluate_fh_blackbox(ϕ_points, params)

替代真实 SCFT 等昂贵计算的 Black-box 评估模块（以解析的二组分 F-H 理论作为仿真黑盒）。

输入:
- `ϕ_points`: 经过 Sampling 策略后给出的全新的体积配比坐标组（1D Array）。
- `params`: 物理参数，形如具有 αA, αB, χN 等属性的结构体或命名的 Tuple。

输出:
- `Fc_vals`: 当前离散散点处计算得到的正则自由能 F_c 数组。
- `mu_vals`: 当前区域的化学势偏导 μ 数组。
- `Fg_vals`: 根据 F_g = F_c - μ * ϕ 计算出的巨正则自由能 F_g 数组。
"""

function evaluate_fh_blackbox(ϕ_points::AbstractVector{<:Real}, params)
    N = length(ϕ_points)
    Fc_vals = zeros(N)
    mu_vals = zeros(N)
    Fg_vals = zeros(N)

    αA = params.αA
    αB = params.αB
    χN = params.χN

    for i in 1:N
        ϕ = ϕ_points[i]
        fc = fh_free_energy(ϕ, αA, αB, χN)
        mu = fh_chemical_potential(ϕ, αA, αB, χN)
        fg = fc - mu * ϕ

        Fc_vals[i] = fc
        mu_vals[i] = mu
        Fg_vals[i] = fg
    end

    return Fc_vals, mu_vals, Fg_vals
end


"""
    scft_free_energy(ϕ, model, ϕc=ϕControlParameter(1), phase=DISPhase)

计算 SCFT 模型在指定体积配比 ϕ 处的自由能 F 和化学势 μ。
- `model`: 封装了 SCFT 引擎的 PolyorderModel 实例。
- `ϕc`: PhaseDiagram 中的浓度控制参数对象（如 `ϕControlParameter(1)`）。
- `phase`: 计算的相结构（默认为 `DISPhase` 无序相）。

返回 (F, μ) 的组合元组。
"""
function scft_free_energy(ϕ::Real, model, ϕc=PhaseDiagram.ϕControlParameter(1), phase=PhaseDiagram.DISPhase)
    F, μs = PhaseDiagram.free_energy(ϕ, ϕc, phase, model)
    return F, μs[1]
end

"""
    evaluate_scft_blackbox(ϕ_points, params)

使用真实的 SCFT (基于 PhaseDiagram / Polyorder) 评估一系列采样点的体积散点值。
输入：
- `ϕ_points`: 需要被评估的体积配比 ϕ 网络
- `params`: 一个 NamedTuple 或 Struct，需要包含 `model` (PolyorderModel)。可选提供 `ϕc` 控制器和 `phase` (默认 DISPhase)。

输出保持和 fh_blackbox 一致:
- `Fc_vals`: 散点正规自由能 F
- `mu_vals`: 对应点的化学势偏导 μ
- `Fg_vals`: 巨正则 Fg
"""
function evaluate_scft_blackbox(ϕ_points::AbstractVector{<:Real}, params)
    N = length(ϕ_points)
    Fc_vals = zeros(N)
    mu_vals = zeros(N)
    Fg_vals = zeros(N)

    model = params.model
    ϕc = hasproperty(params, :ϕc) ? params.ϕc : PhaseDiagram.ϕControlParameter(1)
    phase = hasproperty(params, :phase) ? params.phase : PhaseDiagram.DISPhase

    for i in 1:N
        ϕ = ϕ_points[i]

        # 1. 联合调用 SCFT 计算自由能和化学势
        fc, mu = scft_free_energy(ϕ, model, ϕc, phase)

        # 2. 计算巨正则系综自由能 F_g
        fg = fc - mu * ϕ

        Fc_vals[i] = fc
        mu_vals[i] = mu
        Fg_vals[i] = fg
    end

    return Fc_vals, mu_vals, Fg_vals
end

end # module
