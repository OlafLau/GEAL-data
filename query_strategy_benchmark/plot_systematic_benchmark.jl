# 绘图脚本：Sampling 策略系统性 Benchmark
# 读取 sampling_systematic_summary.csv，绘制 N̄_f vs Tolerance 曲线

using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))
using CSV, DataFrames, Plots

# 读取汇总数据
csv_file = joinpath(@__DIR__, "sampling_systematic_summary.csv")
df = CSV.read(csv_file, DataFrame)

strategies = unique(df.SamplingStrategy)

# 颜色定义
colors_map = Dict(
    "OPS" => :royalblue,
    "BS" => :crimson,
    "TS" => :darkorange,
    "QS" => :forestgreen,
    "RS" => :purple
)
markers_map = Dict(
    "OPS" => :circle,
    "BS" => :rect,
    "TS" => :star5,
    "QS" => :diamond,
    "RS" => :hexagon
)

# ====== 图1: N̄_f vs Tolerance ======
plt = plot(
    title="Sampling Strategy: Mean Blackbox Calls (α=0.5, χN=3.5~7.5)",
    xlabel="Convergence Threshold (Tolerance)",
    ylabel="N̄_f (Mean Blackbox Evaluations)",
    xscale=:log10,
    xflip=true,
    grid=true,
    gridalpha=0.3,
    legend=:topleft,
    size=(900, 600),
    dpi=300,
    margin=5Plots.mm,
    framestyle=:box
)

for strat in strategies
    sub = filter(row -> row.SamplingStrategy == strat, df)
    # 只绘制有收敛数据的点
    valid = filter(row -> !isnan(row.MeanNf), sub)
    isempty(valid) && continue

    col = get(colors_map, strat, :gray)
    mk = get(markers_map, strat, :circle)

    plot!(plt, valid.Tolerance, valid.MeanNf,
        label=strat,
        color=col,
        marker=mk,
        markersize=6,
        markerstrokewidth=0.5,
        linewidth=2.5)
end

output1 = joinpath(@__DIR__, "systematic_nf_vs_tol.png")
savefig(plt, output1)
println("[+] 图1已保存: $output1")

# ====== 图2: 收敛成功率 vs Tolerance ======
plt2 = plot(
    title="Convergence Rate by Sampling Strategy (α=0.5, χN=3.5~7.5)",
    xlabel="Convergence Threshold (Tolerance)",
    ylabel="Convergence Rate (%)",
    xscale=:log10,
    xflip=true,
    ylims=(0, 105),
    grid=true,
    gridalpha=0.3,
    legend=:bottomleft,
    size=(900, 600),
    dpi=300,
    margin=5Plots.mm,
    framestyle=:box
)

for strat in strategies
    sub = filter(row -> row.SamplingStrategy == strat, df)
    isempty(sub) && continue

    rate = sub.ConvergedCount ./ sub.TotalCount .* 100.0
    col = get(colors_map, strat, :gray)
    mk = get(markers_map, strat, :circle)

    plot!(plt2, sub.Tolerance, rate,
        label=strat,
        color=col,
        marker=mk,
        markersize=6,
        markerstrokewidth=0.5,
        linewidth=2.5)
end

output2 = joinpath(@__DIR__, "systematic_convergence_rate.png")
savefig(plt2, output2)
println("[+] 图2已保存: $output2")
