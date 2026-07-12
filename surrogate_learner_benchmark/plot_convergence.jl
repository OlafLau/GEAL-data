using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))
using CSV, DataFrames, Plots

# 读取数据
csv_file = joinpath(@__DIR__, "spline_benchmark.csv")
df = CSV.read(csv_file, DataFrame)

# 定义预设的标记和线型
markers = [:circle, :rect, :star5, :diamond, :hexagon, :utriangle, :dtriangle, :pentagon]
linestyles = [:solid, :dash, :dot, :dashdot]
colors = [:royalblue, :crimson, :darkorange, :forestgreen, :purple, :teal]

# 配置高质量的图像画布（legend 在框内右上角）
plt = plot(title="Surrogate Convergence Benchmark (χN=5.0)",
    xlabel="Cumulative Blackbox Calls",
    ylabel="Residual (L2 Error to True Binodal)",
    yscale=:log10,
    grid=true,
    gridalpha=0.4,
    legend=:bottomright,   # 框内右上角
    size=(900, 600),
    dpi=300,
    margin=5Plots.mm,
    framestyle=:box)

# 解析类似 "[1, 2, 3]" 的字符串为数组
function parse_string_array(s)
    clean_s = replace(s, r"[\[\]]" => "")
    isempty(strip(clean_s)) && return Float64[]
    return parse.(Float64, split(clean_s, ","))
end

valid_count = 0
for i in 1:nrow(df)
    global valid_count
    name = df[i, :Interpolator]
    status = df[i, :Status]

    if status != "Success"
        println("[-] Skip: [$name] (Status: $status)")
        continue
    end

    calls = parse_string_array(df[i, :BlackboxCalls])
    res = parse_string_array(df[i, :Residuals])

    if isempty(calls) || isempty(res)
        println("[-] Skip: [$name] (Empty data)")
        continue
    end

    # CSV 中保存的是原始残差（L2 norm），直接绘制，过滤 NaN/0
    mask = .!isnan.(res) .& (res .> 0)
    calls_f = calls[mask]
    res_f = res[mask]

    isempty(res_f) && continue

    mk = markers[(valid_count%length(markers))+1]
    ls = linestyles[(valid_count%length(linestyles))+1]
    col = colors[(valid_count%length(colors))+1]

    plot!(plt, calls_f, res_f,
        label=name,
        marker=mk,
        markersize=5,
        markerstrokewidth=0.5,
        linestyle=ls,
        linewidth=2.5,
        color=col)

    valid_count += 1
    println("[+] Plotted: [$name] ($(length(res_f)) points)")
end

# 保存增强版图表
output_path = joinpath(@__DIR__, "convergence_plot.png")
savefig(plt, output_path)
println("[+] Benchmark Plot successfully generated with $valid_count algorithms!")
println("    Saved to: $output_path")
