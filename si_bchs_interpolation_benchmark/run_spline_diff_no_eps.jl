using Pkg
Pkg.activate("../../JuSurrogate")

using CSV
using DataFrames
using Plots
using LaTeXStrings

include("../../JuSurrogate/src/Surrogates.jl")
using .Surrogates

using Polymer
import Polymer
using Polyorder
import Polyorder as JP

modelin = (χN=15.0, fA=0.5, αA=0.2, αB=0.2)

function A_B_AB_system(; χN=15.0, fA=0.5, ϕA=0.2, αA=0.2, ϕB=0.2, αB=0.2)
    polymerAB = Component(diblock_chain(; fA=fA), 1.0, 1-ϕA-ϕB)
    polymerA = Component(homopolymer_chain(; label=:hA, segment=KuhnSegment(:A)), αA, ϕA)
    polymerB = Component(homopolymer_chain(; label=:hB, segment=KuhnSegment(:B)), αB, ϕB)
    return PolymerSystem([polymerA, polymerB, polymerAB],
                         Dict(Set([:A, :B])=>χN))
end

function bb_Fc(ϕA, ϕB)
    χN, fA, αA, αB = modelin
    system = A_B_AB_system(; χN=χN, fA=fA, ϕA=ϕA, αA=αA, ϕB=ϕB, αB=αB)
    return JP.F_DIS(system)
end

function chem_potential(ϕA, ϕB)
    χN, fA, αA, αB = modelin
    system = A_B_AB_system(; χN=χN, fA=fA, ϕA=ϕA, αA=αA, ϕB=ϕB, αB=αB)
    return JP.μ̃s_DIS(system)
end

df = CSV.read("sample_point_0.05.csv", DataFrame)

ϕA = Float64.(df.Phi_A)
ϕB = Float64.(df.Phi_B)
F  = Float64.(df.F)
μA = Float64.(df.Mu_A)
μB = Float64.(df.Mu_B)

coords = hcat(ϕA, ϕB)

F_chs, grad_chs_A, grad_chs_B = chs_surrogate(coords, F, μA, μB; grad=true)
F_nn, grad_nn_A, grad_nn_B = natural_neighbor_surrogate(coords, F; grad=true)
F_cubic, grad_cubic_A, grad_cubic_B = cubic_surrogate(coords, F; grad=true)
F_quadratic, grad_quad_A, grad_quad_B = quadratic_surrogate(coords, F; grad=true)
F_kriging, grad_krig_A, grad_krig_B = kriging_surrogate(coords, F; grad=true)
F_idw, grad_idw_A, grad_idw_B = idw_surrogate(coords, F; grad=true)

grad_gt_A = (qA, qB) -> chem_potential(qA, qB)[1]
grad_gt_B = (qA, qB) -> chem_potential(qA, qB)[2]

grad_dict = Dict(
    "Ground Truth"     => (grad_gt_A, grad_gt_B),
    "CHS"              => (grad_chs_A, grad_chs_B),
    "Natural Neighbor" => (grad_nn_A, grad_nn_B),
    "Cubic"            => (grad_cubic_A, grad_cubic_B),
    "Quadratic"        => (grad_quad_A, grad_quad_B),
    "Kriging"          => (grad_krig_A, grad_krig_B),
    "IDW"              => (grad_idw_A, grad_idw_B),
)
F_dict = Dict(
    "Ground Truth"     => bb_Fc,
    "CHS"              => F_chs,
    "Natural Neighbor" => F_nn,
    "Cubic"            => F_cubic,
    "Quadratic"        => F_quadratic,
    "Kriging"          => F_kriging,
    "IDW"              => F_idw,
)

num_tests = 200
ϕAB_fix = 0.18
test_ϕA = range(0.01, 1.0 - ϕAB_fix - 0.01, length=num_tests)
test_ϕB = (1.0 - ϕAB_fix) .- test_ϕA

gt_gA = F_dict["Ground Truth"]
true_μA = [gt_gA(test_ϕA[i], test_ϕB[i]) for i in 1:num_tests]

p_main = Plots.plot(
    title="Main Signal: free energy along ϕ_{AB} = 0.18",
    ylabel=L"F", xlabel=L"\phi_A",
    xlims=(minimum(test_ϕA), maximum(test_ϕA)),
    grid=true, legend=:top,
    titlefontsize=11, tickfontsize=8, framestyle=:box,
    margin=5Plots.mm
)
Plots.plot!(p_main, collect(test_ϕA), true_μA,
    color=:grey, lw=2, label="Ground Truth")

p_error = Plots.plot(
    title="Error Magnitude Spectrum (dB Scale, no +1e-12 floor)",
    ylabel="Relative Error (dB)", xlabel=L"\phi_A",
    xlims=(minimum(test_ϕA), maximum(test_ϕA)),
    grid=true, legend=:bottomright,
    titlefontsize=11, tickfontsize=8, framestyle=:box
)
Plots.hline!(p_error, [0], color=:red, lw=2, label="0 dB (100% Divergence)", ls=:dash)
Plots.hline!(p_error, [-40], color=:gray, lw=1, label="-40 dB (1% Error Limit)", alpha=0.9)

test_algorithms = ["CHS", "Natural Neighbor", "Cubic", "Quadratic", "Kriging", "IDW"]
algo_colors = [:blue, :orange, :green, :purple, :red, :cyan]

for (idx, algo) in enumerate(test_algorithms)
    F_model = F_dict[algo]
    pred_μA = [F_model(test_ϕA[i], test_ϕB[i]) for i in 1:num_tests]

    Plots.plot!(p_main, collect(test_ϕA), pred_μA,
        color=algo_colors[idx], lw=1.5, ls=:dashdot, label=algo)

    err_ratio = abs.(pred_μA .- true_μA) ./ (abs.(true_μA) .+ 1e-8)
    error_dB = 20 .* log10.(err_ratio)
    Plots.plot!(p_error, collect(test_ϕA), error_dB,
        color=algo_colors[idx], lw=1.5, label=algo)
end

benchmark_plot = Plots.plot(
    p_main, p_error,
    layout=grid(2, 1),
    size=(1100, 1100)
)

savefig(benchmark_plot, "spline_diff_benchmark_no_eps.png")
savefig(benchmark_plot, "spline_diff_benchmark_no_eps.pdf")
