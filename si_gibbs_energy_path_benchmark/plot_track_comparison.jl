using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

using CSV
using DataFrames
using LaTeXStrings
using Plots

const OUTDIR = @__DIR__

function load_metadata(path)
    df = CSV.read(path, DataFrame)
    return Dict(String(row.key) => String(row.value) for row in eachrow(df))
end

function heatmap_matrix(df::DataFrame)
    xs = sort(unique(df.phi_alpha))
    ys = sort(unique(df.phi_beta))
    z = fill(NaN, length(xs), length(ys))

    x_index = Dict(x => i for (i, x) in enumerate(xs))
    y_index = Dict(y => i for (i, y) in enumerate(ys))

    for row in eachrow(df)
        z[x_index[row.phi_alpha], y_index[row.phi_beta]] = row.G
    end

    return xs, ys, z
end

function padded_limits(vals; pad_fraction=0.18, hard_min=0.0, hard_max=1.0, min_span=0.03)
    lo = minimum(vals)
    hi = maximum(vals)
    span = max(hi - lo, min_span)
    pad = pad_fraction * span
    return (max(hard_min, lo - pad), min(hard_max, hi + pad))
end

function window_color_limits(df::DataFrame, xlims, ylims; qlo=0.02, qhi=0.98)
    vals = df[
        (df.phi_alpha .>= xlims[1]) .&
        (df.phi_alpha .<= xlims[2]) .&
        (df.phi_beta .>= ylims[1]) .&
        (df.phi_beta .<= ylims[2]),
        :G,
    ]
    vals = collect(skipmissing(vals))
    vals = filter(isfinite, vals)
    isempty(vals) && return (minimum(df.G), maximum(df.G))
    sort!(vals)
    lo_idx = clamp(round(Int, qlo * (length(vals) - 1)) + 1, 1, length(vals))
    hi_idx = clamp(round(Int, qhi * (length(vals) - 1)) + 1, 1, length(vals))
    return (vals[lo_idx], vals[hi_idx])
end

function add_path_arrows!(plt, xs, ys; color, xspan, yspan, every=1)
    length(xs) < 2 && return plt
    for i in 1:every:(length(xs) - 1)
        dx = xs[i + 1] - xs[i]
        dy = ys[i + 1] - ys[i]
        ndx = dx / xspan
        ndy = dy / yspan
        nrm = hypot(ndx, ndy)
        nrm < 1e-10 && continue

        ux = ndx / nrm
        uy = ndy / nrm

        tipx = xs[i] + 0.72 * dx
        tipy = ys[i] + 0.72 * dy

        head_len = 0.014
        head_wid = 0.006
        backx = head_len * ux * xspan
        backy = head_len * uy * yspan
        perpx = -head_wid * uy * xspan
        perpy = head_wid * ux * yspan

        shape = Shape(
            [tipx, tipx - backx + perpx, tipx - backx - perpx],
            [tipy, tipy - backy + perpy, tipy - backy - perpy],
        )

        plot!(
            plt,
            shape;
            fillcolor=color,
            linecolor=:white,
            linewidth=0.35,
            alpha=0.86,
            label=false,
        )
    end
    return plt
end

function panel(
    heatmap_df::DataFrame,
    track_path::String,
    metadata_path::String,
    solver_order::Vector{String};
    show_ylabel=true,
)
    track_df = CSV.read(track_path, DataFrame)
    metadata = load_metadata(metadata_path)
    finite_track = track_df[isfinite.(track_df.phi_alpha) .& isfinite.(track_df.phi_beta), :]

    xs, ys, z = heatmap_matrix(heatmap_df)
    true_pa = parse(Float64, metadata["true_phi_alpha"])
    true_pb = parse(Float64, metadata["true_phi_beta"])

    xlims_focus = padded_limits(vcat(finite_track.phi_alpha, [true_pa]); hard_min=minimum(xs), hard_max=maximum(xs))
    ylims_focus = padded_limits(vcat(finite_track.phi_beta, [true_pb]); hard_min=minimum(ys), hard_max=maximum(ys))
    clims_focus = window_color_limits(heatmap_df, xlims_focus, ylims_focus; qlo=0.0, qhi=1.0)
    start_row = finite_track[finite_track.active_iter .== minimum(finite_track.active_iter), :][1, :]
    xspan_focus = xlims_focus[2] - xlims_focus[1]
    yspan_focus = ylims_focus[2] - ylims_focus[1]

    colors = Dict(
        solver_order[1] => "#ffa3d1",
        solver_order[2] => "#ffdb47",
        solver_order[3] => "#ff8c52",
        solver_order[4] => "#c29cff",
    )
    markers = Dict(
        solver_order[1] => :circle,
        solver_order[2] => :diamond,
        solver_order[3] => :utriangle,
        solver_order[4] => :rect,
    )
    linestyles = Dict(
        solver_order[1] => :solid,
        solver_order[2] => :solid,
        solver_order[3] => :solid,
        solver_order[4] => :solid,
    )
    visual_offsets = Dict(
        solver_order[1] => (-0.009 * xspan_focus, 0.006 * yspan_focus),
        solver_order[2] => (0.009 * xspan_focus, -0.006 * yspan_focus),
        solver_order[3] => (-0.009 * xspan_focus, -0.006 * yspan_focus),
        solver_order[4] => (0.009 * xspan_focus, 0.006 * yspan_focus),
    )

    fig = contourf(
        xs,
        ys,
        z';
        xlabel=L"\phi_A^\alpha",
        ylabel=show_ylabel ? L"\phi_A^\beta" : "",
        color=:viridis,
        colorbar_title=L"G",
        levels=range(clims_focus[1], clims_focus[2], length=18),
        clims=clims_focus,
        aspect_ratio=:auto,
        xlims=xlims_focus,
        ylims=ylims_focus,
        margin=5Plots.mm,
        bottom_margin=9Plots.mm,
        left_margin=7Plots.mm,
        right_margin=6Plots.mm,
    )

    contour!(
        fig,
        xs,
        ys,
        z';
        levels=8,
        color=:white,
        alpha=0.30,
        linewidth=0.45,
        label=false,
    )

    for solver in solver_order
        sdf = finite_track[finite_track.solver .== solver, :]
        sort!(sdf, :active_iter)
        isempty(sdf) && continue

        dx_vis, dy_vis = visual_offsets[solver]
        x_plot = sdf.phi_alpha .+ dx_vis
        y_plot = sdf.phi_beta .+ dy_vis

        plot!(
            fig,
            x_plot,
            y_plot;
            color=colors[solver],
            linestyle=linestyles[solver],
            linewidth=1.25,
            alpha=0.86,
            marker=markers[solver],
            markersize=3.1,
            markerstrokecolor=:white,
            markerstrokewidth=0.55,
            label=solver,
        )
        add_path_arrows!(
            fig,
            x_plot,
            y_plot;
            color=colors[solver],
            xspan=xspan_focus,
            yspan=yspan_focus,
        )
    end

    scatter!(
        fig,
        [start_row.phi_alpha],
        [start_row.phi_beta];
        marker=:star4,
        markersize=6.4,
        markercolor=:white,
        markerstrokecolor=:black,
        markerstrokewidth=0.9,
        label="start",
    )

    scatter!(
        fig,
        [true_pa],
        [true_pb];
        marker=:star5,
        markersize=7.0,
        markercolor=:gold,
        markerstrokecolor=:black,
        markerstrokewidth=0.9,
        label="target",
    )

    return fig
end

function main()
    heatmap_df = CSV.read(joinpath(OUTDIR, "fg_heatmap_grid.csv"), DataFrame)

    default(
        fontfamily="Computer Modern",
        framestyle=:box,
        grid=false,
        tickfontsize=7,
        guidefontsize=13,
        legendfontsize=5,
        dpi=300,
    )

    optim_panel = panel(
        heatmap_df,
        joinpath(OUTDIR, "fg_track_active_iterations.csv"),
        joinpath(OUTDIR, "fg_track_metadata.csv"),
        ["BFGS", "LBFGS", "GradientDescent", "ConjugateGradient"];
        show_ylabel=true,
    )

    gce_panel = panel(
        heatmap_df,
        joinpath(OUTDIR, "fg_gce_track_active_iterations.csv"),
        joinpath(OUTDIR, "fg_gce_track_metadata.csv"),
        ["Bisection", "Order1", "A42", "Brent"];
        show_ylabel=true,
    )

    fig = plot(
        optim_panel,
        gce_panel;
        layout=(1, 2),
        size=(1180, 500),
        margin=5Plots.mm,
        bottom_margin=10Plots.mm,
    )

    for ext in ("png", "pdf", "svg")
        savefig(fig, joinpath(OUTDIR, "fg_track_comparison.$ext"))
    end
    for ext in ("pdf", "svg")
        savefig(optim_panel, joinpath(OUTDIR, "fg_track_comparison_optim_panel.$ext"))
        savefig(gce_panel, joinpath(OUTDIR, "fg_track_comparison_gce_panel.$ext"))
    end

    println("Saved:")
    println("  ", joinpath(OUTDIR, "fg_track_comparison.png"))
    println("  ", joinpath(OUTDIR, "fg_track_comparison.pdf"))
    println("  ", joinpath(OUTDIR, "fg_track_comparison.svg"))
    println("  ", joinpath(OUTDIR, "fg_track_comparison_optim_panel.pdf"))
    println("  ", joinpath(OUTDIR, "fg_track_comparison_optim_panel.svg"))
    println("  ", joinpath(OUTDIR, "fg_track_comparison_gce_panel.pdf"))
    println("  ", joinpath(OUTDIR, "fg_track_comparison_gce_panel.svg"))
end

main()
