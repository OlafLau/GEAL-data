using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

using CairoMakie
using CSV
using DataFrames

const OUTDIR = @__DIR__

const DIRECT_SOLVERS = ["BFGS", "LBFGS", "GradientDescent", "ConjugateGradient"]
const SURROGATE_SOLVER = "CHS-OPS-BFGS"

const PATH_COLORS = Dict(
    "BFGS" => RGBf(1.00, 0.64, 0.82),
    "LBFGS" => RGBf(1.00, 0.86, 0.28),
    "GradientDescent" => RGBf(1.00, 0.55, 0.32),
    "ConjugateGradient" => RGBf(0.76, 0.62, 1.00),
    SURROGATE_SOLVER => RGBf(1.00, 0.18, 0.86),
)

const MARKERS = Dict(
    "BFGS" => :circle,
    "LBFGS" => :diamond,
    "GradientDescent" => :utriangle,
    "ConjugateGradient" => :rect,
    SURROGATE_SOLVER => :pentagon,
)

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

function padded_limits(vals; pad_fraction=0.15, hard_min=0.0, hard_max=1.0, min_span=0.03)
    lo = minimum(vals)
    hi = maximum(vals)
    span = max(hi - lo, min_span)
    pad = pad_fraction * span
    return (max(hard_min, lo - pad), min(hard_max, hi + pad))
end

function limits_around(center, half_width; hard_min, hard_max)
    return (max(hard_min, center - half_width), min(hard_max, center + half_width))
end

function window_color_limits(df::DataFrame, xlims, ylims; qlo=0.0, qhi=1.0)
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
    lo = vals[lo_idx]
    hi = vals[hi_idx]
    span = hi - lo
    if !isfinite(span) || span < 1e-8
        center = (lo + hi) / 2
        return (center - 5e-7, center + 5e-7)
    end
    return (lo, hi)
end

function add_path_arrows!(ax, xs, ys; color, every=8, arrowsize=10, linewidth=1.4)
    length(xs) < 2 && return
    starts_x = Float64[]
    starts_y = Float64[]
    dirs_x = Float64[]
    dirs_y = Float64[]
    for i in 1:every:(length(xs) - 1)
        dx = xs[i + 1] - xs[i]
        dy = ys[i + 1] - ys[i]
        hypot(dx, dy) < 1e-12 && continue
        push!(starts_x, xs[i] + 0.55 * dx)
        push!(starts_y, ys[i] + 0.55 * dy)
        push!(dirs_x, 0.28 * dx)
        push!(dirs_y, 0.28 * dy)
    end
    isempty(starts_x) && return
    arrows!(
        ax,
        starts_x,
        starts_y,
        dirs_x,
        dirs_y;
        color=color,
        arrowsize=arrowsize,
        linewidth=linewidth,
        lengthscale=1.0,
    )
end

function path_offsets(xspan, yspan)
    return Dict(
        "BFGS" => (-0.004 * xspan, 0.003 * yspan),
        "LBFGS" => (0.004 * xspan, -0.003 * yspan),
        "GradientDescent" => (-0.004 * xspan, -0.003 * yspan),
        "ConjugateGradient" => (0.004 * xspan, 0.003 * yspan),
        SURROGATE_SOLVER => (0.0, 0.0),
    )
end

function draw_single_path!(ax, x, y, name; color, marker, offset=(0.0, 0.0), labels=true, scale=1.0)
    x_plot = x .+ offset[1]
    y_plot = y .+ offset[2]
    lines!(
        ax,
        x_plot,
        y_plot;
        color=(color, 0.96),
        linewidth=2.0 * scale,
        linestyle=:solid,
        label=labels ? name : nothing,
    )
    scatter!(
        ax,
        x_plot,
        y_plot;
        color=color,
        marker=marker,
        markersize=8.5 * scale,
        strokecolor=(:black, 0.55),
        strokewidth=0.55,
    )
    add_path_arrows!(ax, x_plot, y_plot; color=color, every=name == SURROGATE_SOLVER ? 1 : 6, arrowsize=10 * scale, linewidth=1.2 * scale)
end

function draw_paths!(ax, track_df, offsets; labels=true, scale=1.0)
    for solver in DIRECT_SOLVERS
        sdf = track_df[(track_df.method .== "direct_optim") .& (track_df.solver .== solver), :]
        sort!(sdf, :step)
        isempty(sdf) && continue
        draw_single_path!(
            ax,
            sdf.phi_alpha,
            sdf.phi_beta,
            solver;
            color=PATH_COLORS[solver],
            marker=MARKERS[solver],
            offset=offsets[solver],
            labels=labels,
            scale=scale,
        )
    end

    sdf = track_df[track_df.method .== "surrogate_CHS_OPS", :]
    sort!(sdf, :step)
    if !isempty(sdf)
        draw_single_path!(
            ax,
            sdf.phi_alpha,
            sdf.phi_beta,
            SURROGATE_SOLVER;
            color=PATH_COLORS[SURROGATE_SOLVER],
            marker=MARKERS[SURROGATE_SOLVER],
            offset=offsets[SURROGATE_SOLVER],
            labels=labels,
            scale=1.08 * scale,
        )
    end
end

function add_heatmap_panel!(fig, cell, xs, ys, z, heatmap_df, track_df, true_pa, true_pb, xlims, ylims; title="", show_legend=false, show_colorbar=true)
    clims = window_color_limits(heatmap_df, xlims, ylims; qlo=0.0, qhi=1.0)
    ax = Axis(
        fig[cell...],
        xlabel=L"\phi_A^\alpha",
        ylabel=L"\phi_A^\beta",
        title=title,
        xgridvisible=false,
        ygridvisible=false,
        xticklabelsize=15,
        yticklabelsize=15,
        xlabelsize=21,
        ylabelsize=21,
        titlesize=18,
    )
    hm = contourf!(ax, xs, ys, z; levels=range(clims[1], clims[2], length=28), colormap=:viridis)
    contour!(ax, xs, ys, z; levels=12, color=(:white, 0.26), linewidth=0.65)
    xlims!(ax, xlims...)
    ylims!(ax, ylims...)

    finite_track = track_df[isfinite.(track_df.phi_alpha) .& isfinite.(track_df.phi_beta), :]
    xspan = xlims[2] - xlims[1]
    yspan = ylims[2] - ylims[1]
    offsets = path_offsets(xspan, yspan)

    draw_paths!(ax, finite_track, offsets; labels=show_legend, scale=1.0)

    start_row = finite_track[(finite_track.method .== "direct_optim") .& (finite_track.solver .== "BFGS"), :][1, :]
    scatter!(ax, [start_row.phi_alpha], [start_row.phi_beta]; marker=:star4, color=:white, strokecolor=:black, strokewidth=1.2, markersize=16, label=show_legend ? "start" : nothing)
    scatter!(ax, [true_pa], [true_pb]; marker=:star5, color=RGBf(1.0, 0.95, 0.20), strokecolor=:black, strokewidth=1.2, markersize=17, label=show_legend ? "target" : nothing)

    if show_legend
        axislegend(ax; position=:rt, framevisible=true, labelsize=12, patchsize=(26, 14))
    end
    if show_colorbar
        Colorbar(fig[cell[1], cell[2] + 1], hm, label=L"G", ticklabelsize=13, labelsize=20)
    end
    return ax
end

function save_single_view(name, xs, ys, z, heatmap_df, track_df, true_pa, true_pb, xlims, ylims; title="", show_legend=false)
    fig = Figure(size=(900, 660), fontsize=18)
    add_heatmap_panel!(fig, (1, 1), xs, ys, z, heatmap_df, track_df, true_pa, true_pb, xlims, ylims; title=title, show_legend=show_legend, show_colorbar=true)
    for ext in ("svg", "pdf")
        save(joinpath(OUTDIR, "$(name).$(ext)"), fig)
    end
end

function save_combined_view(views, xs, ys, z, heatmap_df, track_df, true_pa, true_pb)
    fig = Figure(size=(1320, 1040), fontsize=16)
    positions = [(1, 1), (1, 3), (2, 1), (2, 3)]
    for (idx, view) in enumerate(views)
        add_heatmap_panel!(
            fig,
            positions[idx],
            xs,
            ys,
            z,
            heatmap_df,
            track_df,
            true_pa,
            true_pb,
            view.xlims,
            view.ylims;
            title=view.title,
            show_legend=idx == 1,
            show_colorbar=true,
        )
    end
    save(joinpath(OUTDIR, "no_surrogate_optim_heatmap_paths_2x2.pdf"), fig)
end

function main()
    metadata = load_metadata(joinpath(OUTDIR, "no_surrogate_optim_energy_metadata.csv"))
    true_pa = parse(Float64, metadata["true_phi_alpha"])
    true_pb = parse(Float64, metadata["true_phi_beta"])

    heatmap_df = CSV.read(joinpath(OUTDIR, "no_surrogate_optim_heatmap_grid.csv"), DataFrame)
    track_df = CSV.read(joinpath(OUTDIR, "no_surrogate_optim_energy_track.csv"), DataFrame)
    track_df = track_df[isfinite.(track_df.phi_alpha) .& isfinite.(track_df.phi_beta), :]

    xs, ys, z = heatmap_matrix(heatmap_df)
    xlims_focus = padded_limits(vcat(track_df.phi_alpha, [true_pa]); hard_min=minimum(xs), hard_max=maximum(xs))
    ylims_focus = padded_limits(vcat(track_df.phi_beta, [true_pb]); hard_min=minimum(ys), hard_max=maximum(ys))

    views = [
        (name="no_surrogate_optim_heatmap_paths_view1", title="", xlims=xlims_focus, ylims=ylims_focus),
        (name="no_surrogate_optim_heatmap_paths_view2", title="", xlims=limits_around(true_pa, 0.0035; hard_min=minimum(xs), hard_max=maximum(xs)), ylims=limits_around(true_pb, 0.0045; hard_min=minimum(ys), hard_max=maximum(ys))),
        (name="no_surrogate_optim_heatmap_paths_view3", title="", xlims=limits_around(true_pa, 0.0016; hard_min=minimum(xs), hard_max=maximum(xs)), ylims=limits_around(true_pb, 0.0021; hard_min=minimum(ys), hard_max=maximum(ys))),
        (name="no_surrogate_optim_heatmap_paths_view4", title="", xlims=limits_around(true_pa, 0.00075; hard_min=minimum(xs), hard_max=maximum(xs)), ylims=limits_around(true_pb, 0.0010; hard_min=minimum(ys), hard_max=maximum(ys))),
    ]

    for (idx, view) in enumerate(views)
        save_single_view(view.name, xs, ys, z, heatmap_df, track_df, true_pa, true_pb, view.xlims, view.ylims; title=view.title, show_legend=idx == 1)
    end
    save_combined_view(views, xs, ys, z, heatmap_df, track_df, true_pa, true_pb)

    println("Saved:")
    for view in views
        println("  ", joinpath(OUTDIR, "$(view.name).svg"))
        println("  ", joinpath(OUTDIR, "$(view.name).pdf"))
    end
    println("  ", joinpath(OUTDIR, "no_surrogate_optim_heatmap_paths_2x2.pdf"))
end

main()
