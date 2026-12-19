module Surrogates

using CubicHermiteSpline
import CubicHermiteSpline as CHS
using DelaunayTriangulation
using NaturalNeighbours
using Interpolations
using DataInterpolations
using Dierckx
import Surrogates as SciMLSurr

export chs_surrogate,
    natural_neighbor_surrogate,
    linear_surrogate,
    quadratic_surrogate,
    cubic_surrogate,
    dierckx_surrogate,
    kriging_surrogate,
    idw_surrogate,
    sciml_kriging_surrogate,
    sciml_gek_surrogate

import LinearAlgebra
import Statistics

function build_fd_gradients(f, is_1d::Bool; h=1e-5)
    if is_1d
        grad_x = qx -> (f(qx + h) - f(qx - h)) / (2.0 * h)
        return grad_x
    else
        grad_x = (qx, qy) -> (f(qx + h, qy) - f(qx - h, qy)) / (2.0 * h)
        grad_y = (qx, qy) -> (f(qx, qy + h) - f(qx, qy - h)) / (2.0 * h)
        return grad_x, grad_y
    end
end

is_1d_coords(coords) = coords isa AbstractVector || size(coords, 2) == 1

function _unpack_z_and_derivs(values)
    if values isa Tuple
        return values[1], values[2:end]
    else
        return values, ()
    end
end

# Fit Hermite data on a line or a triangulated composition domain.
function chs_surrogate(coords::AbstractVecOrMat, values, derivs...; grad::Bool=false)
    z, tuple_derivs = _unpack_z_and_derivs(values)
    actual_derivs = isempty(derivs) ? tuple_derivs : derivs

    is_1d = is_1d_coords(coords)

    if is_1d
        if isempty(actual_derivs)
            error("1D CHS requires dydx derivative vector.")
        end
        dydx = actual_derivs[1]
        x = vec(coords)
        spl = UnivariateCHSInterpolation(x, z, dydx)
        f = (qx) -> Float64(spl(qx))

        if grad
            df = (qx) -> Float64(spl(qx; grad=true))
            return f, df
        end
        return f
    else
        if length(actual_derivs) < 2
            error("2D CHS requires dzdx and dzdy derivative vectors.")
        end
        dzdx = actual_derivs[1]
        dzdy = actual_derivs[2]
        x = coords[:, 1]
        y = coords[:, 2]
        spl = BivariateCHSInterpolation(x, y, z, dzdx, dzdy)

        f = (qx, qy) -> Float64(spl(qx, qy))

        if grad
            grad_x = (qx, qy) -> Float64(CHS.grad(spl, qx, qy)[1])
            grad_y = (qx, qy) -> Float64(CHS.grad(spl, qx, qy)[2])
            return f, grad_x, grad_y
        end
        return f
    end
end

function natural_neighbor_surrogate(coords::AbstractVecOrMat, values; grad::Bool=false)
    values, _ = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)
    if is_1d
        return linear_surrogate(coords, values; grad=grad)
    end

    x = coords[:, 1]
    y = coords[:, 2]

    itp = NaturalNeighbours.interpolate(x, y, values; derivatives=true)

    f = (qx, qy) -> Float64(itp(qx, qy; method=NaturalNeighbours.Sibson(1)))

    if grad
        grads = build_fd_gradients(f, false)
        return (f, grads[1], grads[2])
    end
    return f
end

function linear_surrogate(coords::AbstractVecOrMat, values; grad::Bool=false)
    values, _ = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)

    if is_1d
        x_train = vec(coords)
        itp = linear_interpolation(x_train, values, extrapolation_bc=Line())
        f = qx -> Float64(itp(qx))
    else
        x = coords[:, 1]
        y = coords[:, 2]
        pts = hcat(x, y)'
        tri = triangulate(pts)
        itp = NaturalNeighbours.interpolate(tri, values)
        f = (qx, qy) -> Float64(itp(qx, qy; method=NaturalNeighbours.Triangle()))
    end

    if grad
        grads = build_fd_gradients(f, is_1d)
        return is_1d ? (f, grads) : (f, grads[1], grads[2])
    end
    return f
end

function _sort_and_unique_1d(x, z, derivs; tol=1e-12)
    p = sortperm(x)
    sx = x[p]
    sz = z[p]
    sderivs = tuple((d[p] for d in derivs)...)

    kp = trues(length(sx))
    for i in 2:length(sx)
        if sx[i] - sx[i-1] < tol
            kp[i] = false
        end
    end

    return sx[kp], sz[kp], tuple((d[kp] for d in sderivs)...)
end

function cubic_surrogate(coords::AbstractVecOrMat, values; grad::Bool=false)
    z, derivs = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)

    if is_1d
        x_train = vec(coords)
        x_final, z_final, _ = _sort_and_unique_1d(x_train, z, derivs)

        itp = DataInterpolations.CubicSpline(z_final, x_final,
            extrapolation_left=DataInterpolations.ExtrapolationType.Extension,
            extrapolation_right=DataInterpolations.ExtrapolationType.Extension)
        f = qx -> Float64(itp(qx))
    else
        return dierckx_surrogate(coords, values; grad=grad)
    end

    if grad
        grads = build_fd_gradients(f, is_1d)
        return is_1d ? (f, grads) : (f, grads[1], grads[2])
    end
    return f
end

function dierckx_surrogate(coords::AbstractVecOrMat, values; grad::Bool=false, s=1e-4)
    z, _ = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)

    if is_1d
        x = vec(coords)
        itp = Dierckx.Spline1D(x, z; k=3, s=s)
        f = qx -> Float64(Dierckx.evaluate(itp, qx))
    else
        x = coords[:, 1]
        y = coords[:, 2]
        n = length(x)
        itp = Dierckx.Spline2D(x, y, z; kx=3, ky=3, s=s)
        f = (qx, qy) -> Float64(Dierckx.evaluate(itp, qx, qy))
    end

    if grad
        grads = build_fd_gradients(f, is_1d)
        return is_1d ? (f, grads) : (f, grads[1], grads[2])
    end
    return f
end

function quadratic_surrogate(coords::AbstractVecOrMat, values; grad::Bool=false)
    z, derivs = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)

    if is_1d
        x_train = vec(coords)
        x_final, z_final, _ = _sort_and_unique_1d(x_train, z, derivs)
        itp = DataInterpolations.QuadraticSpline(z_final, x_final,
            extrapolation_left=DataInterpolations.ExtrapolationType.Extension,
            extrapolation_right=DataInterpolations.ExtrapolationType.Extension)
        f = qx -> Float64(itp(qx))
    else
        x = coords[:, 1]
        y = coords[:, 2]
        itp = Dierckx.Spline2D(x, y, z; kx=2, ky=2, s=0.05)
        f = (qx, qy) -> Float64(Dierckx.evaluate(itp, qx, qy))
    end

    if grad
        grads = build_fd_gradients(f, is_1d)
        return is_1d ? (f, grads) : (f, grads[1], grads[2])
    end
    return f
end

function kriging_surrogate(coords::AbstractVecOrMat, values; grad::Bool=false)
    values, _ = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)
    train_x = is_1d ? vec(coords) : coords[:, 1]
    train_y = is_1d ? zeros(length(train_x)) : coords[:, 2]

    n = length(values)
    sill = Statistics.var(values)
    range_val = 0.2
    vario_func = d -> sill * (1.0 - exp(-(d^2) / (range_val^2 * (4.0 / 7.0))))

    A = zeros(n + 1, n + 1)
    for i in 1:n
        for j in 1:n
            d = sqrt((train_x[i] - train_x[j])^2 + (train_y[i] - train_y[j])^2)
            A[i, j] = vario_func(d)
        end
        A[i, n+1] = 1.0
        A[n+1, i] = 1.0
    end
    A[n+1, n+1] = 0.0

    invA = LinearAlgebra.pinv(A)

    f = (args...) -> begin
        qx = args[1]
        qy = is_1d ? 0.0 : args[2]

        b = zeros(n + 1)
        for i in 1:n
            d = sqrt((train_x[i] - qx)^2 + (train_y[i] - qy)^2)
            b[i] = vario_func(d)
        end
        b[n+1] = 1.0

        w_and_mu = invA * b

        est = 0.0
        for i in 1:n
            est += w_and_mu[i] * values[i]
        end
        return Float64(est)
    end

    if grad
        grads = build_fd_gradients(f, is_1d)
        return is_1d ? (f, grads) : (f, grads[1], grads[2])
    end
    return f
end

function idw_surrogate(coords::AbstractVecOrMat, values; p=2, grad::Bool=false)
    values, _ = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)
    train_x = is_1d ? vec(coords) : coords[:, 1]
    train_y = is_1d ? zeros(length(train_x)) : coords[:, 2]
    n = length(values)

    f = (args...) -> begin
        qx = args[1]
        qy = is_1d ? 0.0 : args[2]

        num = 0.0
        den = 0.0
        for i in 1:n
            dist_sq = (train_x[i] - qx)^2 + (train_y[i] - qy)^2
            if dist_sq < 1e-20
                return Float64(values[i])
            end

            w = 1.0 / (dist_sq^(p / 2.0))
            num += w * values[i]
            den += w
        end
        return Float64(num / den)
    end

    if grad
        grads = build_fd_gradients(f, is_1d)
        return is_1d ? (f, grads) : (f, grads[1], grads[2])
    end
    return f
end

function sciml_kriging_surrogate(coords::AbstractVecOrMat, values; grad::Bool=false)
    values, _ = _unpack_z_and_derivs(values)
    is_1d = is_1d_coords(coords)

    if is_1d
        x = vec(coords)
        lb = minimum(x)
        ub = maximum(x)
        spl = SciMLSurr.Kriging(x, values, lb, ub)
        f = (qx) -> Float64(spl(qx))
    else
        xs = [Tuple(coords[i, :]) for i in 1:size(coords, 1)]
        lb = [minimum(coords[:, j]) for j in 1:size(coords, 2)]
        ub = [maximum(coords[:, j]) for j in 1:size(coords, 2)]
        spl = SciMLSurr.Kriging(xs, values, lb, ub)
        f = (qx, qy) -> Float64(spl([qx, qy]))
    end

    if grad
        grads = build_fd_gradients(f, is_1d)
        return is_1d ? (f, grads) : (f, grads[1], grads[2])
    end
    return f
end

function sciml_gek_surrogate(coords::AbstractVecOrMat, values, derivs...; grad::Bool=false)
    z, tuple_derivs = _unpack_z_and_derivs(values)
    actual_derivs = isempty(derivs) ? tuple_derivs : derivs
    is_1d = is_1d_coords(coords)

    if is_1d
        if isempty(actual_derivs)
            error("1D GEK requires dydx derivative vector.")
        end
        dydx = actual_derivs[1]
        x = vec(coords)
        lb = minimum(x)
        ub = maximum(x)

        y_gek = vcat(z, dydx)

        spl = SciMLSurr.GEK(x, y_gek, lb, ub)
        f = (qx) -> Float64(spl(qx))

        if grad
            df = build_fd_gradients(f, true)
            return f, df
        end
        return f
    else
        if length(actual_derivs) < 2
            error("2D GEK requires dzdx and dzdy derivative vectors.")
        end
        dzdx = actual_derivs[1]
        dzdy = actual_derivs[2]
        xs = [Tuple(coords[i, :]) for i in 1:size(coords, 1)]
        lb = [minimum(coords[:, j]) for j in 1:size(coords, 2)]
        ub = [maximum(coords[:, j]) for j in 1:size(coords, 2)]
        n = length(z)

        y_gek = Vector{Float64}(undef, 3 * n)
        y_gek[1:n] = z

        idx = n + 1
        for i in 1:n
            y_gek[idx] = dzdx[i]
            y_gek[idx+1] = dzdy[i]
            idx += 2
        end

        spl = SciMLSurr.GEK(xs, y_gek, lb, ub)
        f = (qx, qy) -> Float64(spl([qx, qy]))

        if grad
            grads = build_fd_gradients(f, false)
            return (f, grads[1], grads[2])
        end
        return f
    end
end

end # module
