const SYMMETRY_MAX_RELATIVE_PROJECTION = 1e-3
const SYMMETRY_MAX_RELATIVE_IMAGINARY = 1e-3

function _symmetry_group(phase::Symbol)
    phase == :GYR && return (dimension=3, number=230)
    phase == :Sigma && return (dimension=3, number=136)
    phase == :HEX && return (dimension=2, number=17)
    phase == :LAM && return (dimension=1, number=2)
    throw(ArgumentError("unsupported symmetry phase $phase"))
end

function _check_grid_symmetry(lattice, dims::Tuple)
    scale = Diagonal(Float64.(collect(dims)))
    for op in JP.operations(JP.spacegroup(lattice))
        rotation, shift = JP.rotation(op), JP.translation(op)
        size(rotation) == (length(dims), length(dims)) || throw(ArgumentError("space-group/grid dimension mismatch"))
        matrix, translation = scale * rotation * inv(scale), scale * shift
        maximum(abs.(matrix .- round.(matrix))) < 1e-10 &&
            maximum(abs.(translation .- round.(translation))) < 1e-10 ||
            throw(ArgumentError("grid $dims is not compatible with every operation of the explicit space group"))
    end
    return true
end

_field_mean(data) = sum(data)/length(data)

function _project_array_copy(data, stars)
    projected = copy(data)
    for star in stars
        average = sum(data[id...] for id in star)/length(star)
        for id in star
            projected[id...] = average
        end
    end
    return projected
end

function _relative_projection_loss(data, stars)
    centered = data .- _field_mean(data)
    denominator = norm(centered)
    denominator <= eps(Float64)*max(norm(data),1) && return 0.0
    return norm(centered-_project_array_copy(centered,stars))/denominator
end

function _translation_context(data)
    dims = size(data)
    frequencies = [reshape(FFTW.fftfreq(dims[d])*dims[d],ntuple(a->a==d ? dims[d] : 1,ndims(data)))
                   for d in 1:ndims(data)]
    return (coefficients=FFTW.fft(data), frequencies=frequencies)
end

function _translated_copy(context, shift)
    phase = zeros(Float64,size(context.coefficients))
    for axis in eachindex(shift)
        phase .+= context.frequencies[axis] .* shift[axis]
    end
    transformed = FFTW.ifft(context.coefficients .* exp.(-2π*im.*phase))
    moved = real(transformed)
    imaginary = norm(imag(transformed))/max(norm(moved),eps(Float64))
    return moved,imaginary
end

function _fit_symmetry_origin(contrast, stars; divisions::Int=4, iterations::Int=500)
    all(isfinite,contrast) || throw(ArgumentError("nonfinite source contrast"))
    context = _translation_context(contrast)
    native = _relative_projection_loss(contrast,stars)
    native <= 1e-8 && return (shift=zeros(ndims(contrast)),native_loss=native,
        aligned_loss=native,optimizer_converged=true,function_calls=0,origin_fitted=false)
    objective = shift -> _relative_projection_loss(first(_translated_copy(context,shift)),stars)
    offsets = ntuple(_->collect(0:divisions-1)./divisions,ndims(contrast))
    coarse = vec([(score=objective(collect(shift)),shift=collect(shift)) for shift in Iterators.product(offsets...)])
    sort!(coarse;by=item->item.score)
    best_shift,best_loss,best_converged,calls = zeros(ndims(contrast)),native,false,length(coarse)
    for item in first(coarse,min(2,length(coarse)))
        fit = Optim.optimize(objective,item.shift,Optim.NelderMead(),
            Optim.Options(iterations=iterations,x_abstol=1e-10,f_abstol=1e-12))
        calls += Optim.f_calls(fit)
        if Optim.minimum(fit) < best_loss
            best_shift,best_loss,best_converged = mod.(Optim.minimizer(fit),1),Optim.minimum(fit),Optim.converged(fit)
        end
    end
    return (shift=best_shift,native_loss=native,aligned_loss=best_loss,optimizer_converged=best_converged,
        function_calls=calls,origin_fitted=true)
end

function _aligned_projected_fields(arrays::AbstractDict,lattice;
        maximum_projection::Real=SYMMETRY_MAX_RELATIVE_PROJECTION,
        maximum_imaginary::Real=SYMMETRY_MAX_RELATIVE_IMAGINARY,
        origin_divisions::Int=4,origin_iterations::Int=500)
    haskey(arrays,:A) && haskey(arrays,:B) || throw(ArgumentError("A/B source fields required"))
    dims = size(arrays[:A])
    all(size(data)==dims && all(isfinite,data) for data in values(arrays)) || throw(ArgumentError("nonfinite or mismatched source grids"))
    _check_grid_symmetry(lattice,dims)
    contrast = arrays[:A]-arrays[:B]
    stars = JP.stars(JP.AuxiliaryField(copy(contrast),lattice,:A))
    fit = _fit_symmetry_origin(contrast,stars;divisions=origin_divisions,iterations=origin_iterations)
    fit.aligned_loss <= maximum_projection || throw(ArgumentError(
        "continuous-origin symmetry projection would remove too much contrast: $(fit.aligned_loss)"))
    projected = Dict{Symbol,Array}()
    for (name,data) in arrays
        moved,imaginary = _translated_copy(_translation_context(data),fit.shift)
        imaginary <= maximum_imaginary || throw(ArgumentError("Fourier translation has excessive imaginary/Nyquist loss"))
        field = JP.AuxiliaryField(copy(moved),lattice,name)
        JP.symmetrize!(field,stars)
        result = copy(field.data)
        abs(_field_mean(result)-_field_mean(data)) <= 1e-11*max(norm(data)/sqrt(length(data)),1) ||
            throw(ArgumentError("translation/projection changed the source field mean"))
        projected[name] = result
    end
    projected
end
