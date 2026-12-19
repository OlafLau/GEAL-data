module Sampling

export sample_next_points

# Return new query compositions for the selected acquisition rule.
function sample_next_points(ϕ_pred, current_ϕs; strategy="OPS")
    valid_preds = filter(p -> !any(isnan.(p)), ϕ_pred)
    new_points = similar(valid_preds, 0)

    if isempty(valid_preds)
        return _fallback_random(current_ϕs)
    end

    is_1d = eltype(valid_preds) <: Number

    if strategy == "OPS"
        for vp in valid_preds
            if !_is_too_close(vp, current_ϕs, 1e-7)
                push!(new_points, vp)
            end
        end
        return isempty(new_points) ? _fallback_random(current_ϕs) : new_points
    end

    if !is_1d
        @warn "Strategy '$strategy' is primarily designed for 1D phase boundaries. Falling back to OPS for high-dimensional predictions."
        return sample_next_points(ϕ_pred, current_ϕs, strategy="OPS")
    end

    for p_val in valid_preds
        idx = searchsortedfirst(current_ϕs, p_val)

        if idx == 1 || idx > length(current_ϕs)
            if !_is_too_close(p_val, current_ϕs, 1e-7)
                push!(new_points, p_val)
            end
            continue
        end

        phi_i = current_ϕs[idx-1]
        phi_j = current_ϕs[idx]
        interval_len = phi_j - phi_i

        if strategy == "BS"
            pt = phi_i + interval_len / 2.0
            if !_is_too_close(pt, current_ϕs, 1e-7)
                push!(new_points, pt)
            end

        elseif strategy == "TS"
            for k in 1:2
                pt = phi_i + k * interval_len / 3.0
                if !_is_too_close(pt, current_ϕs, 1e-7)
                    push!(new_points, pt)
                end
            end

        elseif strategy == "QS"
            for k in 1:3
                pt = phi_i + k * interval_len / 4.0
                if !_is_too_close(pt, current_ϕs, 1e-7)
                    push!(new_points, pt)
                end
            end

        elseif strategy == "RS"
            pt = phi_i + rand() * interval_len
            if !_is_too_close(pt, current_ϕs, 1e-7)
                push!(new_points, pt)
            end

        else
            error("Unknown local sampling strategy: $strategy")
        end
    end

    if isempty(new_points)
        new_points = sample_next_points(ϕ_pred, current_ϕs, strategy="OPS")
    end

    return isempty(new_points) ? _fallback_random(current_ϕs) : new_points
end

function _is_too_close(pt, ϕ_hist, tol=1e-7)
    actual_tol = 0.0

    if isempty(ϕ_hist)
        return false
    end
    if pt isa Number
        return minimum(abs.(ϕ_hist .- pt)) <= actual_tol
    else
        dists = [sqrt(sum((x .- pt) .^ 2)) for x in ϕ_hist]
        return minimum(dists) <= actual_tol
    end
end

function _fallback_random(current_ϕs)
    new_points = similar(current_ϕs, 0)
    if isempty(current_ϕs)
        push!(new_points, rand())
        return new_points
    end

    if current_ϕs[1] isa Number
        push!(new_points, rand() * (maximum(current_ϕs) - minimum(current_ϕs)) + minimum(current_ϕs))
    else
        mins = [minimum(v) for v in eachrow(hcat(current_ϕs...))]
        maxs = [maximum(v) for v in eachrow(hcat(current_ϕs...))]
        pt = [rand() * (maxs[i] - mins[i]) + mins[i] for i = 1:length(mins)]
        push!(new_points, pt)
    end
    return new_points
end

end # module
