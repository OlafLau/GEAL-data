struct FixedComposition
    endpoint::Int
    component::Int
    value::Float64
    function FixedComposition(endpoint,component,value)
        endpoint in (1,2) && component in (1,2) && 0<value<1 ||
            throw(ArgumentError("invalid fixed composition"))
        new(endpoint,component,Float64(value))
    end
end

struct FixedTieLineWidth
    width::Float64
    function FixedTieLineWidth(width)
        0<width<1 || throw(ArgumentError("invalid tie-line width"))
        new(Float64(width))
    end
end

_constraint_holds(::Nothing, coordinates) = true
_constraint_holds(fixed::FixedComposition, coordinates) =
    coordinates[fixed.endpoint][fixed.component]==fixed.value
_constraint_holds(fixed::FixedTieLineWidth, coordinates) =
    isapprox(sum(coordinates[1])-sum(coordinates[2]),fixed.width;atol=1e-12,rtol=0)

function equilibrium_residual(surfaces,coordinates)
    length(surfaces)==length(coordinates) || error("one surface per endpoint")
    values=[surface_value(s,p) for (s,p) in zip(surfaces,coordinates)]
    g=[v.Fc-dot(v.mu,p) for (v,p) in zip(values,coordinates)]
    residual=Float64[]
    for i in 2:length(values)
        append!(residual,[values[i].mu[1]-values[1].mu[1],
            values[i].mu[2]-values[1].mu[2],g[i]-g[1]])
    end
    residual
end

function _coordinate_maps(n,fixed)
    n in (2,3) || error("two or three endpoints required")
    (n==2)==(fixed isa Union{FixedComposition,FixedTieLineWidth}) ||
        error("two-phase problems require a fixed composition or tie-line width; three-phase problems are isolated")
    if fixed isa FixedTieLineWidth
        pack_width(coords) = [coords[1]...,coords[2][1]]
        unpack_width(x) = [(x[1],x[2]),(x[3],x[1]+x[2]-x[3]-fixed.width)]
        return pack_width,unpack_width
    end
    skip=isnothing(fixed) ? 0 : 2*(fixed.endpoint-1)+fixed.component
    free=[i for i in 1:2n if i!=skip]
    pack(coords)=[Float64(coords[(i+1)÷2][isodd(i) ? 1 : 2]) for i in free]
    function unpack(x)
        full=zeros(2n);full[free].=x
        skip==0 || (full[skip]=fixed.value)
        [(full[2i-1],full[2i]) for i in 1:n]
    end
    pack,unpack
end

function predict_coexistence(surfaces,guess;fixed=nothing,root_tolerance=1e-8,
    root_iterations=250,alternative_guesses=Vector{Vector{NTuple{2,Float64}}}(),
    separation_tolerance=1e-8,symmetry=:none)
    if symmetry==:AB_central
        isnothing(fixed) || error("central symmetry reduction has no fixed scan coordinate")
        return predict_symmetric_triple(surfaces,guess;root_tolerance,root_iterations,
            alternative_guesses,separation_tolerance)
    end
    symmetry==:none || error("unknown coexistence symmetry")
    n=length(surfaces);length(guess)==n || error("guess size mismatch")
    pack,unpack=_coordinate_maps(n,fixed)
     candidates=NamedTuple[]
    starts=vcat([collect(guess)],collect(alternative_guesses))
    for (index,start) in enumerate(starts)
        x0=pack(start);coords0=unpack(x0)
        if !all(in_support(s,p) for (s,p) in zip(surfaces,coords0))
            continue
        end
        function equations!(r,x)
            r .= equilibrium_residual(surfaces,unpack(x))
        end
        for factor in (0.1,0.01)
            sol=try
                NLsolve.nlsolve(equations!,copy(x0);method=:trust_region,autodiff=:central,
                    factor,autoscale=true,iterations=root_iterations,ftol=root_tolerance)
            catch e
                e isa DomainError || e isa SingularException || rethrow()
                continue
            end
            coords=unpack(sol.zero)
            if !all(in_support(s,p) for (s,p) in zip(surfaces,coords))
                continue
            end
            if !all(norm(collect(coords[i]).-collect(coords[j]))>separation_tolerance for i in 1:n-1 for j in i+1:n)
                continue
            end
            residual=norm(equilibrium_residual(surfaces,coords),Inf)
            ok=residual<=root_tolerance
            ok && push!(candidates,(;coordinates=coords,residual,distance=norm(sol.zero-pack(guess))))
            ok && break
        end
    end
    isempty(candidates) && return (;coordinates=nothing,residual=nothing)
    chosen=candidates[argmin([x.distance for x in candidates])]
    (;coordinates=chosen.coordinates,residual=chosen.residual)
end

function predict_symmetric_triple(surfaces,guess;root_tolerance=1e-8,root_iterations=250,
    alternative_guesses=Vector{Vector{NTuple{2,Float64}}}(),separation_tolerance=1e-8)
    length(surfaces)==length(guess)==3 || error("central triple requires three endpoints")
    surfaces[1].phase!=:DIS && surfaces[2].phase==surfaces[3].phase==:DIS ||
        error("central triple phase order must be ordered/DIS/DIS")
    unpack(z)=[(z[1],z[1]),(z[2],z[3]),(z[3],z[2])]
    pack(c)=[(c[1][1]+c[1][2])/2,c[2][1],c[2][2]]
    function equations!(r,z)
        x,a,b=z
        l=surface_value(surfaces[1],(x,x))
        d=surface_value(surfaces[2],(a,b))
        m=(l.mu[1]+l.mu[2])/2
        r .= [m-d.mu[1],m-d.mu[2],l.Fc-2x*m-d.Fc+a*d.mu[1]+b*d.mu[2]]
    end
    candidates=NamedTuple[]
    starts=vcat([collect(guess)],collect(alternative_guesses))
    for (index,start) in enumerate(starts)
        z0=pack(start)
        if !all(in_support(s,p) for (s,p) in zip(surfaces,unpack(z0)))
            continue
        end
        for factor in (.1,.01)
            sol=try
                NLsolve.nlsolve(equations!,copy(z0);method=:trust_region,autodiff=:central,
                    factor,autoscale=true,iterations=root_iterations,ftol=root_tolerance)
            catch e
                e isa DomainError || e isa SingularException || rethrow()
                continue
            end
            coordinates=unpack(sol.zero)
            if !all(in_support(s,p) for (s,p) in zip(surfaces,coordinates))
                continue
            end
            if !all(norm(collect(coordinates[i]).-collect(coordinates[j]))>separation_tolerance for i in 1:2 for j in i+1:3)
                continue
            end
            l,d,e=[surface_value(s,p) for (s,p) in zip(surfaces,coordinates)]
            exchange_error=maximum(abs.([d.Fc-e.Fc,d.mu[1]-e.mu[2],d.mu[2]-e.mu[1]]))
            r=zeros(3);equations!(r,sol.zero);residual=norm(r,Inf)
            ok=residual<=root_tolerance && exchange_error<=root_tolerance
            ok && push!(candidates,(;coordinates,residual,distance=norm(sol.zero-pack(guess))))
            ok && break
        end
    end
    isempty(candidates) && return (;coordinates=nothing,residual=nothing)
    chosen=candidates[argmin([c.distance for c in candidates])]
    (;coordinates=chosen.coordinates,residual=chosen.residual)
end
