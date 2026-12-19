struct HermiteCurve
    x::Vector{Float64}
    F::Vector{Float64}
    dF::Vector{Float64}
end

function hermite(x,F,dF)
    length(x)==length(F)==length(dF) && length(x)>=2 || throw(ArgumentError("two or more matched labels are required"))
    order=sortperm(x)
    xx,yy,dd=Float64.(x[order]),Float64.(F[order]),Float64.(dF[order])
    all(isfinite,vcat(xx,yy,dd)) || throw(ArgumentError("nonfinite interpolation labels"))
    all(diff(xx).>0) || throw(ArgumentError("interpolation coordinates must be distinct"))
    HermiteCurve(xx,yy,dd)
end
function hermite(p::Vector{ThermoPoint})
    length(p)>=2 || throw(ArgumentError("at least two labels are required"))
    all(x->x.phase==first(p).phase && x.chiN==first(p).chiN,p) || throw(ArgumentError("mixed phase/system labels"))
    hermite(getproperty.(p,:phi),getproperty.(p,:Fc),getproperty.(p,:mu))
end

function curve_value(c::HermiteCurve,q;extrapolate=false)
    extrapolate || c.x[1]<=q<=c.x[end] || throw(DomainError(q,"outside interpolation domain"))
    i=clamp(searchsortedlast(c.x,q),1,length(c.x)-1)
    h=c.x[i+1]-c.x[i];t=(q-c.x[i])/h
    dy=c.F[i+1]-c.F[i];d0=c.dF[i];d1=c.dF[i+1]
    F=c.F[i]+t*h*d0+t^2*(3dy-h*(2d0+d1))+t^3*(-2dy+h*(d0+d1))
    mu=6t*(1-t)*dy/h+(3t^2-4t+1)*d0+(3t^2-2t)*d1
    F,mu
end

function _harmonic_target(y,active,resistances,unconstrained_constant)
    fixed=findall(!=(0),active)
    isempty(fixed) && return fill(unconstrained_constant,length(y))
    target=copy(y)
    target[1:first(fixed)].=y[first(fixed)]
    target[last(fixed):end].=y[last(fixed)]
    for (left,right) in zip(fixed,fixed[2:end])
        total=sum(@view resistances[left:right-1])
        accumulated=zero(eltype(y))
        for i in left+1:right-1
            accumulated+=resistances[i-1]
            target[i]=y[left]+(y[right]-y[left])*accumulated/total
        end
    end
    target
end

function _dirichlet_gradient(y,weights)
    gradient=zeros(eltype(y),length(y))
    for i in eachindex(weights)
        flux=2weights[i]*(y[i+1]-y[i])
        gradient[i]-=flux
        gradient[i+1]+=flux
    end
    gradient
end

function _box_kkt_residual(gradient,active)
    maximum(active[i]==2 ? zero(gradient[i]) :
        active[i]==-1 ? max(zero(gradient[i]),-gradient[i]) :
        active[i]==1 ? max(zero(gradient[i]),gradient[i]) : abs(gradient[i])
        for i in eachindex(active))
end

function _bounded_dirichlet(targets,resistances,radius;anchor_index=nothing)
    lower,upper=targets.-radius,targets.+radius
    if !isnothing(anchor_index)
        lower[anchor_index]=upper[anchor_index]=targets[anchor_index]
    end
    weights=minimum(resistances)./resistances # a harmless positive objective scaling
    constant=sum(targets)/length(targets)
    lo,hi=maximum(lower),minimum(upper)
    if lo<=hi
        y=fill(clamp(constant,lo,hi),length(targets))
        return y,0,zero(eltype(y))
    end
    y=copy(targets)
    active=Int8[lower[i]==upper[i] ? 2 : 0 for i in eachindex(y)]
    tolerance=BigFloat(2)^(-200)*max(one(eltype(y)),maximum(abs,targets),radius)
    for iteration in 1:max(100,20length(y)^3)
        target=_harmonic_target(y,active,resistances,constant)
        step=target.-y
        alpha=one(eltype(y));blocking=0;side=Int8(0)
        for i in eachindex(y)
            active[i]==0 || continue
            candidate,bound=if target[i]<lower[i]
                (lower[i]-y[i])/step[i],Int8(-1)
            elseif target[i]>upper[i]
                (upper[i]-y[i])/step[i],Int8(1)
            else
                continue
            end
            if candidate<alpha
                alpha,blocking,side=candidate,i,bound
            end
        end
        if blocking!=0
            y=clamp.(y.+alpha.*step,lower,upper)
            active[blocking]=side
            y[blocking]=side==-1 ? lower[blocking] : upper[blocking]
            continue
        end
        y=target
        gradient=_dirichlet_gradient(y,weights)
        release=findfirst(i->active[i]==-1 ? gradient[i]<-tolerance :
            active[i]==1 ? gradient[i]>tolerance : false,eachindex(y))
        isnothing(release) && return y,iteration,_box_kkt_residual(gradient,active)
        active[release]=0
    end
    error("energy-bounded Hermite active set did not satisfy KKT conditions")
end

function _bending_variable_objective(F,mu,h)
    sum(12/h[i]^3*((F[i+1]-F[i])-h[i]*(mu[i]+mu[i+1])/2)^2 for i in eachindex(h))
end

function noise_constrained_hermite(points::Vector{ThermoPoint};energy_noise::Real=1e-6,anchor_point_id=nothing)
    isfinite(energy_noise) && energy_noise>=0 || throw(ArgumentError("energy_noise must be finite and nonnegative"))
    radius=Float64(energy_noise)
    isfinite(radius) || throw(ArgumentError("energy_noise must be representable as Float64"))
    radius>energy_noise && (radius=prevfloat(radius))
    base=hermite(points)
    ids=getproperty.(sort(points;by=p->p.phi),:id)
    anchor_index=isnothing(anchor_point_id) ? nothing : findfirst(==(anchor_point_id),ids)
    if !isnothing(anchor_point_id)
        count(==(anchor_point_id),ids)==1 || throw(ArgumentError("anchor point id must identify exactly one visible label"))
    end
    anchor=(anchor_point_id=isnothing(anchor_index) ? nothing : ids[anchor_index],
        anchor_index=anchor_index,anchor_policy=isnothing(anchor_index) ? "none" : "fixed_measured_Fc")
    setprecision(BigFloat,256) do
        x,F,mu=BigFloat.(base.x),BigFloat.(base.F),BigFloat.(base.dF)
        h=diff(x)
        before=_bending_variable_objective(F,mu,h)
        if radius==0
            return merge((curve=base,point_ids=ids,energy_corrections=zeros(length(F)),energy_noise=radius,
                objective_before=Float64(before),objective_after=Float64(before),iterations=0,
                kkt_residual=0.,rounding_energy_error=0.),anchor)
        end
        integral=vcat(BigFloat(0),cumsum(h.*(mu[1:end-1].+mu[2:end])./2))
        targets=F.-F[1].-integral
        y,iterations,kkt=_bounded_dirichlet(targets,h.^3,BigFloat(radius);anchor_index)
        ideal=F.+(y.-targets)
        proxy=Float64.(ideal)
        all(isfinite,proxy) || throw(ArgumentError("smoothed proxy is not representable as Float64"))
        for i in eachindex(proxy)
            while abs(BigFloat(proxy[i])-F[i])>BigFloat(radius)
                proxy[i]=proxy[i]>base.F[i] ? prevfloat(proxy[i]) : nextfloat(proxy[i])
            end
        end
        corrections=proxy.-base.F
        all(abs.(corrections).<=radius) || error("smoothed proxy exceeded its energy radius")
        isnothing(anchor_index) || iszero(corrections[anchor_index]) || error("proxy anchor changed its measured energy")
        curve=HermiteCurve(copy(base.x),proxy,copy(base.dF))
        after=_bending_variable_objective(BigFloat.(proxy),mu,h)
        rounding=maximum(abs.(BigFloat.(proxy).-ideal))
        merge((curve,point_ids=ids,energy_corrections=corrections,energy_noise=radius,
         objective_before=Float64(before),objective_after=Float64(after),iterations,
         kkt_residual=Float64(kkt),rounding_energy_error=Float64(rounding)),anchor)
    end
end
