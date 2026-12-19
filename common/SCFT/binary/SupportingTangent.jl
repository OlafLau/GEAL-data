_st_number(x)=isfinite(Float64(x)) ? Float64(x) : nothing

function _st_quadratic_roots(a::BigFloat,b::BigFloat,c::BigFloat)
    iszero(a) && return iszero(b) ? BigFloat[] : BigFloat[-c/b]
    discriminant=b*b-4a*c
    discriminant<0 && return BigFloat[]
    q=-(b+copysign(sqrt(discriminant),b))/2
    iszero(q) && return BigFloat[-b/(2a)]
    unique(BigFloat[q/a,c/q])
end

function _st_segments(c::HermiteCurve)
    length(c.x)==length(c.F)==length(c.dF) && length(c.x)>=2 &&
        all(isfinite,vcat(c.x,c.F,c.dF)) && all(diff(c.x).>0) ||
        throw(ArgumentError("invalid Hermite curve"))
    [begin
        x=BigFloat(c.x[i]);h=BigFloat(c.x[i+1])-x
        F=BigFloat(c.F[i]);d0=BigFloat(c.dF[i]);d1=BigFloat(c.dF[i+1])
        dy=BigFloat(c.F[i+1])-F
        (x=x,h=h,F=F,a=h*d0,b=3dy-h*(2d0+d1),d=-2dy+h*(d0+d1),index=i)
    end for i in 1:length(c.x)-1]
end

function _st_stationary_points(segments,mu)
    points=NamedTuple[]
    for s in segments
        ts=BigFloat[0,1]
        append!(ts,filter(t->0<t<1,_st_quadratic_roots(3s.d,2s.b,s.a-mu*s.h)))
        for t in ts
            phi=s.x+t*s.h
            F=s.F+t*(s.a+t*(s.b+t*s.d))
            point=(phi=phi,F=F,value=F-mu*phi,
                mu=(s.a+t*(2s.b+3t*s.d))/s.h,
                curvature=(2s.b+6t*s.d)/s.h^2,segment=s.index,t=t)
            duplicate=findfirst(p->p.phi==phi,points)
            isnothing(duplicate) && push!(points,point)
        end
    end
    points
end

function _st_dual(segments,mu)
    minimum(p.value for p in _st_stationary_points(segments,mu))
end

function _st_derivative_values(c,segments)
    values=BigFloat.(c.dF)
    for s in segments
        iszero(s.d) && continue
        t=-s.b/(3s.d)
        0<t<1 && push!(values,(s.a+t*(2s.b+3t*s.d))/s.h)
    end
    values
end

function _st_support_minimum(segments,mu,intercept)
    best=argmin(p->p.value,_st_stationary_points(segments,mu))
    (minimum=_st_number(best.value-intercept),phi=_st_number(best.phi),
        segment=[best.segment,best.segment+1],t=_st_number(best.t),
        kind=(best.t==0 || best.t==1) ? "endpoint" : "interior_stationary")
end

function _st_certificate(ca,cb,sa,sb,xy,root_tolerance,phi_tolerance)
    inside=all(isfinite,xy) && ca.x[1]<=xy[1]<=ca.x[end] && cb.x[1]<=xy[2]<=cb.x[end]
    ordered=inside && xy[2]-xy[1]>phi_tolerance
    if !ordered
        return (accepted=false,reason=inside ? "unresolved_or_reversed_compositions" : "outside_domain",
            phi=xy,in_domain=inside,ordered=ordered,residual=nothing,
            residual_norm=nothing,curvature=nothing,support_minima=nothing)
    end
    Fa,ma=curve_value(ca,xy[1]);Fb,mb=curve_value(cb,xy[2])
    r=[ma-mb,(Fa-Fb)+ma*(xy[2]-xy[1])]
    if !all(isfinite,vcat(r,[Fa,Fb,ma,mb]))
        return (accepted=false,reason="nonfinite_float_evaluation",phi=xy,
            in_domain=true,ordered=true,residual=nothing,residual_norm=nothing,
            curvature=nothing,support_minima=nothing)
    end
    mu=(BigFloat(ma)+BigFloat(mb))/2
    intercept=((BigFloat(Fa)-mu*BigFloat(xy[1]))+(BigFloat(Fb)-mu*BigFloat(xy[2])))/2
    mina=_st_support_minimum(sa,mu,intercept)
    minb=_st_support_minimum(sb,mu,intercept)
    function curvature(segments,x)
        i=clamp(searchsortedlast(getproperty.(segments,:x),BigFloat(x)),1,length(segments))
        s=segments[i];t=(BigFloat(x)-s.x)/s.h
        _st_number((2s.b+6t*s.d)/s.h^2)
    end
    support_ok=!isnothing(mina.minimum) && !isnothing(minb.minimum) &&
        min(mina.minimum,minb.minimum)>=-root_tolerance
    equation_ok=norm(r,Inf)<=root_tolerance
    (accepted=equation_ok && support_ok,
        reason=!equation_ok ? "common_tangent_residual" : !support_ok ? "line_is_not_globally_supporting" : "certified",
        phi=xy,in_domain=true,ordered=true,residual=r,residual_norm=norm(r,Inf),
        common_mu=_st_number(mu),intercept=_st_number(intercept),
        curvature=[curvature(sa,xy[1]),curvature(sb,xy[2])],
        support_minima=(a=mina,b=minb))
end

function supporting_tangent(ca::HermiteCurve,cb::HermiteCurve;guess=nothing,
        root_tolerance=1e-9,phi_tolerance=1e-10,root_iterations=100,mu_subdivisions=128)
    isfinite(root_tolerance) && root_tolerance>0 && isfinite(phi_tolerance) && phi_tolerance>0 &&
        root_iterations isa Integer && root_iterations>0 && mu_subdivisions isa Integer && mu_subdivisions>=2 ||
        throw(ArgumentError("positive tolerances/iterations and at least two mu subdivisions are required"))
    isnothing(guess) || (length(guess)==2 && all(isfinite,guess)) ||
        throw(ArgumentError("guess must contain two finite compositions"))
    setprecision(BigFloat,256) do
        sa,sb=_st_segments(ca),_st_segments(cb)
        lower=[ca.x[1],cb.x[1]];upper=[ca.x[end],cb.x[end]]
        x0=isnothing(guess) ? lower+[.45,.55].*(upper-lower) : clamp.(Float64.(guess),lower,upper)
        critical=vcat(_st_derivative_values(ca,sa),_st_derivative_values(cb,sb))
        mulo,muhi=extrema(critical)
        rt=BigFloat(root_tolerance)
        if mulo==muhi
            return (;prediction=nothing)
        end
        mus=vcat(critical,collect(range(mulo,muhi;length=mu_subdivisions+1)))
        for (c,x) in zip((ca,cb),x0)
            _,mu=curve_value(c,x)
            isfinite(mu) && mulo<=mu<=muhi && push!(mus,BigFloat(mu))
        end
        sort!(unique!(mus))
        deltas=[_st_dual(sa,mu)-_st_dual(sb,mu) for mu in mus]
        trials=NamedTuple[]
        for (mu,d) in zip(mus,deltas)
            abs(d)<=rt/32 && push!(trials,(mu=mu,origin="sampled_near_zero",bracket=nothing))
        end
        for i in 1:length(mus)-1
            if !iszero(deltas[i]) && !iszero(deltas[i+1]) && sign(deltas[i])!=sign(deltas[i+1])
                lo,hi=mus[i],mus[i+1];dl=deltas[i];count=0
                mu=(lo+hi)/2
                while hi-lo>rt/32 && count<root_iterations
                    count+=1;mu=(lo+hi)/2
                    d=_st_dual(sa,mu)-_st_dual(sb,mu)
                    if iszero(d)
                        lo=hi=mu
                        break
                    elseif sign(d)==sign(dl)
                        lo=mu;dl=d
                    else
                        hi=mu
                    end
                end
                mu=(lo+hi)/2
                bracket=(_st_number(mus[i]),_st_number(mus[i+1]))
                push!(trials,(mu=mu,origin="sign_change_bisection",bracket=collect(bracket)))
            end
        end
        roots=NamedTuple[]
        for (trial_id,trial) in enumerate(trials)
            pa=_st_stationary_points(sa,trial.mu);pb=_st_stationary_points(sb,trial.mu)
            amin=minimum(p.value for p in pa);bmin=minimum(p.value for p in pb)
            mina=filter(p->p.value-amin<=rt/32,pa)
            minb=filter(p->p.value-bmin<=rt/32,pb)
            for a in mina,b in minb
                xy=Float64.([a.phi,b.phi])
                certificate=_st_certificate(ca,cb,sa,sb,xy,root_tolerance,phi_tolerance)
                record=(trial_id=trial_id,origin=trial.origin,search_mu=_st_number(trial.mu),
                    distance_from_guess=norm(xy-x0),certificate=certificate)
                certificate.accepted || continue
                duplicate=findfirst(p->norm(p.certificate.phi-xy,Inf)<=phi_tolerance,roots)
                if isnothing(duplicate)
                    push!(roots,record)
                elseif record.distance_from_guess<roots[duplicate].distance_from_guess
                    roots[duplicate]=record
                end
            end
        end
        selected=isempty(roots) ? nothing : argmin(getproperty.(roots,:distance_from_guess))
        prediction=isnothing(selected) ? nothing : roots[selected].certificate.phi
        (;prediction)
    end
end
