# GYR–LAM at chiN = 33.4 uses an analytical ideal term and a fitted excess energy.
ideal(x)=x*log(x)+(one(x)-x)*log1p(-x)
ideal_mu(x)=log(x)-log1p(-x)
ideal_curvature(x)=inv(x*(one(x)-x))

struct IdealReferenceCurve
    residual::HermiteCurve
    x::Vector{Float64}
end
IdealReferenceCurve(c::HermiteCurve)=IdealReferenceCurve(c,copy(c.x))

function curve_value(c::IdealReferenceCurve,x;extrapolate=false)
    0<x<1 || throw(DomainError(x,"ideal reference needs an interior composition"))
    F,mu=curve_value(c.residual,x;extrapolate)
    F+ideal(x),mu+ideal_mu(x)
end
full_value(c::IdealReferenceCurve,x)=curve_value(c,x)

function curvature_bounds(c::IdealReferenceCurve)
    [begin
        lo,hi=s.x,s.x+s.h
        lo>BigFloat(.5) || throw(ArgumentError("convexity proof is restricted to phi>1/2"))
        residual_min=min(2s.b,2s.b+6s.d)/s.h^2
        (interval=Float64.([lo,hi]),residual_lower_bound=Float64(residual_min),
            lower_bound=Float64(residual_min+ideal_curvature(lo)))
    end for s in _st_segments(c.residual)]
end

function state(c)
    segments=_st_segments(c.residual)
    (;curve=c,segments,xs=getproperty.(segments,:x))
end

function value_high(s,x)
    i=clamp(searchsortedlast(s.xs,x),1,length(s.segments))
    p=s.segments[i];t=(x-p.x)/p.h
    F=p.F+t*(p.a+t*(p.b+t*p.d))
    mu=(p.a+t*(2p.b+3t*p.d))/p.h
    F+ideal(x),mu+ideal_mu(x)
end

function phase_minimum(s,mu)
    lo,hi=BigFloat(first(s.curve.x)),BigFloat(last(s.curve.x))
    if mu<=last(value_high(s,lo))
        x=lo
    elseif mu>=last(value_high(s,hi))
        x=hi
    else
        for _ in 1:90
            mid=(lo+hi)/2
            last(value_high(s,mid))<mu ? (lo=mid) : (hi=mid)
        end
        x=(lo+hi)/2
    end
    F,m=value_high(s,x)
    (;phi=x,F,mu=m,value=F-mu*x)
end

function certificate(ca,cb,sa,sb,xy,root_tolerance,phi_tolerance)
    inside=all(isfinite,xy) && first(ca.x)<=xy[1]<=last(ca.x) && first(cb.x)<=xy[2]<=last(cb.x)
    ordered=inside && xy[2]-xy[1]>phi_tolerance
    ordered || return (accepted=false,reason=inside ? "unresolved_or_reversed_compositions" : "outside_domain",phi=xy)
    Fa,ma=full_value(ca,xy[1]);Fb,mb=full_value(cb,xy[2])
    r=[ma-mb,(Fa-Fb)+ma*(xy[2]-xy[1])]
    mu=(BigFloat(ma)+BigFloat(mb))/2
    intercept=((BigFloat(Fa)-mu*BigFloat(xy[1]))+(BigFloat(Fb)-mu*BigFloat(xy[2])))/2
    amin,bmin=phase_minimum(sa,mu),phase_minimum(sb,mu)
    minima=(a=(minimum=Float64(amin.value-intercept),phi=Float64(amin.phi)),
        b=(minimum=Float64(bmin.value-intercept),phi=Float64(bmin.phi)))
    equation_ok=all(isfinite,r) && norm(r,Inf)<=root_tolerance
    support_ok=min(minima.a.minimum,minima.b.minimum)>=-root_tolerance
    (accepted=equation_ok && support_ok,reason=!equation_ok ? "common_tangent_residual" :
        !support_ok ? "line_is_not_globally_supporting" : "certified",phi=xy,in_domain=true,ordered=true,
        residual=r,residual_norm=norm(r,Inf),common_mu=Float64(mu),intercept=Float64(intercept),
        support_minima=minima,support_proof="strict positive whole-domain curvature bounds and global dual minima")
end

function supporting_tangent(ca::IdealReferenceCurve,cb::IdealReferenceCurve;guess=nothing,
        root_tolerance=1e-9,phi_tolerance=1e-10,root_iterations=100,mu_subdivisions=128)
    isfinite(root_tolerance) && root_tolerance>0 && isfinite(phi_tolerance) && phi_tolerance>0 &&
        root_iterations isa Integer && root_iterations>0 &&
        mu_subdivisions isa Integer && mu_subdivisions>=2 ||
        throw(ArgumentError("invalid tangent controls"))
    isnothing(guess) || (length(guess)==2 && all(isfinite,guess)) ||
        throw(ArgumentError("guess must contain two finite coordinates"))
    setprecision(BigFloat,256) do
        x0=isnothing(guess) ? [(first(ca.x)+last(ca.x))/2,(first(cb.x)+last(cb.x))/2] :
            clamp.(Float64.(guess),[first(ca.x),first(cb.x)],[last(ca.x),last(cb.x)])
        bounds=(a=curvature_bounds(ca),b=curvature_bounds(cb))
        all(p.lower_bound>0 for phase in (bounds.a,bounds.b) for p in phase) ||
            return (;prediction=nothing)
        sa,sb=state(ca),state(cb)
        endpoint_mu=[last(value_high(s,BigFloat(x))) for s in (sa,sb) for x in (first(s.curve.x),last(s.curve.x))]
        mulo,muhi=extrema(endpoint_mu)
        mus=vcat(endpoint_mu,collect(range(mulo,muhi;length=mu_subdivisions+1)))
        if !isnothing(guess)
            for (c,x) in zip((ca,cb),x0)
                first(c.x)<=x<=last(c.x) && push!(mus,BigFloat(last(full_value(c,x))))
            end
        end
        sort!(unique!(mus));rt=BigFloat(root_tolerance)
        dual(mu)=phase_minimum(sa,mu).value-phase_minimum(sb,mu).value
        deltas=dual.(mus);trials=BigFloat[]
        for (mu,delta) in zip(mus,deltas)
            abs(delta)<=rt/32 && push!(trials,mu)
        end
        for i in 1:length(mus)-1
            sign(deltas[i])==sign(deltas[i+1]) && continue
            (iszero(deltas[i]) || iszero(deltas[i+1])) && continue
            lo,hi=mus[i],mus[i+1];dl=deltas[i];count=0
            while hi-lo>rt/32 && count<root_iterations
                count+=1;mid=(lo+hi)/2;d=dual(mid)
                if iszero(d)
                    lo=hi=mid;break
                elseif sign(d)==sign(dl)
                    lo=mid;dl=d
                else
                    hi=mid
                end
            end
            push!(trials,(lo+hi)/2)
        end
        roots=NamedTuple[]
        for mu in unique(trials)
            xy=Float64.([phase_minimum(sa,mu).phi,phase_minimum(sb,mu).phi])
            cert=certificate(ca,cb,sa,sb,xy,root_tolerance,phi_tolerance)
            item=(search_mu=Float64(mu),distance_from_guess=norm(xy-x0),certificate=cert)
            cert.accepted && all(norm(root.certificate.phi-xy,Inf)>phi_tolerance for root in roots) && push!(roots,item)
        end
        selected=isempty(roots) ? nothing : argmin(getproperty.(roots,:distance_from_guess))
        (prediction=isnothing(selected) ? nothing : roots[selected].certificate.phi,)
    end
end
