struct ThermoQuery
    id::Int
    chiN::Float64
    phase::Symbol
    phi::Float64
    function ThermoQuery(id,chiN,phase,phi)
        id>0 || throw(ArgumentError("point id must be positive"))
        isfinite(chiN) && chiN>0 || throw(ArgumentError("chiN must be finite and positive"))
        isfinite(phi) && 0<phi<1 || throw(ArgumentError("phi must lie strictly in (0,1)"))
        label=string(phase)
        !isempty(label) && !any(c->c in ('/','\\','\0'),label) || throw(ArgumentError("invalid phase identifier"))
        new(Int(id),Float64(chiN),Symbol(phase),Float64(phi))
    end
end

struct CEValues
    Fc::Float64
    mu::Float64
    function CEValues(Fc,mu)
        all(isfinite,(Fc,mu)) || throw(ArgumentError("nonfinite thermodynamic output"))
        new(Float64(Fc),Float64(mu))
    end
end

struct ThermoPoint
    id::Int
    chiN::Float64
    phase::Symbol
    phi::Float64
    Fc::Float64
    mu::Float64
    Fg::Float64
    function ThermoPoint(q::ThermoQuery,v::CEValues)
        Fg=v.Fc-v.mu*q.phi
        isfinite(Fg) || throw(ArgumentError("nonfinite transformed potential"))
        new(q.id,q.chiN,q.phase,q.phi,v.Fc,v.mu,Fg)
    end
end

grand_potential(p::ThermoPoint,mu::Real=p.mu)=p.Fc-Float64(mu)*p.phi

function gibbs_energy(a::ThermoPoint,b::ThermoPoint;phi0::Real)
    a.chiN==b.chiN || throw(ArgumentError("GE pair chiN differs"))
    a.phase!=b.phase || throw(ArgumentError("GE requires two different phases"))
    a.phi<b.phi || throw(ArgumentError("GE compositions must be ordered and distinct"))
    a.phi<=phi0<=b.phi || throw(DomainError(phi0,"overall composition is outside the two endpoints"))
    fraction_a=(b.phi-Float64(phi0))/(b.phi-a.phi)
    (point_id_a=a.id,point_id_b=b.id,phi0=Float64(phi0),fraction_a,
     F_GE=fraction_a*a.Fc+(1-fraction_a)*b.Fc)
end

function phase_match(a::ThermoPoint,b::ThermoPoint;mu_tolerance::Real=1e-4,energy_tolerance::Real=1e-5)
    isfinite(mu_tolerance) && mu_tolerance>0 && isfinite(energy_tolerance) && energy_tolerance>0 ||
        throw(ArgumentError("phase-match tolerances must be finite and positive"))
    mu_gap=abs(a.mu-b.mu)
    Fg_gap=abs(a.Fg-b.Fg)
    valid=a.chiN==b.chiN && a.phase!=b.phase && a.phi<b.phi && all(isfinite,(mu_gap,Fg_gap))
    mu_satisfied=valid && mu_gap<=mu_tolerance
    Fg_satisfied=valid && Fg_gap<=energy_tolerance
    (valid,mu_gap,Fg_gap,mu_satisfied,Fg_satisfied,satisfied=mu_satisfied&&Fg_satisfied)
end
