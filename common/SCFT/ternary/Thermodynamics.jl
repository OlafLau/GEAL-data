physical_composition(phi) = length(phi)==2 && all(isfinite,phi) &&
    phi[1]>0 && phi[2]>0 && phi[1]+phi[2]<1

struct ThermoQuery
    id::String
    phase::Symbol
    phi::NTuple{2,Float64}
    accuracy::Symbol
    function ThermoQuery(id,phase,phi,accuracy=:strict)
        name=string(id)
        !isempty(name) && occursin(r"^[A-Za-z0-9_-]+$",name) || throw(ArgumentError("invalid query id"))
        phase in (:LAM,:HEX,:BCC,:FCC,:DIS,:GYR,:DD) || throw(ArgumentError("unsupported phase"))
        physical_composition(phi) || throw(DomainError(phi,"composition must be interior to the simplex"))
        accuracy in (:coarse,:strict) || throw(ArgumentError("unknown accuracy tier"))
        new(name,Symbol(phase),(Float64(phi[1]),Float64(phi[2])),Symbol(accuracy))
    end
end

struct CEValues
    Fc::Float64
    mu::NTuple{2,Float64}
    function CEValues(Fc,mu)
        length(mu)==2 && all(isfinite,(Fc,mu...)) || throw(ArgumentError("CE requires finite F and two effective chemical potentials"))
        new(Float64(Fc),(Float64(mu[1]),Float64(mu[2])))
    end
end

struct ThermoPoint
    id::String
    phase::Symbol
    phi::NTuple{2,Float64}
    accuracy::Symbol
    Fc::Float64
    mu::NTuple{2,Float64}
    Fg::Float64
    directory::String
    owner::String
end
ThermoPoint(q::ThermoQuery,v::CEValues,directory="";owner="unassigned") =
    ThermoPoint(q.id,q.phase,q.phi,q.accuracy,v.Fc,v.mu,v.Fc-dot(q.phi,v.mu),String(directory),String(owner))
grand_potential(p::ThermoPoint,mu=p.mu)=p.Fc-dot(p.phi,mu)

function phase_match(points;mu_tolerance=1e-3,energy_tolerance=1e-4,separation_tolerance=1e-8)
    length(points) in (2,3) || throw(ArgumentError("two or three endpoints required"))
    mu_tolerance>0 && energy_tolerance>0 || throw(ArgumentError("positive tolerances required"))
    mu_gaps=[maximum(abs(a.mu[i]-b.mu[i]) for a in points for b in points) for i in 1:2]
    Fg_gap=maximum(abs(a.Fg-b.Fg) for a in points for b in points)
    separated=all(norm(collect(points[i].phi).-collect(points[j].phi))>separation_tolerance
        for i in 1:length(points)-1 for j in i+1:length(points))
    valid=separated && all(p->p.accuracy==:strict && physical_composition(p.phi),points)
    (;valid,mu_A_gap=mu_gaps[1],mu_B_gap=mu_gaps[2],mu_gap=maximum(mu_gaps),Fg_gap,
      satisfied=valid && maximum(mu_gaps)<=mu_tolerance && Fg_gap<=energy_tolerance)
end
