abstract type AbstractSurface end

struct ExactSurface{F} <: AbstractSurface
    phase::Symbol
    f::F
end
in_support(::ExactSurface,phi)=physical_composition(phi)
function surface_value(s::ExactSurface,phi)
    physical_composition(phi) || throw(DomainError(phi,"analytic branch outside composition simplex"))
    v=s.f((Float64(phi[1]),Float64(phi[2])))
    v isa CEValues || error("analytic surface must return CEValues")
    v
end

struct BCHSSurface{S} <: AbstractSurface
    phase::Symbol
    spline::S
    point_ids::Vector{String}
    mirror::Bool
    triangles::Vector{NTuple{3,Int}}
end

function upsert_label!(labels::Vector{ThermoPoint},p::ThermoPoint)
    i=findfirst(x->x.phase==p.phase && x.phi==p.phi,labels)
    if isnothing(i)
        push!(labels,p)
    elseif labels[i].accuracy==:coarse || p.accuracy==:strict
        labels[i]=p
    end
    labels
end

function select_model_labels(points;minimum_spacing=0.0,gradient_merge_tolerance=Inf,energy_merge_tolerance=Inf)
    isfinite(minimum_spacing) && minimum_spacing>=0 || error("invalid minimum model-label spacing")
    gradient_merge_tolerance>0 && energy_merge_tolerance>0 || error("invalid label merge tolerances")
    isempty(points) && return ThermoPoint[]
    all(p.phase==first(points).phase for p in points) || error("one physical phase per learner")
    labels=ThermoPoint[]
    for p in points
        upsert_label!(labels,p)
    end
    minimum_spacing==0 && return labels
    function priority(pair)
        i,p=pair
        m=match(r"_(\d+)$",p.id)
        serial=isnothing(m) ? i : parse(Int,m[1])
        (p.accuracy==:strict ? 1 : 0,p.owner=="initial" ? 0 : 1,serial,i)
    end
    ordered=sort(collect(enumerate(labels));by=priority,rev=true)
    selected=ThermoPoint[]
    for (_,p) in ordered
        redundant=any(selected) do q
            distance=sqrt(sum(abs2,p.phi.-q.phi))
            gradient_gap=maximum(abs(p.mu[i]-q.mu[i]) for i in 1:2)
            defect=abs(p.Fc-q.Fc-sum((p.mu[i]+q.mu[i])/2*(p.phi[i]-q.phi[i]) for i in 1:2))
            distance<minimum_spacing && gradient_gap<=gradient_merge_tolerance && defect<=energy_merge_tolerance
        end
        redundant || push!(selected,p)
    end
    selected
end

function BCHSSurface(points::Vector{ThermoPoint};mirror=false,minimum_spacing=0.0,
    gradient_merge_tolerance=Inf,energy_merge_tolerance=Inf)
    length(points)>=3 || throw(ArgumentError("at least three labels required for a surface"))
    phase=first(points).phase
    all(p->p.phase==phase,points) || error("one physical phase per learner")
    labels=select_model_labels(points;minimum_spacing,gradient_merge_tolerance,energy_merge_tolerance)
    length(labels)>=3 || error("not enough independent model labels after coalescing")
    sort!(labels;by=p->p.phi)
    x=[p.phi[1] for p in labels];y=[p.phi[2] for p in labels]
    rank(hcat(x.-x[1],y.-y[1]);atol=1e-12)==2 || error("initial labels are collinear")
    mesh=DelaunayTriangulation.triangulate([x';y'];rng=Xoshiro(0))
    spl=BivariateCHSInterpolation(x,y,[p.Fc for p in labels],
        [p.mu[1] for p in labels],[p.mu[2] for p in labels],mesh)
    tris=NTuple{3,Int}[Tuple(sort(collect(Int.(DelaunayTriangulation.triangle_vertices(t)))))
        for t in DelaunayTriangulation.each_solid_triangle(spl.triangles)]
    sort!(tris)
    BCHSSurface(phase,spl,[p.id for p in labels],mirror,tris)
end

_canonical(s::BCHSSurface,phi)=s.mirror && phi[1]>phi[2] ? ((phi[2],phi[1]),true) : ((phi[1],phi[2]),false)
function _triangle_at(s::BCHSSurface,p)
    located=DelaunayTriangulation.find_triangle(s.spline.triangles,p;rng=Xoshiro(0))
    if !DelaunayTriangulation.is_ghost_triangle(located)
        t=Tuple(sort(collect(Int.(DelaunayTriangulation.triangle_vertices(located)))))
        vertices=ntuple(k->(s.spline.x[t[k]],s.spline.y[t[k]]),3)
        l=CubicHermiteSpline.cartesian2baricentric(vertices,p...)
        minimum(abs,l)>1e-11 && return t
    end
    for t in s.triangles
        vertices=ntuple(k->(s.spline.x[t[k]],s.spline.y[t[k]]),3)
        l=CubicHermiteSpline.cartesian2baricentric(vertices,p...)
        all(isfinite,l) && minimum(l)>=-1e-12 && return t
    end
    nothing
end
function in_support(s::BCHSSurface,phi)
    physical_composition(phi) || return false
    p,_=_canonical(s,phi)
    !isnothing(_triangle_at(s,p))
end

function _value_in_triangle(s::BCHSSurface,p,t)
    spl=s.spline
    vertices=ntuple(k->(spl.x[t[k]],spl.y[t[k]]),3)
    l=CubicHermiteSpline.cartesian2baricentric(vertices,p...)
    a,b,c=CubicHermiteSpline.bchs_coefficients(l...,vertices)
    ax,bx,cx,ay,by,cy=CubicHermiteSpline.bchs_grad_coefficients(l...,vertices)
    value=sum(a[k]*spl.z[t[k]]+b[k]*spl.dzdx[t[k]]+c[k]*spl.dzdy[t[k]] for k in 1:3)
    gx=sum(ax[k]*spl.z[t[k]]+bx[k]*spl.dzdx[t[k]]+cx[k]*spl.dzdy[t[k]] for k in 1:3)
    gy=sum(ay[k]*spl.z[t[k]]+by[k]*spl.dzdx[t[k]]+cy[k]*spl.dzdy[t[k]] for k in 1:3)
    CEValues(value,(gx,gy))
end

function surface_value(s::BCHSSurface,phi)
    p,swapped=_canonical(s,phi)
    i=findfirst(j->s.spline.x[j]==p[1]&&s.spline.y[j]==p[2],eachindex(s.spline.x))
    if !isnothing(i)
        value=CEValues(s.spline.z[i],(s.spline.dzdx[i],s.spline.dzdy[i]))
        return swapped ? CEValues(value.Fc,reverse(value.mu)) : value
    end
    t=_triangle_at(s,p)
    isnothing(t) && throw(DomainError(phi,"outside the BCHS interpolation domain"))
    v=_value_in_triangle(s,p,t)
    swapped ? CEValues(v.Fc,reverse(v.mu)) : v
end
