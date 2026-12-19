module HCTLearner

# Reduced Hsieh–Clough–Tocher elements use the value and both derivatives at each vertex.

using LinearAlgebra, DelaunayTriangulation, Random
import ..Ternary: AbstractSurface, ThermoPoint, CEValues, physical_composition,
    select_model_labels, surface_value, in_support

export HCTSurface, HCTPatch, patch_value, surface_value, in_support

const POWERS=((0,0),(1,0),(0,1),(2,0),(1,1),(0,2),(3,0),(2,1),(1,2),(0,3))
const REFERENCE_VERTICES=([0.,0.],[1.,0.],[0.,1.])
const CENTER=[1/3,1/3]
const TOPOLOGY_SCALE=1e12

basis(p)=[p[1]^i*p[2]^j for (i,j) in POWERS]
derivative(p,k)=[k==1 ? (i==0 ? 0.0 : i*p[1]^(i-1)*p[2]^j) :
    (j==0 ? 0.0 : j*p[1]^i*p[2]^(j-1)) for (i,j) in POWERS]
directional(p,d)=d[1]*derivative(p,1)+d[2]*derivative(p,2)

struct HCTPatch
    vertices::Vector{Vector{Float64}}
    vertex_values::Vector{Float64}
    vertex_gradients::Vector{Vector{Float64}}
    origin::Vector{Float64}
    B::Matrix{Float64}
    inverse_B::Matrix{Float64}
    coefficients::Matrix{Float64} # 10 monomials × 3 pieces; piece i is opposite vertex i
    base_value::Float64
    base_gradient::Vector{Float64}
    rank::Int
    scaled_condition::Float64
    scaled_residual::Float64
end

function HCTPatch(vertices,values,gradients)
    length(vertices)==length(values)==length(gradients)==3 || error("three vertex Hermite data required")
    v=[Float64.(collect(p)) for p in vertices]
    g=[Float64.(collect(p)) for p in gradients]
    all(length(p)==2 && all(isfinite,p) for p in vcat(v,g)) && all(isfinite,values) || error("invalid Hermite data")
    B=hcat(v[2]-v[1],v[3]-v[1])
    abs(det(B))>100eps(Float64)*opnorm(B)^2 || error("numerically degenerate HCT macro triangle")
    inverse_B=inv(B)
    f0=Float64(values[1]); g0=copy(g[1])
    f=[values[i]-f0-dot(g0,v[i]-v[1]) for i in 1:3]
    dg=[g[i]-g0 for i in 1:3]
    A=zeros(33,30); rhs=zeros(33); row=0
    function constraint!(piece,p,kind,target;other=0,direction=nothing)
        row+=1
        coeff=kind==:value ? basis(p) : kind==:x ? derivative(p,1) : kind==:y ? derivative(p,2) : directional(p,direction)
        A[row,10(piece-1)+1:10piece].=coeff
        other==0 || (A[row,10(other-1)+1:10other].=-coeff)
        rhs[row]=target
    end
    for i in 1:3
        j,k=filter(!=(i),1:3)
        radial=CENTER-REFERENCE_VERTICES[i]
        n=[-radial[2],radial[1]]; n/=norm(n)
        for t in (0.,1/3,2/3,1.)
            p=(1-t)*REFERENCE_VERTICES[i]+t*CENTER
            constraint!(j,p,:value,0.;other=k)
        end
        for t in (0.,.5,1.)
            p=(1-t)*REFERENCE_VERTICES[i]+t*CENTER
            constraint!(j,p,:direction,0.;other=k,direction=n)
        end
    end
    for i in 1:3
        piece=mod1(i+1,3); ref_gradient=B'*dg[i]
        constraint!(piece,REFERENCE_VERTICES[i],:value,f[i])
        constraint!(piece,REFERENCE_VERTICES[i],:x,ref_gradient[1])
        constraint!(piece,REFERENCE_VERTICES[i],:y,ref_gradient[2])
    end
    for i in 1:3
        j,k=filter(!=(i),1:3)
        edge=v[k]-v[j]; n=[-edge[2],edge[1]]; n/=norm(n)
        midpoint=(REFERENCE_VERTICES[j]+REFERENCE_VERTICES[k])/2
        constraint!(i,midpoint,:direction,dot((dg[j]+dg[k])/2,n);direction=inverse_B*n)
    end
    row==33 || error("HCT constraint count mismatch")
    scales=[norm(view(A,i,:)) for i in axes(A,1)]
    scaled=A./scales; target=rhs./scales
    singular=svdvals(scaled)
    rank=sum(singular .> 100eps(Float64)*maximum(singular))
    rank==30 || error("rank-deficient HCT constraints: rank=$rank")
    coeff=qr(scaled,ColumnNorm())\target
    residual=norm(scaled*coeff-target,Inf)/max(1.,norm(target,Inf))
    residual<1e-10 || error("inconsistent HCT solve: residual=$residual")
    HCTPatch(v,Float64.(values),g,v[1],B,inverse_B,reshape(coeff,10,3),f0,g0,rank,first(singular)/last(singular),residual)
end

function edge_trace(patch,i,p)
    j,k=filter(!=(i),1:3)
    edge=patch.vertices[k]-patch.vertices[j]; L=norm(edge); tangent=edge/L
    normal=[-tangent[2],tangent[1]]
    t=clamp(dot(p-patch.vertices[j],edge)/L^2,0.,1.)
    f0=patch.vertex_values[j]; f1=patch.vertex_values[k]
    g0=patch.vertex_gradients[j]; g1=patch.vertex_gradients[k]
    d0=L*dot(g0,tangent); d1=L*dot(g1,tangent)
    f=(2t^3-3t^2+1)*f0+(t^3-2t^2+t)*d0+(-2t^3+3t^2)*f1+(t^3-t^2)*d1
    tangential=((6t^2-6t)*f0+(3t^2-4t+1)*d0+(-6t^2+6t)*f1+(3t^2-2t)*d1)/L
    normal_derivative=(1-t)*dot(g0,normal)+t*dot(g1,normal)
    g=tangential*tangent+normal_derivative*normal
    CEValues(f,(g[1],g[2]))
end

function patch_value(patch::HCTPatch,phi;piece=nothing)
    p=Float64.(collect(phi)); uv=patch.inverse_B*(p-patch.origin)
    bary=(1-uv[1]-uv[2],uv[1],uv[2])
    if isnothing(piece)
        vertex=findfirst(v->v==p,patch.vertices)
        vertex===nothing || return CEValues(patch.vertex_values[vertex],Tuple(patch.vertex_gradients[vertex]))
        edge=argmin(abs.(bary))
        if abs(bary[edge])<=64eps(Float64) && minimum(bary)>=-64eps(Float64)
            return edge_trace(patch,edge,p)
        end
    end
    chosen=isnothing(piece) ? argmin(bary) : piece
    chosen in 1:3 || error("invalid HCT subtriangle")
    c=view(patch.coefficients,:,chosen)
    f=patch.base_value+dot(patch.base_gradient,p-patch.origin)+dot(c,basis(uv))
    ref_gradient=[dot(c,derivative(uv,1)),dot(c,derivative(uv,2))]
    g=patch.base_gradient+patch.inverse_B'*ref_gradient
    CEValues(f,(g[1],g[2]))
end

struct HCTSurface{T} <: AbstractSurface
    phase::Symbol
    points::Vector{NTuple{2,Float64}}
    point_ids::Vector{String}
    mesh::T
    triangles::Vector{NTuple{3,Int}}
    triangle_indices::Dict{NTuple{3,Int},Int}
    patches::Vector{HCTPatch}
    discarded_degenerate_triangles::Vector{NTuple{3,Int}}
    mirror::Bool
end

triangle_key(t)=Tuple(sort(collect(t)))

function HCTSurface(points::Vector{ThermoPoint};mirror=false,minimum_spacing=0.,
    gradient_merge_tolerance=Inf,energy_merge_tolerance=Inf)
    labels=select_model_labels(points;minimum_spacing,gradient_merge_tolerance,energy_merge_tolerance)
    length(labels)>=3 || error("at least three independent HCT labels required")
    all(p->physical_composition(p.phi),labels) || error("HCT label outside physical simplex")
    sort!(labels;by=p->p.phi)
    xy=[p.phi for p in labels]
    rank(hcat([p[1]-xy[1][1] for p in xy],[p[2]-xy[1][2] for p in xy]);atol=1e-12)==2 || error("HCT labels are collinear")
    topology=round.([getindex.(xy,1)';getindex.(xy,2)'].*TOPOLOGY_SCALE)
    maximum(abs,topology)<2.0^53 || error("topology coordinates exceed exact Float64 integer range")
    length(Set(Tuple(topology[:,i]) for i in axes(topology,2)))==length(labels) ||
        error("distinct retained labels collide on topology grid; no labels silently removed")
    mesh=triangulate(topology;rng=Xoshiro(0))
    all_triangles=sort(NTuple{3,Int}[Tuple(Int.(triangle_vertices(t))) for t in each_solid_triangle(mesh)];by=triangle_key)
    is_regular(t)=begin
        B=hcat(collect(xy[t[2]]).-xy[t[1]],collect(xy[t[3]]).-xy[t[1]])
        abs(det(B))>100eps(Float64)*opnorm(B)^2
    end
    all(is_regular,all_triangles) || error("physical HCT triangle remains degenerate after topology construction")
    triangles=all_triangles
    Set(Iterators.flatten(triangles))==Set(eachindex(labels)) || error("topology omitted a retained Hermite vertex")
    discarded=NTuple{3,Int}[]
    patches=[HCTPatch([xy[i] for i in t],[labels[i].Fc for i in t],[labels[i].mu for i in t]) for t in triangles]
    HCTSurface(first(labels).phase,xy,[p.id for p in labels],mesh,triangles,
        Dict(triangle_key(t)=>i for (i,t) in enumerate(triangles)),patches,discarded,mirror)
end

canonical(s::HCTSurface,phi)=s.mirror && phi[1]>phi[2] ? ((phi[2],phi[1]),true) : ((phi[1],phi[2]),false)
function macro_index(s::HCTSurface,p)
    all(isfinite,p) || return nothing
    t=find_triangle(s.mesh,Tuple(collect(p).*TOPOLOGY_SCALE);rng=Xoshiro(0))
    index=DelaunayTriangulation.is_ghost_triangle(t) ? nothing : get(s.triangle_indices,triangle_key(triangle_vertices(t)),nothing)
    physical_contains(i)=!DelaunayTriangulation.is_outside(
        DelaunayTriangulation.point_position_relative_to_triangle(s.patches[i].vertices...,p))
    if !isnothing(index) && physical_contains(index)
        return index
    end
    findfirst(physical_contains,eachindex(s.patches))
end

function in_support(s::HCTSurface,phi)
    physical_composition(phi) || return false
    p,_=canonical(s,phi)
    !isnothing(macro_index(s,p))
end

function surface_value(s::HCTSurface,phi)
    p,swapped=canonical(s,phi)
    index=macro_index(s,p)
    isnothing(index) && throw(DomainError(phi,"outside the HCT interpolation domain"))
    v=patch_value(s.patches[index],p)
    swapped ? CEValues(v.Fc,reverse(v.mu)) : v
end

end # module
