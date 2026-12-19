Base.@kwdef struct AB3BA3Model
    fA::Float64=.25
    alpha_BA3::Float64=1.0
    ds::Float64=.01
    mde::Symbol=:OSF
end

physical_key(m::AB3BA3Model)="AB3_BA3|fA=$(m.fA)|alpha=$(m.alpha_BA3)|C=1|segments=A,B"
model_key(m::AB3BA3Model)="$(physical_key(m))|ds=$(m.ds)|mde=$(m.mde)"
mde_algorithm(name::Symbol)=name==:OSF ? JP.OSF : name==:RQM4 ? JP.RQM4 :
    throw(ArgumentError("unsupported MDE algorithm $name; choose OSF or RQM4"))

function build_system(phi,chiN,m::AB3BA3Model)
    A,B=KuhnSegment(:A),KuhnSegment(:B)
    e1,e2=BranchPoint(:AB3_branch),BranchPoint(:BA3_branch)
    AB3=BlockCopolymer(:AB3,[
        PolymerBlock(:A,A,m.fA,FreeEnd(:A_free),e1),
        PolymerBlock(:B1,B,(1-m.fA)/3,e1,FreeEnd(:B1_free)),
        PolymerBlock(:B2,B,(1-m.fA)/3,e1,FreeEnd(:B2_free)),
        PolymerBlock(:B3,B,(1-m.fA)/3,e1,FreeEnd(:B3_free))])
    BA3=BlockCopolymer(:BA3,[
        PolymerBlock(:B,B,1-m.fA,FreeEnd(:B_free),e2),
        PolymerBlock(:A1,A,m.fA/3,e2,FreeEnd(:A1_free)),
        PolymerBlock(:A2,A,m.fA/3,e2,FreeEnd(:A2_free)),
        PolymerBlock(:A3,A,m.fA/3,e2,FreeEnd(:A3_free))])
    PolymerSystem([Component(BA3,m.alpha_BA3,phi),Component(AB3,1.,1-phi)],Dict(Set([:A,:B])=>chiN))
end

function phase_lattice(phase,cell)
    phase==:GYR && return BravaisLattice(UnitCell(Cubic(),only(cell)),230)
    phase==:LAM && return BravaisLattice(UnitCell(only(cell)),2)
    phase==:HEX && return BravaisLattice(UnitCell(Hexagonal2D(),only(cell)),17)
    phase==:Sigma && return BravaisLattice(UnitCell(Tetragonal(),cell...),136)
    throw(ArgumentError("unsupported phase $phase"))
end
