const MODEL = (chiN=15.0, fA=0.5, alphaA=0.2, alphaB=0.2, C=1.0,
    component_order=("hA", "hB", "AB"), reference_component="AB")
const NUMERICS = (polyorder="0.31.1", mde="OSF", ds=0.01, changeNx=true, max_dx=0.15)
const PHASE_DIMENSION = Dict(:LAM=>1, :HEX=>2, :BCC=>3, :FCC=>3)
const SPACE_GROUP = Dict(:LAM=>2, :HEX=>17, :BCC=>229, :FCC=>225)
function build_system(phi::NTuple{2,<:Real})
    a,b=phi; ab=1-a-b
    all(isfinite,(a,b,ab)) && min(a,b,ab)>0 || throw(ArgumentError("SCFT compositions must lie in the open simplex"))
    ha=Component(homopolymer_chain(;label=:hA,segment=KuhnSegment(:A)),MODEL.alphaA,a)
    hb=Component(homopolymer_chain(;label=:hB,segment=KuhnSegment(:B)),MODEL.alphaB,b)
    diblock=Component(diblock_chain(;fA=MODEL.fA),1.0,ab)
    PolymerSystem([ha,hb,diblock],Dict(Set([:A,:B])=>MODEL.chiN))
end

function dis_values(phi;model=MODEL)
    model==MODEL || throw(ArgumentError("DIS model must match the frozen backend physical model"))
    length(phi)==2 || throw(ArgumentError("DIS requires (phiA,phiB)"))
    system=build_system((Float64(phi[1]),Float64(phi[2])))
    mus=JP.μ̃s_DIS(system)
    CEValues(JP.F_DIS(system),(Float64(mus[1]),Float64(mus[2])))
end

function phase_lattice(phase,cell)
    haskey(PHASE_DIMENSION,phase) && length(cell)==1 && isfinite(only(cell)) && only(cell)>0 ||
        throw(ArgumentError("unsupported phase or invalid conventional cell"))
    uc=phase==:LAM ? UnitCell(only(cell)) : phase==:HEX ? UnitCell(Hexagonal2D(),only(cell)) : UnitCell(Cubic(),only(cell))
    BravaisLattice(uc,SPACE_GROUP[phase])
end
