struct Seed
    phase::Symbol
    chiN::Float64
    phi::Union{Float64,NTuple{2,Float64}}
    cell::Vector{Float64}
    fields::String
end

mutable struct Oracle
    seeds::Vector{Seed}
    directory::String
    cache::Dict{Tuple,Any}
    calls::Int
    field_evaluations::Int
    history::Vector{NamedTuple}
end

Oracle(seeds, directory=mktempdir()) =
    Oracle(collect(seeds), abspath(directory), Dict{Tuple,Any}(), 0, 0, NamedTuple[])

function query!(compute, o::Oracle, key)
    get!(o.cache, key) do
        compute(length(o.cache)+1)
    end
end

# The termination test uses actual CE labels, including for trial states in a line search.
struct Matched <: Exception
    points
end
function accept!(o, points, gap; stop=true)
    push!(o.history, (; points, gap.mu_gap, gap.Fg_gap, o.calls, o.field_evaluations))
    stop && gap.satisfied && throw(Matched(points))
end

function solve_until_match(f, o)
    first_row = length(o.history) + 1
    first_call, first_eval = o.calls, o.field_evaluations
    result = try
        f()
        nothing
    catch e
        e isa Matched || rethrow()
        e.points
    end
    (; points=result, converged=!isnothing(result), calls=o.calls-first_call,
       field_evaluations=o.field_evaluations-first_eval, history=o.history[first_row:end])
end

function minimize_scft!(o, phase, chiN, phi, system, lattice, settings; align=nothing)
    s = settings
    candidates = filter(x -> x.phase == phase, o.seeds)
    isempty(candidates) && error("Supply a field seed for $phase")
    seed = argmin(x -> (abs(x.chiN-chiN), sum(abs2, x.phi .- phi)), candidates)
    lat = lattice(phase, seed.cell)
    grid = isnothing(s.grid) ? Tuple(JP.best_N_fft(x; maxΔx=.15, pow2=false)
        for x in Scattering.edges(JP.unitcell(lat))) : s.grid
    arrays = h5open(seed.fields, "r") do io
        Dict(:A=>read(io,"wA"), :B=>read(io,"wB"), :η=>read(io,"eta"))
    end
    if s.ternary
        offset = sum(arrays[:η])/length(arrays[:η])
        for field in values(arrays)
            field .-= offset
        end
    end
    for (k,v) in arrays
        size(v) == grid || (arrays[k] = JP.resample(v,grid))
    end
    isnothing(align) || (arrays = align(arrays,lat))
    fixed = Anderson(SD(s.step); m=s.m, warmup=s.warmup, αw=s.warm_step)
    field = JP.AuxiliaryField(zeros(grid),lat,:A)
    scft = JP.NoncyclicChainSCFT(system,field,.01; mde=JP.OSF, updater=fixed,
        symmetrize=!isnothing(align), use_dct=false, use_cfft=false, init=:none)
    JP.initialize!(scft,[arrays[f.specie] for f in scft.wfields])
    fields = s.anderson ? Anderson(SD(.2);m=s.m,warmup=0,αw=.2) : SD(s.ternary ? .1 : .2)
    cell = VariableCell(BB(.2;α=.2),fields;block=s.block)
    o.calls += 1
    mkpath(o.directory)
    work = mktempdir(o.directory)
    for (stage,updater) in ((:fixed,fixed),(:cell,cell))
        dir = joinpath(work,string(stage))
        mkpath(dir)
        cfg = JP.Config(io=JP.IOConfig(base_dir=dir,verbosity=1,display_interval=10,save_interval=25),
            scft=JP.SCFTConfig(tolmode=:F,tol=1e-6,maxtol=1e-5,
                max_iter=stage==:fixed ? (s.ternary ? 2000 : 1500) : 600,
                maxtime=s.ternary ? (stage==:fixed ? 600. : 900.) : 1800.,
                maxΔx=.15,pow2Nx=false,relative=true,norm=:norm2,norm2=:mean),
            cellopt=JP.CellOptConfig(changeNx=true,tol_stress=1e-5))
        controls = JP.default_iteration_controls(updater,cfg)
        if stage == :fixed
            status = JP.solve!(scft,updater,cfg;controls)
        else
            if s.ternary
                for i in eachindex(controls)
                    c = controls[i]
                    c isa JP.ThresholdStress && (controls[i] = MinimumCellCycles(c,4))
                end
            end
            status,scft = JP.cell_solve!(scft,updater,cfg;controls)
        end
        status isa JP.Successful || error("SCFT did not converge at $phase, $phi")
        o.field_evaluations += last(updater.evals)
    end
    density = first(scft.ϕfields).data
    norm(density .- sum(density)/length(density))/sqrt(length(density)) > 1e-4 ||
        error("Uniform state on the $phase branch")
    push!(o.seeds,Seed(phase,chiN,phi,collect(JP.distinct_cell_variables(scft)),
                      joinpath(work,"cell","fields.h5")))
    scft
end
