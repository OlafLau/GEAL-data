const BRANCHES = (LH=(:LAM,:HEX), LD=(:LAM,:DIS), HD=(:HEX,:DIS),
                  HF=(:HEX,:FCC), FD=(:FCC,:DIS), LHD=(:LAM,:HEX,:DIS),
                  LDD=(:LAM,:DIS,:DIS), HFD=(:HEX,:FCC,:DIS))

# Canonical field form of the interaction energy for A/B/AB.
function canonical_energy(scft)
    w = Dict(f.specie=>f.data for f in scft.wfields)
    a,b,chiN = w[:A],w[:B],MODEL.chiN
    hw = chiN/4 .- (a.+b)./2 .+ (a.-b).^2 ./ (4chiN)
    JP.F_ig(scft)+JP.Hs(scft)+sum(hw)/length(hw)
end

function evaluate!(o,phase,phi)
    x = (Float64(phi[1]),Float64(phi[2]))
    query!(o,(MODEL.chiN,phase,x)) do id
        q = ThermoQuery(id,phase,x)
        phase==:DIS && return ThermoPoint(q,dis_values(x))
        s = (;ternary=true,grid=nothing,m=15,step=.1,warmup=50,warm_step=.1,
             anderson=false,block=20)
        scft = minimize_scft!(o,phase,MODEL.chiN,x,build_system(x),phase_lattice,s)
        mu = JP.μ̃s(scft)
        ThermoPoint(q,CEValues(canonical_energy(scft),(mu[1],mu[2])))
    end
end

function initial_pool!(o, grids)
    Dict(p=>ThermoPoint[evaluate!(o,p,x) for x in coordinates]
         for (p,coordinates) in pairs(grids) if p!=:DIS)
end

function tolerances(branch,fixed)
    branch==:LD && return (5e-5,2.5e-5)
    branch==:LHD && return (2e-5,1e-6)
    branch==:LDD && return (1e-3,1e-4)
    if fixed isa FixedComposition
        branch==:LH && fixed.component==2 && .288<=fixed.value<=.468 && return (1e-3,1e-4)
        branch==:HD && fixed.value==.195 && return (1e-3,1e-4)
    end
    (1e-3,5e-4)
end

function scan_constraint(branch,value)
    component = branch in (:LH,:HF) ? 2 : 1
    FixedComposition(1,component,value)
end

function predict(labels, branch, guess; fixed=nothing, spacing=branch==:LHD ? 1e-5 : 1e-4, mu_tol=1e-3,
                 root_tol=1e-8, alternatives=[], learner=:hct)
    fit = learner==:hct ? HCTLearner.HCTSurface : learner==:bchs ? BCHSSurface : error("Unknown learner")
    surfaces = map(BRANCHES[branch]) do p
        p==:DIS ? ExactSurface(:DIS,dis_values) :
            fit(labels[p];minimum_spacing=spacing,gradient_merge_tolerance=mu_tol,
                        energy_merge_tolerance=1e-6)
    end
    root = predict_coexistence(surfaces,guess;fixed,root_tolerance=root_tol,root_iterations=branch==:LHD ? 500 : 250,
        symmetry=branch==:LDD ? :AB_central : :none,alternative_guesses=alternatives)
    isnothing(root.coordinates) && error("No common plane inside the sampled domains")
    root.coordinates
end

# Keep a distinct label pool for each continuation branch.
function active!(o,labels,branch,guess;fixed=nothing,rounds=30,spacing=branch==:LHD ? 1e-5 : 1e-4,
                 tol=tolerances(branch,fixed),root_tol=1e-8,alternatives=[],learner=:hct)
    phases = BRANCHES[branch]
    solve_until_match(o) do
        for k in 1:rounds
            coords = predict(labels,branch,guess;fixed,spacing,mu_tol=tol[1],root_tol,alternatives,learner)
            points = [evaluate!(o,p,x) for (p,x) in zip(phases,coords)]
            for v in points
                v.phase==:DIS || upsert_label!(labels[v.phase],v)
            end
            gap = phase_match(points;mu_tolerance=tol[1],energy_tolerance=tol[2])
            accept!(o,points,gap)
            guess = coords
        end
    end
end

function scan!(o,pool,branch,guess,values;options...)
    labels = deepcopy(pool)
    results = NamedTuple[]
    for value in values
        fixed = value isa Number ? scan_constraint(branch,value) : value
        result = active!(o,labels,branch,guess;fixed,options...)
        push!(results,(;fixed,result...))
        result.converged || break
        guess = getproperty.(result.points,:phi)
    end
    results
end
