# Each direct method starts with its own copy of the same warm-start pool.
function binary_scan(seeds, name; chi_values=[38.,37.,36.,35.,34.,33.75,33.5,33.4])
    Binary.scan!(Oracle(copy(seeds)),name,chi_values;guess=Binary.CASES[name][3])
end

function binary_benchmark(seeds,name; coarse_seeds=seeds)
    results = Dict(:active=>Binary.active!(Oracle(copy(seeds)),name))
    for method in (:newton,:brent,:bfgs)
        pool = name==:gyr_lam && method==:brent ? coarse_seeds : seeds
        results[method] = Binary.direct!(Oracle(copy(pool)),name,method)
    end
    results
end

function ternary_scan(seeds,branch,values;pool=Ternary.initial_pool(),
                      guess=Ternary.BRANCH_STARTS[branch],options...)
    Ternary.scan!(Oracle(copy(seeds)),pool,branch,guess,values;options...)
end

function ternary_benchmark(seeds,branch;pool=Ternary.initial_pool())
    if branch==:LH
        starts = Ternary.LH_STARTS
        methods = (:forward,:central,:brent,:bfgs)
        active = ternary_scan(seeds,:LH,[x[1][2] for x in starts];pool,guess=first(starts))
    elseif branch==:LHD
        starts = [Ternary.LHD_START]
        methods = (:forward,:central)
        active = [Ternary.active!(Oracle(copy(seeds)),deepcopy(pool),branch,first(starts);
                                  tol=(1e-3,1e-4))]
    else
        error("Select LH or LHD")
    end
    direct = Dict(m=>[Ternary.direct!(Oracle(copy(seeds)),branch,m,x) for x in starts]
                  for m in methods)
    (;active,direct)
end
