const MU_TOL, FG_TOL = 1e-3, 1e-4

eval_phase!(o,phase,x,role=:candidate) = evaluate!(o,phase,x)
function record_state!(o,coords,vals;role=:candidate,check_stop=true)
    gap = phase_match(vals;mu_tolerance=MU_TOL,energy_tolerance=FG_TOL)
    accept!(o,vals,gap;stop=check_stop)
    gap.mu_gap,gap.Fg_gap,getproperty.(vals,:Fg)
end

function newton!(o,branch,initial,mode;step=1e-3)
    phases = BRANCHES[branch]
    fixed = length(phases)==2 ? FixedComposition(1,2,initial[1][2]) : nothing
    pack,unpack = _coordinate_maps(length(phases),fixed)
    function residual(x;candidate=false)
        coords = unpack(x)
        points = [evaluate!(o,p,c) for (p,c) in zip(phases,coords)]
        candidate && record_state!(o,coords,points)
        a = first(points)
        r = Float64[]
        for b in points[2:end]
            append!(r,((b.mu[1]-a.mu[1])/MU_TOL,(b.mu[2]-a.mu[2])/MU_TOL,(b.Fg-a.Fg)/FG_TOL))
        end
        r
    end
    function f!(r,x)
        r .= residual(x;candidate=true)
        nothing
    end
    function j!(J,x)
        base = residual(x)
        for j in eachindex(x)
            xp,xm = copy(x),copy(x)
            xp[j] += step
            xm[j] -= step
            plus = residual(xp)
            J[:,j] .= mode==:forward ? (plus.-base)./step : (plus.-residual(xm))./(2step)
        end
        nothing
    end
    sol = NLsolve.nlsolve(f!,j!,pack(initial);method=:trust_region,factor=1.,autoscale=true,
        ftol=1.,xtol=0.,iterations=length(phases)==2 ? 20 : 25)
    residual(sol.zero;candidate=true)
end

# The midpoint fixes the overall composition. Both phase compositions may move.
function run_ge_lbfgs!(ctx, p1_init, p2_init; fd_step = 1e-4)
    phi0 = 0.5 .* (p1_init .+ p2_init)
    x0 = [p1_init[1], p1_init[2], 0.5]
    lo = [max(1e-4, p1_init[1] - 0.05), max(1e-4, p1_init[2] - 0.05), 0.1]
    hi = [min(0.99, p1_init[1] + 0.05), min(0.99, p1_init[2] + 0.05), 0.9]
    function eval_ge(x; check_stop = false, role = :fd)
        p1, v1 = (x[1], x[2]), x[3]
        p2 = ((phi0[1] - v1 * p1[1]) / (1 - v1), (phi0[2] - v1 * p1[2]) / (1 - v1))
        vlam = eval_phase!(ctx, :LAM, p1, role)
        vhex = eval_phase!(ctx, :HEX, p2, role)
        record_state!(ctx, [p1, p2], [vlam, vhex]; role, check_stop)
        v1 * vlam.Fc + (1 - v1) * vhex.Fc
    end
    function fg!(F, Ggrad, x)
        xb = collect(Float64, x)
        Gb = eval_ge(xb; check_stop = true, role = :candidate)
        if Ggrad !== nothing
            for j in 1:3
                xp = copy(xb); xp[j] = min(hi[j], xb[j] + fd_step)
                xm = copy(xb); xm[j] = max(lo[j], xb[j] - fd_step)
                Gp = eval_ge(xp)
                Gm = eval_ge(xm)
                Ggrad[j] = (Gp - Gm) / (xp[j] - xm[j])
            end
        end
        Gb
    end
    extended = p1_init[2] in (0.328,0.398)
    opt = Optim.optimize(Optim.only_fg!(fg!), lo, hi, x0,
        Fminbox(LBFGS(m = 10, linesearch = Optim.LineSearches.HagerZhang())),
        Optim.Options(g_abstol=1e-8, f_abstol=extended ? 1e-9 : 1e-7,
                      outer_iterations=extended ? 8 : 5, iterations=extended ? 60 : 20))
    eval_ge(Optim.minimizer(opt); check_stop = true, role = :final)
    "Optim returned"
end

# Match the phase chemical potentials inside the outer Brent search over mu_A.
function run_gce_brent!(ctx, p1_init, p2_init)
    phiB_lam = p1_init[2]
    lam_phiA_ref = Ref(p1_init[1])
    hex_phi_ref = Ref(collect(p2_init))
    samples = Dict{Float64,Float64}()
    function solve_at_muA(muA_target)
        # Reuse evaluated endpoints without changing the inner solvers' warm starts.
        haskey(samples, muA_target) && return samples[muA_target]
        s1 = NLsolve.nlsolve((r, x) -> begin
                v = eval_phase!(ctx, :LAM, (x[1], phiB_lam))
                r[1] = (v.mu[1] - muA_target) / (0.2MU_TOL)
            end, [lam_phiA_ref[]]; method = :trust_region, autodiff = :central,
            ftol = 1.0, iterations = 10, factor = 0.5)
        p1 = (s1.zero[1], phiB_lam)
        lam_phiA_ref[] = p1[1]
        v1 = eval_phase!(ctx, :LAM, p1)
        s2 = NLsolve.nlsolve((r, x) -> begin
                v = eval_phase!(ctx, :HEX, (x[1], x[2]))
                r[1] = (v.mu[1] - v1.mu[1]) / (0.2MU_TOL)
                r[2] = (v.mu[2] - v1.mu[2]) / (0.2MU_TOL)
            end, copy(hex_phi_ref[]); method = :trust_region, autodiff = :central,
            ftol = 1.0, iterations = 12, factor = 0.5)
        p2 = (s2.zero[1], s2.zero[2])
        hex_phi_ref[] = collect(p2)
        v2 = eval_phase!(ctx, :HEX, p2)
        _, _, fgs = record_state!(ctx, [p1, p2], [v1, v2])
        samples[muA_target] = fgs[1] - fgs[2]
    end
    v1 = eval_phase!(ctx, :LAM, p1_init)
    v2 = eval_phase!(ctx, :HEX, p2_init)
    record_state!(ctx, [p1_init, p2_init], [v1, v2]; role = :initial)
    mu0 = 0.5 * (v1.mu[1] + v2.mu[1])
    a, b = mu0 - 0.02, mu0 + 0.02
    fa, fb = solve_at_muA(a), solve_at_muA(b)
    if fa * fb > 0
        a, b = mu0 - 0.05, mu0 + 0.05
        fa, fb = solve_at_muA(a), solve_at_muA(b)
    end
    fa * fb <= 0 || error("No grand-potential sign change in the search interval")
    root = Roots.find_zero(solve_at_muA, (a, b), Roots.Brent();
                           xatol=1e-12, xrtol=0., atol=0., rtol=0., maxevals=200)
    solve_at_muA(root)
end

include("InitialStates.jl")

function direct!(o,branch,method,initial)
    branch in (:LH,:LHD) || error("Select LH or LHD for the direct benchmark")
    length(initial)==length(BRANCHES[branch]) || error("One initial composition per phase required")
    solve_until_match(o) do
        method in (:forward,:central) && return newton!(o,branch,initial,method)
        branch==:LH && method==:brent && return run_gce_brent!(o,initial...)
        branch==:LH && method==:bfgs && return run_ge_lbfgs!(o,initial...)
        error("No $method benchmark for $branch")
    end
end
