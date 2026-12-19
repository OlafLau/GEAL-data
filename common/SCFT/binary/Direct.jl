# Newton steps are unbounded. Difference quotients are taken in composition space.
sigmoid(u) = u>=0 ? inv(1+exp(-u)) : exp(u)/(1+exp(u))
function newton!(state, initial, lo, hi, step)
    physical(u) = clamp.(lo .+ (hi.-lo).*sigmoid.(u),lo,hi)
    t = clamp.((initial.-lo)./(hi.-lo),eps(),1-eps())
    residual(a,b) = [(a.mu-b.mu)/1e-4,(a.Fg-b.Fg)/1e-5]
    function f!(r,u)
        r .= residual(state(physical(u))...)
        nothing
    end
    function j!(J,u)
        x = physical(u)
        for j in eachindex(x)
            xp,xm = copy(x),copy(x)
            xp[j] = x[j]+step > hi[j] ? x[j] : x[j]+step
            xm[j] = x[j]-step < lo[j] ? x[j] : x[j]-step
            rp = residual(state(xp;stop=false)...)
            rm = residual(state(xm;stop=false)...)
            p = sigmoid(u[j])
            J[:,j] .= (rp.-rm).*((hi[j]-lo[j])*p*(1-p)/(xp[j]-xm[j]))
        end
        nothing
    end
    sol = NLsolve.nlsolve(f!,j!,log.(t./(1 .-t));method=:trust_region,autoscale=true,
                          factor=1.,ftol=1.,xtol=0.,iterations=50)
    state(physical(sol.zero))
end

function bfgs!(state,initial,lo,hi,curves,ftol)
    phi0 = Roots.find_zero(x -> first(curve_value(curves[1],x))-first(curve_value(curves[2],x)),
                           Tuple(initial),Roots.Brent())
    hi[1],lo[2] = phi0-1e-10,phi0+1e-10
    function fg!(F,G,x)
        a,b = state(x)
        ge = gibbs_energy(a,b;phi0)
        secant = (b.Fc-a.Fc)/(b.phi-a.phi)
        if !isnothing(G)
            G[1] = ge.fraction_a*(a.mu-secant)
            G[2] = (1-ge.fraction_a)*(b.mu-secant)
        end
        isnothing(F) ? nothing : ge.F_GE
    end
    opt = Optim.optimize(Optim.only_fg!(fg!),lo,hi,initial,Optim.Fminbox(Optim.LBFGS()),
        Optim.Options(g_abstol=1e-8,x_abstol=0.,f_abstol=ftol,iterations=50,outer_iterations=50,
            outer_f_abstol=0.,outer_f_reltol=0.,outer_g_abstol=1e-8,successive_f_tol=0))
    state(Optim.minimizer(opt))
end

brent(f,interval) = Roots.find_zero(f,interval,Roots.Brent();xatol=1e-12,xrtol=0.,
                                    atol=0.,rtol=0.,maxevals=200)
struct Inverted <: Exception
    point::ThermoPoint
end

function invert!(o,branch,mu,preferred,tol)
    p = first(branch)
    known = sort([v for ((chi,phase,x),v) in o.cache if chi==p.chiN &&
        phase==p.phase && p.phi<=x<=last(branch).phi];by=v->v.phi)
    closest = argmin(v -> abs(v.mu-mu),known)
    abs(closest.mu-mu)<=tol && return closest
    intervals = [(a.phi,b.phi) for (a,b) in zip(known,known[2:end]) if (a.mu-mu)*(b.mu-mu)<0]
    ends = argmin(x -> (minimum(abs.(x .- preferred)),x[2]-x[1]),intervals)
    function equation(x)
        v = evaluate!(o,p.chiN,p.phase,x)
        abs(v.mu-mu)<=tol && throw(Inverted(v))
        v.mu-mu
    end
    try
        x = brent(equation,ends)
        v = evaluate!(o,p.chiN,p.phase,x)
        abs(v.mu-mu)<=tol || error("Chemical potential outside tolerance")
        v
    catch e
        e isa Inverted || rethrow()
        e.point
    end
end

function bracket(values)
    x = sort(collect(keys(values)))
    pairs = [(a,b) for (a,b) in zip(x,x[2:end]) if values[a]*values[b]<=0]
    isempty(pairs) ? nothing : argmin(p->p[2]-p[1],pairs)
end

function gce!(o,labels,initial,adaptive)
    mus = [getproperty.(b,:mu) for b in labels]
    low,high = maximum(minimum.(mus)),minimum(maximum.(mus))
    low < high || error("Disjoint chemical-potential ranges")
    preferred = adaptive ? [b[2].phi for b in labels] : copy(initial)
    values = Dict{Float64,Float64}()
    function difference(mu)
        get!(values,mu) do
            bounds = bracket(values)
            tol = !adaptive ? 2e-6 : isnothing(bounds) ? 1e-5 :
                clamp(.01*(bounds[2]-bounds[1]),2e-6,1e-5)
            points = map((b,x)->invert!(o,b,mu,x,tol),labels,preferred)
            gap(a,b) = grand_potential(a,mu)-grand_potential(b,mu)
            if tol>2e-6 && abs(gap(points...))<=2e-5
                points = map((b,p)->invert!(o,b,mu,p.phi,2e-6),labels,points)
            end
            preferred .= getproperty.(points,:phi)
            accept!(o,points,phase_match(points...))
            gap(points...)
        end
    end
    if adaptive
        for mu in range(low,high;length=3)
            difference(mu)
            isnothing(bracket(values)) || break
        end
    else
        neighbours = map(labels,initial) do b,x
            j = searchsortedfirst(getproperty.(b,:phi),x)
            extrema(p.mu for p in b[max(j-1,1):min(j+(b[j].phi==x),length(b))])
        end
        a,b = maximum(first.(neighbours)),minimum(last.(neighbours))
        a<b || ((a,b)=(low,high))
        nodes = sort(unique(filter(x->low<=x<=high,vcat(mus...))))
        while true
            difference(a)
            difference(b)
            !isnothing(bracket(values)) && break
            a==low && b==high && break
            a = maximum(filter(x->x<a,nodes);init=low)
            b = minimum(filter(x->x>b,nodes);init=high)
        end
    end
    interval = bracket(values)
    isnothing(interval) && error("No sign change in the grand-potential difference")
    difference(brent(difference,interval))
end

function direct!(o,name,method;chiN=38.,guess=CASES[name][3])
    labels = initialize!(o,name,chiN)
    initial,curves = predict(labels,guess)
    lo,hi = [first(b).phi for b in labels],[last(b).phi for b in labels]
    function state(x;stop=true)
        points = [evaluate!(o,chiN,p,v) for (p,v) in zip(CASES[name][1],x)]
        accept!(o,points,phase_match(points...);stop)
        points
    end
    solve_until_match(o) do
        method==:newton && return newton!(state,initial,lo,hi,name==:hex_gyr ? 5e-4 : 1e-3)
        method==:brent && return gce!(o,labels,initial,name==:gyr_lam)
        method==:bfgs && return bfgs!(state,initial,lo,hi,curves,name==:gyr_lam ? 1e-6 : 1e-7)
        error("Unknown binary solver $method")
    end
end
