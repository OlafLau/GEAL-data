const CASES = (
    sigma_hex = ((:Sigma,:HEX), [.2,.3,.4], [.29940957175041133,.34246243534195236]),
    hex_gyr   = ((:HEX,:GYR), [.8,.9,.999], [.8234294860881578,.8447425450512993]),
    gyr_lam   = ((:GYR,:LAM), [.8,.9,.999], [.9070930948298179,.9365025130643513]))
const GRIDS = (Sigma=(90,90,48), HEX=(24,24), GYR=(56,56,56), LAM=(28,))

function evaluate!(o, chiN, phase, phi)
    query!(o,(chiN,phase,phi)) do id
        s = (; ternary=false, grid=GRIDS[phase], m=20, warm_step=.2,
            step=phase==:LAM ? .1 : phase==:HEX ? .2 : .3,
            warmup=phase in (:LAM,:HEX) ? 50 : 20,
            anderson=phase!=:HEX, block=phase==:HEX ? 10 : 30)
        system = build_system(phi,chiN,AB3BA3Model())
        scft = minimize_scft!(o,phase,chiN,phi,system,phase_lattice,s;
            align=phase==:GYR ? _aligned_projected_fields : nothing)
        ThermoPoint(ThermoQuery(id,chiN,phase,phi),CEValues(JP.F(scft),first(JP.μ̃s(scft))))
    end
end

function initialize!(o, name, chiN)
    phases, grid, _ = CASES[name]
    [[evaluate!(o,chiN,p,x) for x in grid] for p in phases]
end

# Keep the latest measured energy and all measured slopes fixed during fitting.
function predict(labels, guess; energy_noise=1e-5)
    curves = map(enumerate(labels)) do (i,points)
        index = isnothing(guess) ? nothing : findfirst(p -> p.phi == guess[i],points)
        anchor = isnothing(index) ? last(points) : points[index]
        ref = anchor.chiN==33.4 && first(labels[1]).phase==:GYR && first(labels[2]).phase==:LAM
        samples = ref ? [ThermoPoint(ThermoQuery(p.id,p.chiN,p.phase,p.phi),
            CEValues(p.Fc-ideal(p.phi),p.mu-ideal_mu(p.phi))) for p in points] : points
        curve = iszero(energy_noise) ? hermite(samples) :
            noise_constrained_hermite(samples; energy_noise, anchor_point_id=anchor.id).curve
        ref ? IdealReferenceCurve(curve) : curve
    end
    x = supporting_tangent(curves...;guess).prediction
    isnothing(x) && error("No supporting common tangent in the sampled interval")
    x, curves
end

function active!(o, name; chiN=38., guess=chiN==38 ? CASES[name][3] : nothing,
                 rounds=9, energy_noise=1e-5, mu_tolerance=1e-4, energy_tolerance=1e-5)
    labels = initialize!(o,name,chiN)
    solve_until_match(o) do
        for k in 1:rounds
            x, _ = predict(labels,guess;energy_noise)
            points = map(labels,x) do branch,phi
                i = findfirst(p -> abs(p.phi-phi)<=1e-10,branch)
                if isnothing(i)
                    push!(branch,evaluate!(o,chiN,first(branch).phase,phi))
                    return last(branch)
                end
                branch[i]
            end
            accept!(o,points,phase_match(points...;mu_tolerance,energy_tolerance))
            guess = getproperty.(points,:phi)
        end
    end
end

function scan!(o, name, chi_values; guess=nothing, options...)
    results = NamedTuple[]
    for chiN in chi_values
        result = active!(o,name;chiN,guess,options...)
        push!(results,(;chiN,result...))
        result.converged || break
        guess = getproperty.(result.points,:phi)
    end
    results
end
