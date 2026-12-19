module Blackboxs

using Roots

export evaluate_fh_blackbox, fh_free_energy, fh_chemical_potential, fh_spinodals
export generate_initial_points_from_spinodal

function fh_free_energy(ϕA::Real, αA::Real, αB::Real, χN::Real)
    pA = clamp(ϕA, 1e-15, 1.0 - 1e-15)
    pB = 1.0 - pA
    return (pA * log(pA)) / αA + (pB * log(pB)) / αB + χN * pA * pB
end

function fh_chemical_potential(ϕA::Real, αA::Real, αB::Real, χN::Real)
    pA = clamp(ϕA, 1e-15, 1.0 - 1e-15)
    pB = 1.0 - pA
    return (1.0 + log(pA)) / αA - (1.0 + log(pB)) / αB + χN * (1.0 - 2.0 * pA)
end

function fh_spinodals(αA::Real, αB::Real, χN::Real)
    d2F(p) = 1.0 / (αA * p) + 1.0 / (αB * (1.0 - p)) - 2.0 * χN

    rts = find_zeros(d2F, 1e-6, 1.0 - 1e-6)
    return rts
end

# Place initial samples outside the spinodal interval.
function generate_initial_points_from_spinodal(params; buffer=1e-4)
    rts = fh_spinodals(params.αA, params.αB, params.χN)

    if isempty(rts) || length(rts) < 2
        @warn "Using the default grid because two spinodals were not found."
        return ([buffer, 0.1, 0.2], [0.8, 0.9, 1.0 - buffer])
    end

    min_s = minimum(rts)
    max_s = maximum(rts)

    phi_initial_a = collect(range(buffer, min_s, length=4))
    phi_initial_b = collect(range(max_s, 1.0 - buffer, length=4))

    return (phi_initial_a, phi_initial_b)
end

# Return canonical energies, chemical potentials and grand potentials.
function evaluate_fh_blackbox(ϕ_points::AbstractVector{<:Real}, params)
    N = length(ϕ_points)
    Fc_vals = zeros(N)
    mu_vals = zeros(N)
    Fg_vals = zeros(N)

    αA = params.αA
    αB = params.αB
    χN = params.χN

    for i in 1:N
        ϕ = ϕ_points[i]
        fc = fh_free_energy(ϕ, αA, αB, χN)
        mu = fh_chemical_potential(ϕ, αA, αB, χN)
        fg = fc - mu * ϕ

        Fc_vals[i] = fc
        mu_vals[i] = mu
        Fg_vals[i] = fg
    end

    return Fc_vals, mu_vals, Fg_vals
end

end
