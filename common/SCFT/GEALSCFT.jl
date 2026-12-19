module GEALSCFT

using LinearAlgebra, HDF5, Optim, Polymer, Scattering, Polyorder
import Polyorder as JP
using Polyorder: SD, Anderson, VariableCell, BB
include("CellControl.jl")
include("Oracle.jl")

module Binary
using LinearAlgebra, NLsolve, Optim, Roots, Polymer, Scattering, Polyorder
import Polyorder as JP
using ..GEALSCFT: Oracle, query!, minimize_scft!, accept!, solve_until_match
const FFTW = JP.FFTW
include("binary/Model.jl")
include("binary/Alignment.jl")
include("binary/Thermodynamics.jl")
include("binary/Hermite.jl")
include("binary/SupportingTangent.jl")
include("binary/IdealReference.jl")
include("binary/ActiveLearning.jl")
include("binary/Direct.jl")
end

module Ternary
using LinearAlgebra, Random, NLsolve, Optim, Polymer, Scattering, Polyorder
using CubicHermiteSpline, DelaunayTriangulation
import Roots
import Polyorder as JP
using ..GEALSCFT: Oracle, query!, minimize_scft!, accept!, solve_until_match
include("ternary/Model.jl")
include("ternary/Thermodynamics.jl")
include("ternary/Hermite.jl")
include("ternary/HCT.jl")
include("ternary/Equilibrium.jl")
include("ternary/ActiveLearning.jl")
include("ternary/Direct.jl")
end

include("Drivers.jl")
export binary_scan, binary_benchmark, ternary_scan, ternary_benchmark
export Binary, Ternary, Seed, Oracle
end
