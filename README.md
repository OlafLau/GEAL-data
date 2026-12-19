# GEAL-data

Data and code for *Accelerating Phase Equilibrium Calculations for Multi-Component Polymer Systems with Gradient-Enhanced Active Learning*.

- `data/analytical/` contains the Flory–Huggins benchmarks.
- `data/binary/` contains SCFT data for the AB₃/BA₃ blend. The composition variable is the BA₃ volume fraction.
- `data/ternary/` contains SCFT data for the symmetric A/B/AB blend. L, H, F and D denote LAM, HEX, FCC and DIS. Symmetry-related tie lines are stored once.

## Plotting

Use Python 3.10 or later. The plots are written to `plots/`.

```sh
python -m pip install -r requirements.txt
python scripts/plot.py
```

## Julia

The analytical active-learning example uses [CubicHermiteSpline.jl](https://github.com/liuyxpp/CubicHermiteSpline.jl). The SCFT calculations used [Polyorder.jl](https://www.yxliu.group/Polyorder.jl/dev/) v0.31.1.

```sh
cd common/JuSurrogate
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. binary.jl
```

## Ordered-phase SCFT

`common/SCFT/GEALSCFT.jl` loads the Julia modules. The entry points in `Drivers.jl` accept phase-specific field seeds. Each `Seed` specifies the phase, χN, composition, cell lengths and a Polyorder HDF5 file containing `wA`, `wB` and `eta`. Field files are supplied separately.

- `binary/` implements Hermite fitting, common tangents and the direct CE, GCE and GE solvers for AB₃/BA₃.
- `ternary/` implements two- and three-phase calculations for A/B/AB. The default surface uses reduced Hsieh–Clough–Tocher interpolation. The initial ordered-phase labels are in `data/ternary/initial.csv`.
- `Oracle.jl` handles warm starts, fixed- and variable-cell SCFT, cached labels and evaluation counts.
