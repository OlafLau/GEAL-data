# Data Availability Package

This package contains the minimal data and scripts used for the active-learning benchmarks and phase-diagram examples reported in the manuscript. Large presentation files and generated figure files are intentionally omitted. The CSV files are the direct plotting data, and the notebooks/scripts document how the data and figures were produced.

## External code and software

- CHS/BCHS interpolation implementation: https://github.com/liuyxpp/CubicHermiteSpline.jl
- Documentation for the field-theoretic simulation engine used for ordered-phase SCFT calculations: https://www.yxliu.group/Polyorder.jl/dev/
- Shared Julia surrogate-learning modules used by the benchmark scripts are included under `common/JuSurrogate/`.

## Directory map

### `common/JuSurrogate/`

Shared Julia environment and source modules used by the Flory--Huggins active-learning benchmarks.

- `Project.toml`, `Manifest.toml`: Julia environment.
- `src/*.jl`: surrogate learners, thermodynamic models, predictors, sampling rules, black-box oracle wrappers, and active-learning framework code.

### `surrogate_learner_benchmark/`

Surrogate-learner benchmark.

- Direct plotting data: `solvers_benchmark.csv`, `spline_benchmark.csv`, `kriging_benchmark.csv`.
- Data-generation code: `test_benchmark.jl`.
- Plotting code: `plot/plot.ipynb`; `plot_convergence.jl` is an earlier plotting script retained for provenance.
- Dependency chain: `test_benchmark.jl` uses the shared modules in `common/JuSurrogate/src/` to generate benchmark CSV files; `plot/plot.ipynb` reads the CSV files and produces the convergence plot.

### `solver_benchmark/`

Solver benchmark under different query strategies.

- Direct plotting data: `chs_ops.csv`, `chs_bs.csv`, `chs_ts.csv`, `chs_qs.csv`.
- Data-generation code: `test_benchmark.jl`.
- Plotting code: `plot/plot.ipynb`, which calls `plot/plot_chs_bs.py`.
- Dependency chain: `test_benchmark.jl` generates one CSV file per query strategy; the plotting notebook/script reads these solver-history CSV files.

### `query_strategy_benchmark/`

Systematic query-strategy benchmark.

- Direct plotting data: `sampling_systematic_summary.csv`.
- Full benchmark output: `sampling_systematic_detail.csv`.
- Data-generation code: `test_systematic_benchmark.jl`.
- Plotting code: `plot_systematic_benchmark.ipynb` and `plot_systematic_benchmark.jl`.
- Dependency chain: `test_systematic_benchmark.jl` scans query strategy, tolerance, and interaction strength to generate detail and summary CSV files; the plotting notebook reads `sampling_systematic_summary.csv`.

### `direct_solver_comparison/`

Comparison between direct Gibbs free-energy optimization and the surrogate-based active-learning path.

- Direct plotting data: `solver_history_truncated.csv`.
- Full solver history: `convergence.csv`.
- Reference data: `ground_true.csv`.
- Data-generation code: `no_surrogate.ipynb`.
- Plotting code: `plot_solver_convergence.ipynb`.
- Dependency chain: `no_surrogate.ipynb` evaluates the direct nonlinear-equation and optimization baselines and writes `convergence.csv`; the truncated trajectories in `solver_history_truncated.csv` are read by the plotting notebook.

### `ternary_phase_diagram/`

Ternary A/B/AB phase-diagram benchmark.

- Direct plotting data: `ground_true.csv`, `convexhull_output.csv`, `chs_output.csv`.
- Data-generation notebooks: `ground_true.ipynb`, `convexhull_standard.ipynb`, `surrogate_standard.ipynb`.
- Plotting notebook: `plot.ipynb`.
- Initial labeled free-energy data: `spline_benchmark/sample_point_0.5.csv`.
- Dependency chain: `ground_true.ipynb` generates the reference coexistence curve; `convexhull_standard.ipynb` generates the convex-hull output; `surrogate_standard.ipynb` generates the active-learning output; `plot.ipynb` reads the three CSV outputs.

### `si_bchs_interpolation_benchmark/`

BCHS interpolation benchmarks used in the Supporting Information.

- Input data: `sample_point_0.05.csv`, `sample_point_0.25.csv`.
- Benchmark notebooks: `spline_benchmark.ipynb`, `spline_diff_benchmark.ipynb`.
- Additional data-generation script: `run_spline_diff_no_eps.jl`.
- Dependency chain: the notebooks load the sample-point CSV files and the shared surrogate modules to benchmark bivariate interpolation behavior. Slice-schematic plotting cells are omitted from this curated package.

### `si_query_strategy_benchmark/`

Additional query-strategy benchmarks used in the Supporting Information.

- Direct plotting/summary data: `si_query_strategy_summary.csv`.
- Raw benchmark data: `si_query_strategy_raw.csv`.
- Processed figure data: `si_exp1_min_fcalls_accuracy_sweep.csv`, `si_exp2_min_fcalls_chiN_sweep_tol_1e-10.csv`.
- Plotting notebook: `plot_figures_s3_s4.ipynb`.

### `si_gibbs_energy_path_benchmark/`

Gibbs free-energy path benchmarks used in the Supporting Information.

- Solver-path data: `fg_track_active_iterations.csv`, `fg_track_samples.csv`, `fg_track_metadata.csv` for GE/optimization solvers; `fg_gce_track_active_iterations.csv`, `fg_gce_track_samples.csv`, `fg_gce_track_metadata.csv` for GCE/root-finding solvers.
- Direct-optimization comparison data: `no_surrogate_optim_energy_track.csv`, `no_surrogate_optim_energy_summary.csv`, `no_surrogate_optim_energy_metadata.csv`.
- Heat-map grids: `fg_heatmap_grid.csv`, `no_surrogate_optim_heatmap_grid.csv`.
- Data-generation code: `run_fg_track.jl`, `run_gce_track.jl`, `no_surrogate_optim_energy.jl`.
- Plotting code: `plot_track_comparison.jl`, `plot_no_surrogate_optim_heatmap_makie.jl`.
- Dependency chain: the generation scripts use the shared Julia modules to record active-learning prediction paths and direct optimization trajectories on the Gibbs free-energy landscape; the plotting scripts read the track CSV files and heat-map grids to reproduce the Supporting Information path benchmarks.

## Notes

The package stores processed free-energy labels and benchmark trajectories needed to reproduce the reported plots. Ordered-phase SCFT data in the manuscript were generated with the field-theoretic simulation workflow documented through Polyorder.jl. The included CSV files provide the processed labels and phase-boundary data used for plotting and benchmarking.
