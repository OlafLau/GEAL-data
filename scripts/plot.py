"""Plot the archived data. Run from any directory with Python 3.10 or later."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicHermiteSpline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "plots"
COLORS = ["#176c99", "#d95d32", "#14866e", "#845098", "#c69616", "#4b5267", "#b64673", "#529bca"]
PAIRS = {"sigma_hex": "σ–HEX", "hex_gyr": "HEX–GYR", "gyr_lam": "GYR–LAM"}
METHODS = {"al": "AL", "ce_trust": "TR Newton", "gce_brent": "Brent", "ge_lbfgs": "BFGS",
           "TR_forward": "TR (forward)", "TR_central": "TR (central)"}
mpl.rcParams.update({"axes.prop_cycle": mpl.cycler(color=COLORS), "font.size": 9,
                     "legend.fontsize": 8, "legend.frameon": False, "lines.markersize": 3,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def read(name):
    return pd.read_csv(DATA / (name + ".csv"), float_precision="round_trip")


def panels(n, cols=2):
    fig, axes = plt.subplots((n + cols - 1) // cols, cols, squeeze=False,
                             figsize=(4.1 * cols, 3.1 * ((n + cols - 1) // cols)), layout="constrained")
    for ax in axes.flat[n:]:
        ax.remove()
    return fig, axes.flat[:n]


def save(fig, number):
    fig.savefig(OUT / f"figure_{number}.pdf", dpi=200, bbox_inches="tight")
    plt.close(fig)


def curves(ax, frame, category, x, y, xlabel, ylabel):
    for i, (name, rows) in enumerate(frame.groupby(category, sort=False)):
        ax.plot(rows[x], rows[y], marker="os^vD<>p"[i % 8], label=METHODS.get(name, name))
    ax.set(xlabel=xlabel, ylabel=ylabel)


def components():
    fig, (a, b) = panels(2)
    curves(a, read("analytical/learners"), "learner", "calls", "error",
           "Additional oracle calls", "Composition error")
    a.set_yscale("log")
    curves(b, read("analytical/sampling_mean"), "SamplingStrategy", "Tolerance", "MeanNf",
           "Target error", "Mean additional oracle calls")
    b.set_xscale("log")
    b.invert_xaxis()
    a.legend()
    b.legend()
    save(fig, 2)


def binary():
    fig, (a, b) = panels(2)
    data = read("binary/coexistence")
    costs = read("binary/costs")
    for i, (key, name) in enumerate(PAIRS.items()):
        s = data[data.pair == key]
        a.fill_betweenx(s.chiN, s.phi_a, s.phi_b, color=COLORS[i], alpha=.18)
        a.plot(s.phi_a, s.chiN, "o-", color=COLORS[i], label=name)
        a.plot(s.phi_b, s.chiN, "o-", color=COLORS[i])
        r = costs[costs.pair == key]
        bars = b.bar(np.arange(len(r)) + .26*(i-1), r.calls, width=.25, label=name)
        b.bar_label(bars, labels=r.human_decisions.astype(str), fontsize=7, padding=2)
    a.set(xlabel=r"$\phi_{\mathrm{BA}_3}$", ylabel=r"$\chi N$")
    a.legend()
    b.set_xticks(np.arange(len(r)), r.method, rotation=20)
    b.set(yscale="log", ylim=(1, 5e5), ylabel="SCFT calls", title="Numbers above bars show human decisions")
    b.legend(loc="upper left")
    save(fig, 3)

    for num, filename, x, y, label, tol in [
        (4, "refinement", "calls", "delta_mu", r"$\Delta\mu$", 1e-4),
        (6, "convergence", "new_scft_calls", "phase_Fg_gap", r"$|\Delta F_g|$", 1e-5)
    ]:
        fig, axes = panels(3, 3)
        data = read("binary/" + filename)
        for ax, (key, name) in zip(axes, PAIRS.items()):
            curves(ax, data[data.pair == key], "method", x, y, "Additional SCFT calls", label)
            ax.set(title=name, yscale="log")
            ax.axhline(tol, ls="--", lw=1, color=".45")
            if num == 4:
                ax.set_xscale("symlog", linthresh=40)
                upper = 1.6*data.loc[data.pair == key, "calls"].max()
                ticks = [n for n in (0, 20, 40, 100, 1000, 10000, 100000) if n < upper]
                ax.set_xlim(0, upper)
                ax.set_xticks(ticks, [str(n) if n < 1000 else f"{n//1000}k" for n in ticks])
        axes[0].legend()
        save(fig, num)


def gibbs(x, y, phi0, f, g):
    return ((y - phi0)*f(x) + (phi0 - x)*g(y)) / (y - x)


def representations():
    data = read("binary/gyr_lam")
    meta = json.loads((DATA / "binary/display.json").read_text())
    m, b, phi0 = meta["slope"], meta["intercept"], meta["phi0"]
    lim = meta["limits"]
    fig, (ce, gce, zc, zg, ge, zoom) = panels(6)
    fs = {}
    for phase, rows in data.groupby("phase"):
        s = rows.sort_values("phi")
        f = fs[phase] = CubicHermiteSpline(s.phi, s.F, s.mu)
        x = np.linspace(s.phi.min(), s.phi.max(), 1200)
        mu = f(x, 1)
        ce.plot(x, f(x), label=phase)
        ce.scatter(s.phi, s.F, s=12)
        gce.plot(mu, f(x) - x*mu)
        gce.scatter(s.mu, s.Fg, s=12)
        x = np.linspace(.918, .949, 400)
        zc.plot(x, 1e3*(f(x)-m*x-b))
        zc.scatter(s.phi, 1e3*(s.F-m*s.phi-b), s=12)
        u = np.linspace(2.0093, 2.01275, 400)
        zg.plot(u, np.polynomial.polynomial.polyval(u-m, meta["gce_display"][phase]))
        zg.scatter(s.mu, 1e3*(s.Fg-b+meta["phi_ref"]*(s.mu-m)), s=12)
    ce.axline((.9, .9*m+b), slope=m, color=".35", ls="--", lw=1)
    ce.set(xlabel=r"$\phi$", ylabel=r"$F_c$")
    ce.legend()
    gce.set(xlabel=r"$\mu$", ylabel=r"$F_g$")
    zc.set(xlim=(.918, .949), ylim=(-.1, 2), xlabel=r"$\phi$", ylabel=r"Detrended $F_c$ × 1000")
    zg.set(xlim=(u.min(), u.max()), ylim=(-.025, .025), xlabel=r"$\mu$", ylabel=r"Detrended $F_g$ × 1000")
    path = data[data.iteration > 0].pivot(index="iteration", columns="phase", values="phi")
    path = path[(path.GYR < phi0) & (path.LAM > phi0)]
    for ax, region in [(ge, "ge"), (zoom, "zoom")]:
        x, y = np.meshgrid(*[np.linspace(*lim[region+"_"+k], 300) for k in "xy"])
        z = 1e3*(gibbs(x, y, phi0, fs["GYR"], fs["LAM"]) - meta["GE_reference"])
        scale = dict(zip(("vmin", "vmax"), lim["ge_color"])) if ax is ge else {}
        mesh = ax.pcolormesh(x, y, z, rasterized=True, cmap="viridis", **scale)
        fig.colorbar(mesh, ax=ax, label=r"$(G-G_{\rm ref})$ × 1000")
        ax.plot(path.GYR, path.LAM, "wo-", lw=1)
        ax.set(xlim=lim[region+"_x"], ylim=lim[region+"_y"], xlabel=r"$\phi_{\rm GYR}$",
               ylabel=r"$\phi_{\rm LAM}$")
        ax.locator_params(axis="both", nbins=4)
    save(fig, 5)


def triangle(ax):
    h = np.sqrt(3)/2
    ax.plot([0, 1, .5, 0], [0, 0, h, 0], color=".3", lw=1)
    for x, y, text in [(0, -.05, "A"), (1, -.05, "B"), (.5, h+.05, "AB")]:
        ax.text(x, y, text, ha="center", va="center")
    ax.set_aspect("equal")
    ax.axis("off")


def ternary():
    fig, a = plt.subplots(figsize=(7.5, 6.7))
    triangle(a)
    palette = dict(zip(["LAM", "HEX", "FCC", "DIS"], COLORS))
    for filename, key in [("tie_lines", "id"), ("triangles", "equilibrium")]:
        for name, r in read("ternary/" + filename).groupby(key):
            x, y = r.phi_B + .5*r.phi_AB, np.sqrt(3)/2*r.phi_AB
            for xx in ([x] if name == "LDD" else [x, 1-x]):
                if len(r) == 2:
                    a.plot(xx, y, color=".7", lw=.55)
                    a.scatter(xx, y, c=r.phase.map(palette), s=7, zorder=3)
                else:
                    a.fill(xx, y, color="#eabb55", alpha=.42)
                    a.scatter(xx, y, edgecolors=r.phase.map(palette), facecolors="white", s=22, zorder=4)
    for (kind, _, phase), r in read("ternary/curves").groupby(["kind", "segment", "phase"]):
        for x in (r.x, 1-r.x):
            a.plot(x, r.y, "-" if kind == "boundary" else "--", color=palette[phase], lw=1)
    for name, color in palette.items():
        a.plot([], [], "o-", color=color, label=name)
    a.legend(loc="upper left")
    save(fig, 7)

    fig, (a, b, c) = panels(3, 3)
    r = read("ternary/benchmark").query("system == 'LAM-HEX'")
    x = np.arange(len(r))
    a.bar(x, r.calls, color=COLORS[:len(r)])
    a.set_xticks(x, ["AL", "TR (fwd)", "TR (ctr)", "Brent", "BFGS"], rotation=25)
    a.set(ylabel="SCFT calls", ylim=(0, 1300), title="LAM–HEX")
    right = a.twinx()
    right.plot(x, r.field_evaluations, "ko--", lw=1)
    right.set(ylabel="Field evaluations (dashed)", ylim=(0, 170000))
    for ax, y, tol, label in [(b, "mu_gap", 1e-3, r"$\Delta\mu$"), (c, "Fg_gap", 1e-4, r"$\Delta F_g$")]:
        curves(ax, read("ternary/lam_hex_dis"), "method", "calls", y, "SCFT calls", label)
        ax.set(title="LAM–HEX–DIS", yscale="log")
        ax.axhline(tol, color=".45", lw=1, ls="--")
    b.legend()
    save(fig, 8)


def interpolation():
    fig, axes = panels(4)
    samples = read("analytical/interpolation_samples")
    for i, (cut, column, label) in enumerate([("phiAB_0p18", "phi_A", r"$\phi_A$"),
                                             ("phiA_0p56", "phi_B", r"$\phi_B$")]):
        a, b = axes[2*i:2*i+2]
        triangle(a)
        a.scatter(samples.Phi_B+.5*samples.Phi_AB, np.sqrt(3)/2*samples.Phi_AB, c="#b33023", s=6)
        r = read("analytical/free_energy_" + cut)
        a.plot(r.phi_B+.5*r.phi_AB, np.sqrt(3)/2*r.phi_AB)
        for method in r.columns[3:]:
            b.plot(r[column], r[method], lw=1.2, label=method)
        b.set(xlabel=label, ylabel=r"$F_c$")
        b.legend(ncol=2)
    save(fig, "S1")

    fig, (a, b) = panels(2)
    d = read("analytical/mu_error_phiAB_0p18")
    a.plot(d.phi_A, d.mu_A_ref, "k--", label="Reference")
    for method in r.columns[4:]:
        a.plot(d.phi_A, d[method+"_mu_A"], label=method)
        b.plot(d.phi_A, d[method+"_error_dB"])
    a.set(xlabel=r"$\phi_A$", ylabel=r"$\mu_A$")
    b.set(xlabel=r"$\phi_A$", ylabel="Relative error (dB)", ylim=(-175, 20))
    a.legend()
    save(fig, "S2")


def sampling():
    d = read("analytical/sampling")
    for num, key, values, x, label in [
        ("S3", "Tolerance", [1e-4, 1e-6, 1e-8, 1e-10], "ChiN", r"$\chi N$"),
        ("S4", "ChiN", [4, 5, 6, 7], "Tolerance", "Target error")
    ]:
        fig, axes = panels(4)
        for ax, val in zip(axes, values):
            r = d[d[key] == val].sort_values(x)
            curves(ax, r, "Strategy", x, "MinAdditionalFcalls", label, "Additional oracle calls")
            if num == "S4":
                ax.set_xscale("log")
                ax.invert_xaxis()
                ax.set_title(r"$\chi N = $" + str(val))
            else:
                ax.set_title(f"Target error = {val:g}")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, 1), ncol=5)
        save(fig, num)
    fig, axes = panels(4)
    d = read("analytical/solvers")
    for ax, name in zip(axes, ["OPS", "BS", "TS", "QS"]):
        curves(ax, d[d.sampling == name], "solver", "calls", "error",
               "Additional oracle calls", "Composition error")
        ax.set(title=name, yscale="log")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, 1), ncol=4)
    save(fig, "S5")


def trajectories():
    def fh(x):
        return x*np.log(x) + 2*(1-x)*np.log1p(-x) + 5*x*(1-x)

    fig, axes = panels(2)
    d = read("analytical/paths")
    x, y = np.meshgrid(np.linspace(.003, .033, 300), np.linspace(.92, .973, 300))
    z = gibbs(x, y, .475, fh, fh)
    for ax, name in zip(axes, ["GE", "GCE"]):
        ax.contourf(x, y, z, levels=25, cmap="Blues_r", alpha=.55)
        curves(ax, d[d.ensemble == name], "solver", "phi_alpha", "phi_beta",
               r"$\phi_\alpha$", r"$\phi_\beta$")
        ax.plot(.019250479290657336, .9273968777165842, "k*", ms=8, label="Target")
        ax.set_title(name)
        ax.legend(loc="upper right", fontsize=7)
    save(fig, "S6")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    components()
    binary()
    representations()
    ternary()
    interpolation()
    sampling()
    trajectories()
