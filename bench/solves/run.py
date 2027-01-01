#!/usr/bin/env python3
"""Whole solves from Python, each with its time and its error, for any build of the package. About a minute for one.

    cd python && uv run python ../bench/solves/run.py NAME=FOLDER ... [-k TEXT] [--rounds 3] [--out FILE]

Each FOLDER holds a Python package: this repository's `python/`, a copy of it from before a change, or that of diffeqrust, which has the same
names. They take turns, one process each, so that a busy moment hits all of them. The time is the best of a few runs, in the best of the rounds.
The references come from the first folder, at a tolerance of 1e-11, and stay in build/solves.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "build/solves"
TIGHT = 1e-11


def package():
    """The package in the folder on the path, under the name that the models import."""
    import importlib

    folder = Path(os.environ["PYTHONPATH"])
    name = next(n for n in ("diffeqblood", "diffeqrust") if (folder / n).exists())  # The environment may have another one installed.
    made = importlib.import_module(name)
    assert Path(made.__file__).is_relative_to(folder), made.__file__
    if name != "diffeqblood":
        for part in ("solvers", "formulas", "shape"):
            sys.modules[f"diffeqblood.{part}"] = importlib.import_module(f"{name}.{part}")
        sys.modules["diffeqblood"] = made
    sys.path.insert(0, str(ROOT / "bench"))
    return made


def case(name):
    from models import load
    return load(name)


def tolerances(size, rtol):
    return {"rtol": rtol, "atol": rtol * size}


# Each case returns two functions of a tolerance: one that solves, and one that turns its result into the numbers to compare.
# The methods are fixed: the same one is used for all packages, and BDF gives the references.

def plain(name, method="BDF", repeat=1, **options):
    import diffeqblood as d
    c = case(name)

    def solve(rtol, method=method):
        solver = getattr(d, method)(**tolerances(c.size, rtol), **options)
        for _ in range(repeat):
            r = c.model.solve(c.times, schedule=c.schedule, t0=c.t0, solver=solver)
        return r
    return solve, lambda r: flat(r, c.size)


def flat(r, size):
    import numpy as np
    return np.concatenate([np.asarray(v, float).ravel() for v in parts(r.y)]) / size


def parts(y):
    import numpy as np
    return [np.asarray(y)] if isinstance(y, np.ndarray) else [np.asarray(y[k]) for k in y]


def columns(name, gradient):
    """A fit to all states: value and gradient by all parameters. The tolerance is for states of size 1."""
    import numpy as np
    import diffeqblood as d
    c = case(name)
    names = list(c.gradient)

    def solve(rtol):
        experiment = d.Experiment(c.times, schedule=c.schedule, t0=c.t0)
        sim = c.model.simulator([experiment], names, solver=d.BDF(**tolerances(c.size, rtol)), gradient=gradient)
        x = np.array([c.parameters[n] for n in names])
        return sim.value_and_gradient(x, lambda v: (float(v @ v) / 2, v))[1] * x
    return solve, lambda g: g / np.abs(g).max()


def many(method, count, doses):
    import numpy as np
    import diffeqblood as d

    def rhs(t, y, p):
        taken = p.ka * y.gut
        flow = p.k12 * y.blood - p.k21 * y.tissue
        effect = y.blood / (p.ec + y.blood)
        return {"gut": -taken, "blood": taken - p.ke * y.blood - flow, "tissue": flow, "a": p.kin * (1 - 0.8 * effect) - p.kout * y.a, "b": y.a - p.kout * y.b}
    model = d.Model(rhs, {"gut": 1.0, "blood": 0.0, "tissue": 0.0, "a": 1.0, "b": 1.0},
                    {"ka": 1.0, "ke": 0.1, "k12": 0.5, "k21": 0.3, "ec": 0.5, "kin": 1.0, "kout": 1.0}, events={"dose": d.Event(d.add("gut"))})
    t = np.linspace(0, 100, 11)
    plan = {"dose": [(24.0 * k, 1.0) for k in range(1, doses + 1)]}
    values = {"ke": np.geomspace(0.05, 0.5, count), "ka": np.linspace(0.5, 2, count)}
    return lambda rtol: model.solve_many(t, values, schedule=plan, solver=getattr(d, method)(**tolerances(1.0, rtol))), lambda r: flat(r, 1.0)


def switches(cells):
    """Cells that each grow more slowly from a level of their own on: many events, some of them in the same step."""
    import numpy as np
    import diffeqblood as d
    level = np.linspace(0.5, 0.9, cells)
    model = d.Model(lambda t, y, p: np.where(y < level, p.k, 0.5 * p.k) * (1.2 - y), np.zeros(cells), {"k": 1.0})
    return lambda rtol: model.solve(np.linspace(0, 3, 7), solver=d.Tsit5(**tolerances(1.0, rtol))), lambda r: flat(r, 1.0)


def rebuilt():
    """A loss function that makes its model at each call."""
    import numpy as np
    import diffeqblood as d

    def solve(rtol):
        m = 64
        model = d.Model(lambda t, y, p: [p.k * (y[i - 1] - 2 * y[i] + y[(i + 1) % m]) - y[i]**3 for i in range(m)], np.sin(np.arange(m)) + 2, {"k": 3.0})
        return model.solve(np.linspace(0, 1, 5), solver=d.BDF(**tolerances(1.0, rtol)))
    return solve, lambda r: flat(r, 1.0)


CASES = {
    # Name: (what makes it, tolerance). A large model is solved a few times, a small one often.
    "robertson, BDF": (lambda: plain("robertson"), 1e-6),
    "egfr, BDF": (lambda: plain("egfr"), 1e-6),
    "egfr, Kvaerno5": (lambda: plain("egfr", "Kvaerno5"), 1e-6),
    "egfr, Rodas5P": (lambda: plain("egfr", "Rodas5P"), 1e-6),
    "egfr, Tsit5": (lambda: plain("egfr", "Tsit5"), 1e-6),
    "bcr, BDF": (lambda: plain("bcr"), 1e-4),
    "brusselator, BDF": (lambda: plain("brusselator"), 1e-6),
    "brusselator, Kvaerno5": (lambda: plain("brusselator", "Kvaerno5"), 1e-6),
    "cahn_hilliard, BDF": (lambda: plain("cahn_hilliard"), 1e-6),
    "coagulation, BDF": (lambda: plain("coagulation"), 1e-6),
    "nerve, BDF": (lambda: plain("nerve"), 1e-6),
    "pleiades, Tsit5": (lambda: plain("pleiades", "Tsit5"), 1e-6),
    "foodweb, Radau5": (lambda: plain("foodweb", "Radau5"), 1e-6),
    "egfr gradient, forward": (lambda: columns("egfr", "forward"), 1e-6),
    "egfr gradient, backward": (lambda: columns("egfr", "backward"), 1e-6),
    "10000 drugs, 3 doses, BDF": (lambda: many("BDF", 10_000, 3), 1e-6),
    "10000 drugs, 3 doses, Rodas5P": (lambda: many("Rodas5P", 10_000, 3), 1e-6),
    "300 switches, Tsit5": (lambda: switches(300), 1e-6),
    "model made again, BDF": (lambda: rebuilt(), 1e-6),
}
# With the import, in a new process, and nothing on disk.
FIRST = {"first solve: robertson, BDF": "robertson", "first solve: pleiades, BDF": "pleiades", "first solve: egfr, BDF": "egfr"}


def best(run, least=0.4, most=60):
    """The shortest of many runs in about half a second."""
    times = []
    while len(times) < 2 or (sum(times) < least and len(times) < most):
        began = time.perf_counter()
        run()
        times.append(time.perf_counter() - began)
    return min(times)


def measure(name):
    """In a process of its own. Prints one line."""
    import numpy as np
    began = time.perf_counter()
    package()
    if name in FIRST:
        c = case(FIRST[name])
        import diffeqblood as d
        c.model.solve(c.times, t0=c.t0, schedule=c.schedule, solver=d.BDF(**tolerances(c.size, 1e-6)))
        return {"ms": 1e3 * (time.perf_counter() - began)}
    make, rtol = CASES[name]
    solve, numbers = make()
    kept = OUT / (name.replace(" ", "_").replace(":", "") + ".npy")
    if not kept.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(kept, numbers(solve(TIGHT)))
    result = solve(rtol)
    off = np.abs(numbers(result) - np.load(kept)) / (1 + np.abs(np.load(kept)))
    return {"ms": 1e3 * best(lambda: solve(rtol)), "error": float(off.max())}


def main():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("packages", nargs="*")
    options.add_argument("-k", default="")
    options.add_argument("--rounds", type=int, default=3)
    options.add_argument("--out")
    options.add_argument("--one", help=argparse.SUPPRESS)
    options = options.parse_args()
    if options.one:
        return print(json.dumps(measure(options.one)))
    packages = dict(p.split("=", 1) for p in options.packages)
    rows = {}
    print(f"{'':32}" + "".join(f"{p:>22}" for p in packages))
    for name in [*CASES, *FIRST]:
        if options.k not in name:
            continue
        rows[name] = {}
        for _ in range(options.rounds):
            for p, folder in packages.items():
                env = os.environ | {"PYTHONPATH": str(Path(folder).resolve()), "PYTHONDONTWRITEBYTECODE": "1"}
                kept = "off" if name in FIRST else str(OUT / "code")
                env |= {"DIFFEQBLOOD_CACHE": kept, "DIFFEQRUST_CACHE": kept}
                run = subprocess.run([sys.executable, __file__, "--one", name], env=env, capture_output=True, text=True, cwd=ROOT / "build")
                new = json.loads(run.stdout.splitlines()[-1]) if run.returncode == 0 else {"broken": run.stderr.strip()[-300:]}
                old = rows[name].get(p)
                if old is None or new.get("ms", 1e99) < old.get("ms", 1e99):
                    rows[name][p] = new
        cell = lambda r: r["broken"].splitlines()[-1][-20:] if "broken" in r else f"{r['ms']:.4g} ms" + (f" {r['error']:.1e}" if "error" in r else "")
        print(f"{name:32}" + "".join(f"{cell(r):>22}" for r in rows[name].values()), flush=True)
    if options.out:
        Path(options.out).write_text(json.dumps(rows, indent=1) + "\n")


main()
