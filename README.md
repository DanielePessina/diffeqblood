# diffeqblood

A solver for ordinary differential equations (ODEs), and for ODEs with constraints (DAEs), written in [Blood](https://blood-lang.org), a compiled language. It is made for stiff systems, from a few states to thousands, and for solving many of them at once. Use it from Python or from Blood.

**It is early.** Names may still change, and there is no package to download yet: you build it from the source, on a Mac with Apple silicon. [How to install it](docs/getting-started.md#install) takes a few commands.

```python
import numpy as np
from diffeqblood import Event, Model, add

# A drug goes from the gut to the blood, and leaves it. Two doses.
def rhs(t, y, p):
    absorbed = p.ka * y.gut
    return {"gut": -absorbed, "blood": absorbed - p.ke * y.blood}

model = Model(rhs, start={"gut": 0.0, "blood": 0.0}, parameters={"ka": 1.0, "ke": 0.1}, events={"dose": Event(add("gut"))})
r = model.solve(np.linspace(0, 48, 97), schedule={"dose": [(0, 100), (24, 50)]}, sensitivities=["ke"])
r.y.blood, r.sensitivities.y.blood.ke
```

- **19 methods**: BDF, Rosenbrock, implicit and explicit Runge-Kutta.
- **Events and doses**, answered at the exact time.
- **Exact derivatives** by parameters, forwards and backwards. Also inside JAX and PyTorch.
- **Many solves at once**, on all cores. One solve runs on one core.

## Documentation

| I want to | Read |
|---|---|
| Install it, and solve a model from Python | [docs/getting-started.md](docs/getting-started.md) |
| Look up a part of the Python package | [docs/python.md](docs/python.md) |
| Copy a program that is close to mine | [docs/examples.md](docs/examples.md) |
| Choose a method and a tolerance | [docs/methods.md](docs/methods.md) |
| Solve a model from Blood | [docs/blood.md](docs/blood.md) |
| Understand the code | [docs/how-it-works.md](docs/how-it-works.md) |

Everything else: [docs/README.md](docs/README.md). `site/build.sh` makes web pages of the same documents, in `build/site`.

## Working on it

Needs Blood 0.0.30 and Clang: Apple's from 17 on, or 18 (16 on x86-64). The tests in Python also need [uv](https://docs.astral.sh/uv/).

```sh
blood check && blood lint && blood test

# The library for Python, then its tests
blood build bde_capi --release --emit cdylib --emit-header build/bde.h --rt-prefix bde -o python/diffeqblood/libbde.dylib   # .so on Linux
(cd python && uv run --group dev pytest -q . ../workflows)
```

## Licence

Copyright (c) 2026 Daniele Pessina. [GNU AGPL-3.0](LICENSE): you may use, change and share this code, also commercially. If you distribute a program that contains it, or let others use a changed version over a network, you must offer them the source of the whole program under the same licence.

For use in closed-source software, a separate licence is available: contact me through [my web page](https://danielepessina.github.io/).

The coefficients of the adaptive methods come from two other packages, under their own licences. The scripts `tools/gen_*` rewrite them as Blood tables:

| Tables | From | Licence |
|---|---|---|
| `bde/tableaus.blood`, and Kvaerno4 in `bde/dirk_tableaus.blood` | [Diffrax](https://github.com/patrick-kidger/diffrax) | [Apache-2.0](licenses/Diffrax.txt) |
| `bde/rosenbrock_tableaus.blood`, and the rest of `bde/dirk_tableaus.blood` | [OrdinaryDiffEq.jl](https://github.com/SciML/OrdinaryDiffEq.jl) | [MIT](licenses/OrdinaryDiffEq.jl.md) |

The model and the measurements of the example `python/examples/boehm2014` come from the [Benchmark-Models-PEtab](https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab) collection, under [BSD-3-Clause](licenses/Benchmark-Models-PEtab.txt).
