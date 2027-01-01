# diffeqblood

A fast ODE and DAE solver written in Blood, with a Python package. Code namespace: `bde`. How the code fits together: [docs/how-it-works.md](docs/how-it-works.md), read it before a first change.

## Before you write Blood

The language is younger than your training data. The toolchain is pinned in `workspace.blood`; use `export PATH=$HOME/.blood/bin:$PATH`. Check a new version in a copy of the repository first.

## Rules

- The code should also teach. Short functions, plain names, brief doc comments, the paper for every method.
- Write every decision about design or public names in `docs/decisions.md`, with the reason. Discuss interfaces first, with short examples.
- Not a port of another package, except of [diffeqrust](https://github.com/DanielePessina/diffeqrust), its twin in Rust by the same author. Methods come from papers. Our licence is AGPL-3.0, and a separate licence is also offered: code or numbers from elsewhere need a permissive licence, a comment that names the source, and its text in `licenses/`. KLU and UMFPACK (LGPL, GPL): only their papers.
- What matters most: batches, events, DAEs, threads, error control. Population balances and PDEs come later.
- Other libraries, such as Accelerate, are welcome where a measurement shows that they are clearly faster.
- No abstraction or option that nothing uses yet.

## Where things are

| Folder | What |
|---|---|
| `bde/` | The solver. One loop per family (`bdf`, `rosenbrock`, `dirk`, `radau`, `explicit`), shared parts in `track` (events, saving), `linear`, `start`, `solve`. Derivatives: forwards in `sens`, backwards in `tape`, and `*_sens` for each family |
| `lu/` | Sparse LU: ordering, plan, factorisation, batches of four |
| `models/` | Test problems |
| `capi/`, `python/` | C interface and Python package |
| `workflows/` | Fits that use the package, as scripts. Only public names |
| `bench/` | `quick`: slower or less accurate than before? `solves`: whole solves from Python, for two or more builds. `models`: what both the tests and `solves` use |
| `docs/` | Guides and details by subject. The index is [docs/README.md](docs/README.md) |
| `site/` | Makes web pages of `docs/`: `site/build.sh`, then open `build/site/index.html`. A workspace of its own, because it needs packages from outside |
| `tools/` | Generators of the coefficient tables. Never edit `*_tableaus.blood` by hand |

Everything meets in `bde/problem.blood`: `Problem` is what a solver may ask of a model. For models from Python, `capi/prepared.blood` answers with functions that SymEngine compiled. A new question to the model therefore needs `Problem`, `Ask`, `capi/` and `python/diffeqblood/_core.py`.

## While working

```sh
blood test -k robertson              # tests with this text in their name: seconds
blood test bde/track_tests.blood     # one file

# The library for Python. Again after every change to bde/, lu/ or capi/: Python loads the built file, not the source.
blood build bde_capi --release --emit cdylib --emit-header build/bde.h --rt-prefix bde -o python/diffeqblood/libbde.dylib
cd python && uv run --group dev pytest -q test_events.py -k dose
```

An error such as `dlsym(...): symbol not found` in Python means that the library is older than the source: build it.

## Checks before a commit

```sh
tools/lint.sh      # type check, blood lint, bandage
blood test         # about a minute
python3 bench/quick/run.py   # half a minute: slower or less accurate than the baseline?
```

With changes to `capi/` or `python/`, also build the library and run `uv run --group dev pytest -q . ../workflows` in `python/`.

## Documentation

- The guides, which are the first part of `MENU` in `site/main.blood`, say what is true now. A change that makes one wrong also changes it, in the same commit. History belongs in `decisions.md`.
- Tests run the examples from the pages, and find them by heading: `python/test_api_page.py` for `python.md`, `test_examples_page.py` for `examples.md`, `test_blood_page.py` for `blood.md`. `test_links.py` follows the links between all pages.
- A new page goes into the index, and into `MENU` in `site/main.blood`. Plain Markdown only, no HTML: the site escapes it.

## Benchmarks

- `bench/quick/run.py` needs `egfr.net`: `$NETS` names its folder. If it is worse for a good reason, say so in the commit and run it with `--save`. Save a new baseline too for a new version of Blood.
- Compare the same method, at equal error. Never give a ratio between different methods. Report the error with every time, and never claim a speedup from a busy machine.
