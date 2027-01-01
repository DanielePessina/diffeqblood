# Methods and tolerances

**Start with BDF.** It is the default in Python, where you write `solver=BDF(rtol=1e-8)`. It suits stiff models of any size. A model is **stiff** if some parts of it change much faster than others. An explicit method then needs very many small steps, even where the solution is smooth.

| Your model | Try | Because |
|---|---|---|
| Not sure, or large and stiff | `BDF` | few factorisations, which are the main cost in large models |
| Small and stiff | `Rodas5P` | no iterations in a step |
| Stiff, and needs high accuracy | `Radau5` | order 5, and stable however stiff the model is |
| Not stiff | `Tsit5` | a step only evaluates the equations |

These are starting points. If speed matters, time two or three methods on your model, and compare their errors too: the same tolerance does not give the same error.

## All methods

A **Newton** method solves equations by repeated linear solves, and a **factorisation** prepares a matrix for those. In large models, factorisations are most of the work.

The names are those of Python. In Blood, `BDF` is `.Bdf` and `TRBDF2` is `.TrBdf2`; the others are the same.

| Family | Methods | Order | Work in one step |
|---|---|---|---|
| Multistep | `BDF` | 1 to 5, or to 6 if you ask for it, chosen as it goes | one system of equations, by Newton's method |
| Rosenbrock | `Rosenbrock23` | 2 | one factorisation, and one linear solve per stage. No iterations |
| | `Rodas3P` | 3 | |
| | `Rodas4`, `Rodas4P`, `Rodas4P2` | 4 | |
| | `Rodas5`, `Rodas5P` | 5 | |
| | `Rodas6P` | 6 | |
| Diagonally implicit Runge-Kutta (ESDIRK) | `TRBDF2` | 2 | Newton's method for one stage after another |
| | `Kvaerno3` | 3 | |
| | `Kvaerno4`, `KenCarp4` | 4 | |
| | `Kvaerno5`, `KenCarp5` | 5 | |
| Fully implicit Runge-Kutta | `Radau5` | 5 | Newton's method for three stages together |
| Explicit Runge-Kutta | `Bs3` | 3 | only evaluations. Not for stiff models |
| | `Dopri5`, `Tsit5` | 5 | |

The papers are named in `bde/`, at the top of each family's file and next to the coefficients.

All methods have events, saved times, batches and derivatives. `Rosenbrock23` and the explicit methods cannot solve DAEs, which are models with a `balance` or a singular mass matrix.

## Order 6 in BDF

`BDF(max_order=6)` lets a step have order 6. Try it for a large model at a tight tolerance, since a higher order allows longer steps on a smooth solution and a step costs about the same: at the error that order 5 has with `rtol=1e-9`, `egfr` takes 0.74 of the time and `lorenz96` 0.67 (31 December 2026, M1 Pro, one thread). At `1e-6` most small models gain nothing.

Order 6 is not the default because it is stable only for solutions that fade with little oscillation. In numbers, the eigenvalues of the Jacobian must lie within 18 degrees of the negative axis, against 52 for order 5. After a failed step of order 6 the solver therefore goes back to order 5, and waits 100 steps before it tries again, then 200, then 400. With this wait it solves the stiff models that oscillate as well, but some of them need up to 18 % more steps than with order 5. Stay with the default if the fast parts of your model oscillate while they fade, as in a damped beam.

## Tolerances

In each step the solver estimates its error, and keeps it below `atol + rtol * |y|`.

- `rtol` is relative to the state: `1e-6` asks for about six correct digits in each step. The default is `1e-6`.
- `atol` matters for states close to zero. Set it well below the smallest value that you care about. The default is `1e-9`, which is far too large if your states are around `1e-9` themselves.
- `atol` can differ by state.

**The error at the end can be larger than the tolerance**, because the errors of all steps add up. BDF is typically 10 to 50 times over it. To see how large it is, solve again with a tolerance 100 times smaller and compare. Measurements: [Error control](error-control.md).

What to do if a solve fails: [When a solve fails](failed-solves.md).
