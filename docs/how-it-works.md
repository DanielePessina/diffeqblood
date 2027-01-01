# How it works

A tour of the code, for those who want to read or change it. You do not need it to use the package. Each file starts with a comment that says what it does and which paper it follows.

## The parts

```text
Python function                       Blood model
      |                                    |
python/diffeqblood   formulas and          |
      |              machine code          |
    capi/            the C interface       |
      |                                    |
      +----------> bde.Problem <-----------+
                        |
                       bde/    one loop per family of methods
                        |
                       lu/     sparse linear solver
```

Everything meets in `bde.Problem`, the list of questions that a solver may ask a model: its rates, Jacobian, events and so on. A solver does not know where a model comes from.

## One solve

`integrate` in `bde/choose.blood` picks the loop for the method. The loops differ in how they make a step, and share the rest:

1. **Start.** In a DAE, move the state onto the constraints (`start.blood`). Choose a careful first step.
2. **Try a step**, but never beyond the next stop, such as a dose. An implicit method solves its equations here, with the matrix `c M - J` (`linear.blood`), and BDF often without factors (`gmres.blood`).
3. **Estimate the error.** If it is too large, throw the step away and go back to 2 with a smaller one.
4. **Look inside the step** (`track.blood`): save the states that were asked for, and find events. The step ends at the first event.
5. **Answer the event or the stop.** The model may change the state. The method then starts afresh, as in 1.
6. Go on with 2 until the end.

## Where to read

| Question | File |
|---|---|
| What does a model provide? | `bde/problem.blood` |
| The simplest solver, for a first read | `solve` in `bde/solve.blood` |
| How does BDF work? | `bde/bdf.blood` |
| LU or GMRES? | `bde/turns.blood`, and [LU or GMRES](gmres.md) |
| Rosenbrock, ESDIRK, Radau, explicit | `rosenbrock.blood`, `dirk.blood`, `radau.blood`, `explicit.blood` in `bde/` |
| Where are the coefficients? | `bde/*_tableaus.blood`, written by the scripts in `tools/` |
| Events and saved times | `bde/track.blood`, and [Events](events.md) |
| Many solves on all cores | `bde/batch.blood`; four at once per core: `bde/lanes.blood` |

## The linear solver

An implicit method solves linear systems with the same pattern of zeros again and again. So `lu/` splits the work:

- **Once per model:** choose an order of elimination that keeps the factors sparse (`order.blood`, `dissect.blood`), and plan the work (`plan.blood`).
- **For each new matrix:** compute the factors (`factor.blood`).
- **For each right side:** solve, which is cheap.

`complex.blood` is for Radau, `batch.blood` for four matrices at once, `many.blood` for four, eight or sixteen right sides, and `transpose.blood` for going backwards. More: [Sparse LU](sparse-lu.md).

BDF can also solve them without factors, by GMRES. `bde/turns.blood` decides, and may change its mind during a solve: [LU or GMRES](gmres.md).

## Derivatives

| | How | Files |
|---|---|---|
| Forwards | columns `dy/dp` stand behind the state, and each step solves for them too, with the same factors | `sens.blood`, `*_sens.blood` |
| Backwards | the solve notes each step on a tape. `Tape.back` then goes from the last step to the first. One column for all parameters at once goes along, so that the steps suit the derivatives too | `tape.blood`, `along.blood`, `*_sens.blood` |

Forwards costs more with each parameter, backwards hardly. More: [Sensitivities](sensitivities.md).

## From Python

1. `symbols.py` calls the user's function once, with symbols instead of numbers. That gives formulas.
2. `formulas.py` derives the Jacobian and the other derivatives, and makes machine code in memory. Both are done by SymEngine.
3. `_core.py` passes the addresses of that code to the Blood library, `libbde`.
4. `capi/prepared.blood` makes a `bde.Problem` of them. The solver then runs without going back to Python.

More: [Models from Python](models-from-python.md).
