# Decisions

What was decided about the design and the public names, newest first. *Open*: may still change.

## 1 January 2027: gradients of fits, reading a model, and C models

From diffeqrust, whose trials these are; only Python changes. Its decisions have all numbers.

| Decision | | Why |
|---|---|---|
| `value_and_gradient` with columns makes no Jacobian, and the `Simulator` works with the rows that exist | | with many experiments nearly all of both was empty. There, the gradient of 1,600 experiments takes 46 instead of 354 ms |
| A single number on the tape is one entry of one list | | a model written with Python loops is read in 330 instead of 545 ms there |
| C models are compiled with `-fno-math-errno`, and `-lm` comes behind the source | | on Linux, loops with `exp` and `sqrt` are 2.4 to 8 times as fast there. Not tried with this library on Linux |

## 1 January 2027: level with diffeqrust

The code of diffeqrust has been tuned. It is copied here, and this package is not tuned by itself. Times on an M1 Pro, the best of two or three rounds in turns, with the same errors.

| Decision | | Why |
|---|---|---|
| Hot loops get each array as an argument of its own, in place of the struct that holds them all | | otherwise the compiler reads the address of an array again after each number that is written. With the product of GMRES in one pass in place of three, brusselator with BDF takes 52 instead of 66 ms |
| Forward gradients solve 4, 8 or 16 columns at once, and cut out each row before they use it | | the last 1 to 4 columns cost as much as 8 before. Blood checked the bounds of every 4 numbers, and now once for each row: the forward gradient of egfr takes 67 ms, before 83, in Rust 58 |
| No `rhs_of`, with which Rust lets a model take the state straight into its own array | | 3 to 4 % for Tsit5 in Rust. It needs one more question in `Problem`, `Ask` and the C interface |
| Not taken: results of a batch freed by the thread that solved it | | 1 % for 10,000 small systems. That threads write the results to the caller's arrays themselves, as in Rust, needs `std.Unsafe`, which Blood does not allow in a parallel task |
| No `--opt 3`, no `--lto`, and no `@overflow(wrap)` on every function of the loops | | each within 4 % of now for six models, some slower. What is still slower than in Rust is spread evenly over the same loops |

## 1 January 2027: small and full matrices, and the plan of the LU

From diffeqrust, whose trials the first three are, on an M1 Pro with one thread. Every plan is the same as before.

| Decision | | Why |
|---|---|---|
| The gaps in the scratch memory are kept in a list, in place of a search through all parts in use | | each block searched all of them, so twice the states took four times as long. In Rust, for two fields on a ring of 65,536 states, the plan takes 11 ms instead of 736 |
| Children are put in order by lists of the columns with the same count | | each was put into its place among all its siblings. A test compares both with the simple rules |
| A full matrix goes straight into the library for full matrices | | the order of elimination and its copies took 0.4 ms for each factorisation of 500 states, in Rust now 0.2 |
| The solve with up to 6 states has code of its own for each size, and the unknown that was found last comes last in each sum | | nothing else waits for it then. Here 16 to 20 % fewer instructions for robertson with one-step methods, and 10,000 small systems with BDF take 163 instead of 189 ms, with the same error |

## 1 January 2027: the step size of the ESDIRK methods

From diffeqrust, whose trials these are, on an M1 Pro with one thread. Work is counted in instructions of the processor.

| Decision | | Why |
|---|---|---|
| All ESDIRK methods choose the next step size by Gustafsson's rule, as Radau5 does, no longer by a PI rule | | in the mean of ten models 0.83 of the work at equal error at 1e-6, and 0.80 at 1e-9: [error-control.md](error-control.md#the-next-step-size). The old rule let a step grow only if its error was below 0.008 of the allowed one |
| Its safety factor is 0.7, not the usual 0.9 | | the work at equal error is the same, and at 1e-6 and 1e-9 a tolerance goes on to mean the same. With 0.9 the errors would be about twice as large |
| A step still grows by up to 8 times | | a limit of 3, 2 or 1.5 makes the errors at 1e-3 smaller, but takes 3 to 12 % more work at equal error there |
| Rosenbrock methods keep the PI rule | | with Gustafsson's rule they need 1.02 to 1.07 times the work at equal error |
| Explicit methods keep the PI rule | | 0.95 to 0.98 of the work, too little to change all results |
| BDF keeps its factors for up to 30 steps, and changes the step size for a gain of 1.5 | | 60 and 120 steps, gains of 1.3 and 1.2, and three pairs of them: the means go from 0.98 to 1.05, and with each of them some model needs 10 % more or worse |

## 1 January 2027: the steps of a recorded solve

As diffeqrust decided on 31 December 2026. The trials were made with it, on an M1 Pro with 8 threads. An error is the largest one in the gradient, divided by the largest entry of the gradient. How it works: [sensitivities.md](sensitivities.md#the-steps-of-a-recorded-solve).

The cause: a recorded solve chose its steps for the state only. Columns that were forced over the same steps had the same error as the way back, and both agreed to 7e-7. So the steps were wrong, not the way back.

| Decision | | Why |
|---|---|---|
| A recorded solve takes one column along, in a direction with a sign for each parameter, and its error counts for the steps | | BDF at 1e-6 on a diffusion with 100 conductivities, soon after the start: the error falls from 1.5e-3 to 3.4e-7, and forwards has 2.4e-7. The gradient takes 2.4 instead of 1.6 ms, forwards 15 |
| Its error counts 0.3 | | with 1 the gradients are hardly better, for 1.4 to 1.7 times the time of before in the median. With 0.1 a network with 200 rate constants has 41 times the error of forwards |
| One column | | 2 to 8 gain little and cost more. Ten other choices of the signs gave about the same errors |
| No tighter tolerance instead | | 100 times tighter still has 2.6e-5 in that diffusion |
| The direction has the sizes of the parameters, as the error test of the columns does | | parameters of 1e-12 and 1e6 in one model come out as exact as usual ones |
| With `r.backward`, the first state is in the sum too. The `Simulator` leaves it out, and so does JAX if nobody asks for it | | the derivative by the start of a diffusion had an error of 6e-3, now 6e-6. On egfr it was right before, and it costs: 75 ms, and 45 without |
| The signs are those of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014, 453), from the kind of the column and its number | | the same digits every time, in every batch and on any number of threads |
| In Blood it is `Tape.along`, and nothing happens without it. Python has no option | | only the caller can give the start of the column. In Python the gradient should be right without a choice |
| `gradient="forward"` stays the default of the `Simulator` | | a question of its own |
| `bde_model_back` may get a recorded solve several times, each with its own weights | | no new function and no new argument. Each thread has its own copy of what changes on the way back, and all read the same steps |

## 1 January 2027: the licence

| Decision | | Why |
|---|---|---|
| diffeqblood changes from MIT to AGPL-3.0, and a separate licence for closed-source software is also offered | | as diffeqrust, the same solver in Rust. What one of the two gains can go to the other |
| Parts from other packages keep their own licences, with the texts in `licenses/` | | their authors chose them |
| The version of Blood is 0.0.30 | | 1 to 2 % less time than 0.0.26 in `bench/quick`, at the same steps and errors. No code had to change |

## 1 January 2027: the Python package is that of diffeqrust

| Decision | | Why |
|---|---|---|
| The package is the same as diffeqrust's, but for its name and the library it loads | | the two libraries have one C interface, so what one package gains, the other can take. Why each part is as it is: the decisions of diffeqrust, 31 December 2026 and 1 January 2027 |
| The guides to Python are those of diffeqrust too, with the way to build this one. Times measured there are left out, or the page says so | | the same package needs the same guide |
| Not taken: the check for x86-64-v3 when the library loads | | Blood compiles for x86-64-v3 by default, so a library here always needs it. Nobody has run this package on x86-64 yet |

## 1 January 2027: GMRES and order 6 in BDF

From diffeqrust, with its names, rules and constants. The page is [gmres.md](gmres.md).

| Decision | | Why |
|---|---|---|
| The names in Python are those of diffeqrust: `BDF(linear_solver=...)`, `max_order`, `accelerate=False` instead of `linear="own"`, and `r.stats["condition_changes"]` instead of `"switches"` | | the two packages should read alike, and the new names say what they mean |
| The C interface is that of diffeqrust | | so either library can run under either package, which is how the two are compared |
| The default is `"auto"` | | it takes less work on most large models, and no more on the others |

## 30 December 2026: loops in models from Python

The page is [loops.md](loops.md).

| Decision | | Why |
|---|---|---|
| Whole arrays are traced, and equal formulas are grouped inside that | | 0.1 to 0.4 s of preparation instead of 1 to 17 s, and solves as fast as with C |
| The user writes the same model. Without `compile`, a model gets loops if it is large and has equal formulas; `"quick"` and `"optimized"` always mean a formula for each value | | nothing new to learn |
| The default is `compile="auto"`: loops for large models with equal formulas, `"optimized"` for small ones. This replaces "`optimized` becomes the default" | | `"optimized"` for all would take 47 s for bcr and minutes for grids. The word is that of `linear="auto"` |
| `llvmlite` is a normal dependency | | SymEngine has LLVM inside, but no way to give it a loop |
| Bounds of the choice: 2,000 steps written out, 8 passes for each loop, a warning from 200 states on | *open* | measured with models of 3 to 1,000 states |
| Limits: 5 million rows, 300 loops, 1,000 formulas in the derivatives, 1,000 steps that need each other. Beyond them the old way, with a warning that names the line | *open* | preparing stays below a few seconds |
| If one derivative goes over a limit, only that function is made in the old way | *open* | the others stay fast |
| Loops know the NumPy functions that the old way knows, and no more | *open* | `"quick"` must be able to make every model that has loops |
| Saved code is found by the steps of the model and by a hash of our own files that make code of them | *open* | a new version of the package never gets old code, without a number to count up |
| No code for one kind of model, such as grids. Only general rules: equal formulas, sums, columns with equal steps | | new kinds of models should work by themselves |
| LLVM's "large" code model | | on ARM, the usual one can only call `exp` if it is less than 128 MB away, which is a matter of luck |

## 30 December 2026: the web pages of the documentation

| Decision | | Why |
|---|---|---|
| Pages come from the Markdown in `docs/`, through `pkg/md`, and not from an app in `pkg/ui` | | they are documents; `pkg/ui` draws the windows of programs |
| Plain files without a server or JavaScript, in `build/site`, not in Git | | they open from the disk, and any web host can serve them |
| They look like Blood's own `pkg/ui`: its dark colours, cards and switches | | one look for what is made with Blood. Dark only |
| `site/` is a workspace of its own | | the solver keeps no packages from outside |

## 30 December 2026: the Python API

The guide is [python.md](python.md), agreed in its main lines. All of it is built, and `python/test_api_page.py` runs its examples.

| Decision | | Why |
|---|---|---|
| The package is an ODE solver. Fitting stays outside, in scripts | | a strong solver that others can build on |
| Reading models, and times and doses from data, is inside | | defining a model matters |
| A general contract for optimisers, tied to none | | Ipopt, pyPESTO and others are good at their part |
| JAX is a public way in, and derivatives must plug into PyTorch and others | | |
| BDF is the default method everywhere | | the only one with sensitivities now |
| All methods get sensitivities, forwards and backwards | | |
| The name stays `diffeqblood`; no copy of SciPy's function | | |
| One model, one solver object, one kind of result | | |
| Everything rests on two operations, `forward` and `backward` | | JAX, PyTorch and optimisers all ask exactly these two questions |
| `solve(..., record=True)`, then `r.backward(w)`; replaces `model.value_and_gradient` | *open* | the loss stays in the user's hands, and PyTorch needs it so |
| `schedule=` in the solve | | it covers washes and resets too, not only doses |
| Only `Event`, which is a callback; `events=` in the model. A dose is an event that adds to a state, as in Julia; no class `Dose` | | one idea instead of two |
| `add("gut")` for that change; without an amount, the schedule has pairs of time and amount | *open* | short, and derivatives of the amount come for free |
| `start` and `parameters` always have values; `states=` goes | *open* | one form instead of three |
| In a solve, name only the parameters that differ. The others have the values given to `Model` | | the user wrote these values; a wrong name is still an error |
| `balance(a, b)` instead of `algebraic=[...]` | | said at the equation |
| A dose before the start is an error | *open* | today it is dropped without a word |
| `solve` and `solve_many` stay two functions. The first raises an error; the second reports it in `r.ok` and `r.error` | | one bad solve should not lose a thousand good ones |
| `Model.from_function` for code that cannot be traced | *open* | keeps one way in |

Smaller ones, made while building it. All are *open*:

| Decision | Why |
|---|---|
| `Solution` also has `t_end`, `y_end` and `stopped` | the way to go on from where an event ended a solve |
| `r.t` always has all times asked for. After an event ended the solve there is NaN, also in `solve` | one form for one solve and for many |
| `add(state, amount, fraction)` adds to one number of the state, given by name or position | `add("bins")` would leave open what each bin gets; a function can do that |
| `Event(when=...)` without a change only notes when it happened, or stops the solve | no empty function to write |
| A dose exactly at the last time is not given | the next solve can start with it, and nothing is given twice |
| The delay counts when a dose is checked against the start | what counts is when it arrives |
| With a dictionary as `atol`, states it does not name have 1e-9 | as without one |
| `Tsit5` only for `Model.from_function`, from the start to one time, without events | that is all the solver has; the error says so |
| `Model.from_function` has events, whose functions get `(t, y)`, but no outputs and no parameters | it cannot be traced, so there is nothing to derive |
| `solver=` wants an object, `BDF()`, and not the class or a text | one form |
| `model.parameters` has the usual values | a script such as `workflows/misfit.py` has to know the names |
| In a table for pandas, an output with the name of a state is `outputs.name` | both stay visible |
| Sensitivities by parameters that only `outputs` uses work with every method | the solver has nothing to do for them |
| `Observable` is gone. `outputs` returns `{"value": ..., "noise": ...}` for each | one way to say what is measured; it was the second one |
| `petab.read` returns the model, the unknowns and the measurements as plain data, and no longer a misfit | the misfit is not in the package any more |
| `r.backward(y, outputs)` returns `parameters`, `start` and `schedule`. The last one has the same rows as the schedule that went in | one look, and no names for "by time" and "by amount" |
| `g.start` counts the first state as a number, and `g.parameters` counts a start that the model works out from parameters | both questions have an answer; nothing is lost |
| The way back stops at 1e-10 of each linear solution, not at 1e-14 | the same errors, 15% faster |
| `record=True` also in `solve_many` | JAX and the `Simulator` need the gradients of many solves |
| `record=True` together with `sensitivities` is an error | they answer the same question; the solver does one or the other |
| `r.forward(speeds)` takes speeds of parameters only, and solves again | nothing needs more yet |
| `Experiment` also has `t0` and `name` | the start, as in `solve`; and a name that `sim.index` can show |
| In an `Experiment`, a parameter with a number is known, also if it is among the unknown ones. If all experiments have a number for it, that is an error | the unknown would do nothing |
| `observe`: a name that is an output and also a state means the output. Part of a name is enough: `"liver"` | outputs are what one measures |
| `gradient="forward"` is the default of the `Simulator` | faster below about 20 unknowns, which most fits have |
| `sim.index` is three arrays, and `sim.errors` belongs to the last call of the thread that asks | fits any table; several fits can share one `Simulator` |
| `table.read`: a row with an amount that is not 0 is a dose, any other one a measurement. The experiment starts at its first row | as in NONMEM's tables, where a dose has `AMT` |
| `petab.read` no longer has `fixed`: what a condition gives is in its `Experiment` | one place |
| In JAX, `grad` by more than 30 numbers uses the way back, otherwise sensitivities. No option for it | the faster one each time; both are exact |
| That way in JAX is an operation of our own, through `jax.extend` | the ready-made ones have no `vmap`, or are experimental; it is about 40 lines |
| Lowest versions: Python 3.11, NumPy 1.26, SymEngine 0.16, JAX 0.7, PyTorch 2.4, petab 0.11 | the tests pass with each of these, on macOS |
| A wheel is for one system: macOS 15 on Apple silicon. On Linux it is marked for the machine that built it, and is not tested | without the mark, pip would install the macOS library everywhere |
| PyTorch also has `solve_many` | batches are what a learning program needs |
| PyTorch's results are a small `Solution` with `y`, `outputs`, `ok` and `error`, 64-bit and on the CPU | that is where the solver runs; PyTorch moves them on |
| In JAX, a dose before the start makes the solve fail (`ok` is false) instead of an error | its time may only be known inside the compiled program |

### What changed from the first API, and why

| Today | Here | Why |
|---|---|---|
| `solve(f, y0, t0, t1)` next to `Model(...).solve(t, p)` | `Model.from_function(f, ...)` | one way in, one kind of result |
| `states`, and `parameters` as names or values | `start` and `parameters` with values | one form, and the values are there as defaults |
| all parameters in each solve | only those that differ | shorter, as `remake` in Julia |
| `r.y["gut"]` | `r.y.gut` too | as in the model |
| `Jump` and `Event`, `jumps=` with two meanings, `doses=` | only `Event`; `events=` in the model, `schedule=` in the solve. A dose is `Event(add("gut"))` | one idea, as the callbacks in Julia; SciPy, Diffrax, SBML and MATLAB say event; in Julia a jump is random |
| the form of a schedule depends on how many arguments a function takes | pairs for `add(state)` and `amount=True`, otherwise times | can be seen without reading the function |
| a dose before the start is dropped without a word | an error | a wrong result that nobody notices |
| `method=`, `rtol=` and more on four functions | `solver=BDF(...)` | one list of options; Diffrax does it so |
| BDF or Rodas5P, depending on the question | BDF | no change without a word |
| `Result`, `BatchResult`, JAX's own | `Solution` | code for one solve also works for many |
| `algebraic=["free"]` | `balance(a, b)` in the equation | said where it matters, and no expression that "has to be zero" |
| `Misfit`, `Observable`, `Measurement` | not in the package | fitting is the work of other tools; ours move to `workflows/`, as scripts that only use what is public |
| `Simulator` with one table of times | takes `Experiment`s; also `forward`, `backward` and `value_and_gradient` | all that an optimiser can ask of a solver |
| experiments are rows | `Experiment` | own times and doses, and unknowns that only some share, as PEtab's conditions |
| `sensitivities=` with directions | names or True | a direction is `forward` |
| no way backwards | `record=True`, then `r.backward` | what `grad` in JAX and `backward` in PyTorch ask for |
| `optimise=True` | `compile="optimized"` instead of `"quick"` | says what it does |
| `times`, `guard` | `sparse_dot`, `safe_where` | too general as public names |

### Checked before building

1. BDF is a good default for small models. At equal tolerance it takes about as long as Rodas5P, with a larger error.
2. Parameters that only `outputs` uses cost the solver nothing. The formulas show which they are.
3. In PEtab, a scale can differ between measurements of one experiment. That belongs to the workflow: `workflows/misfit.py` solves such an experiment once for each scale.
4. The way back exists for every method.

## 30 December 2026: how the solver computes derivatives

| Decision | | Why |
|---|---|---|
| A stop exactly at the start is answered by the solver, before the first step. A state saved there is the one after it | | a dose at the start with a movable time needs the settled state, and its way back belongs on the tape |
| ESDIRK in a DAE, when derivatives are asked for: saved states inside a step are moved onto the constraints | | the correction of a plain solve uses old factors, so it has no exact derivative |
| Radau: the system of the three stages is solved with the state's real and complex factors and rounds of correction, forward and back, and never factored whole | | it is three times as large; a few rounds do |
| Radau in a DAE: saved states inside a step stay as they are | | they are a fixed sum of the start and the stages, so their derivative is exact already |
| Solves with derivatives measure anew how fast Newton's method converges when the step size changed | | otherwise a stage could count as solved when it was not, and the derivative missed by up to 1e-5 |
| One tape for all methods. Starts, events, doses and saved states are shared, only the steps differ | | the rules there are the same |
| One-step methods (Runge-Kutta, ESDIRK, Radau, Rosenbrock): the exact derivatives of the steps taken | | an optimiser then sees a gradient that fits the values |
| Rosenbrock with second derivatives of the model | | cheap with SymEngine; without them the order falls from 4 to 1 or 2 |
| Keep all steps in memory for the way back, no checkpoints yet | | hundreds of MB for the largest models we test |
| States without a rate: their weights move to the others by one transposed solve | | |
| A singular `M` that is not diagonal gets no derivatives | | untested, and no Python model has one |
| BDF backwards: also through the steps taken, not a second equation solved backwards | | exact for the values returned, and 100 saved times cost nothing extra |
| The solver notes `J` and `df/dp` of every step ("tape"), instead of asking the model to go back in time. *Since 30 December only for models that do not say their `memory`* | | a model with events cannot be rewound |
| An event that changes the state needs one more function from the model: `back_event`, and `back_stop` for doses | | the only part the solver cannot find out itself |
| A recorded solve and sensitivity columns do not go together | | one or the other answers the question |
| DAEs: the derivative by the start of a state without a rate is 0 | | the solver finds that state from its constraint, so its start is only a guess |
| A dose at a movable time that switches the equations through a constraint: `NoDerivative` | | rare; an error is better than a wrong number |
| Two doses at one instant: the derivative holds for the order in which they were given | | in general there is no other; the slope differs if they change places |
| Second derivatives of a model are `curve` (dD/dy) and `curve_by_parameters` (dD/dp) of `D = df/dy k + tau df/dt`, each with a pattern | | the methods need them only along known `k` and `tau`, so two sparse matrices do and no array with three indices. `tau` covers df/dt |
| A Rosenbrock method without `curve`, or without an exact `time_slope` where `f` depends on the time, ends with `NoSensitivities` | | the derivative would fall to order 1 or 2 without a sign of it |
| Rosenbrock on the way back: new factors for each step | | all stages of a step have the same matrix, so one factorisation serves 3 to 19 solves |
| Rosenbrock: the columns are not in `Progress`, but next to it | | their arrays come from the model. In one struct with them, every write to the others costs a check of who owns the array: 3 to 5% more instructions for small models |
| In a batch, a system with columns is solved alone and not in SIMD lanes | | the columns fill the lanes already (`lu/many.blood`) |
| A recorded solve goes on after a dose that turns a switch just after it, at a time that can move. The gradient has NaN for the parameters that move the dose | | mostly nobody wants that derivative, and all others are right. Solves with columns, and events that do this, end with `NoDerivative` as before |
| In a DAE, ESDIRK measures the speed of Newton's method in every stage. The rest of the proposal, a floor for the kept speed, is not taken | | [error-control.md](error-control.md): the gain on the food web is clear, that on ODEs is not |
| Several events or doses at one instant in a DAE: before each answer after the first, the state is moved onto the constraints. If there is no such state, the solve ends as `Inconsistent` | | an answer that reads a state without a rate got its old value, without a sign. Moved after every answer, not only after those that change the state: one that switches the equations can break a constraint too |

## 30 December 2026: second derivatives of models from Python

| Decision | | Why |
|---|---|---|
| `D = df/dy k + tau df/dt` is derived with symbols for `k` and `tau`, which are inputs behind the others | | two more sparse matrices of the same form as the others |
| Made at the first solve with derivatives by a Rosenbrock method | | other methods never need them |
| In C they have their own function, `bde_model_curves` | | they come later than `bde_model_slopes`, or never |
| No list `WITH_DERIVATIVES` any more | | every stiff method has derivatives now, so it would be `STIFF` |

## 30 December 2026: integrals and steady states

| Decision | | Why |
|---|---|---|
| Integrals along the solve, as `integral(...)` inside `outputs` | |  |
| A start in a steady state, and repeated doses: much later. Nothing is built for them | | |
| An integral is a hidden state in the solver, and counts in its error test | *open* | exact derivatives both ways with nothing new in the solver; 5 to 13% more time |
| Only an `np.where` inside an integral stops the solver, not the others in `outputs` | *open* | the others do not change the solve |
| `integral` in `rhs` or in an event is an error that says to write a state | *open* | there the value would be needed during the solve, and a state is just as short |
| It starts at 0 in every solve | *open* | a solve that goes on from `r.y_end` does not know the one before |

## 30 December 2026: the interface for JAX and PyTorch

| Decision | | Why |
|---|---|---|
| `model.to_jax()` and `model.to_torch()` return an object whose `solve` has the arguments of `model.solve`. They replace `diffeqblood.jax.solve(model, ...)` and `diffeqblood.torch.solve(model, ...)` | | one way only |
| No `solve_many` in JAX: the error names `vmap` | | `vmap` does that |
| `sensitivities=` and `record=` are errors in both, which say what to use | *open* | the frameworks ask for derivatives by themselves |
| `to_jax()` of a model from `Model.from_function` is an error at once | *open* | before, it came at the solve |

## 30 December 2026: the shortest step

| Decision | | Why |
|---|---|---|
| The shortest step is `4 eps abs(t)`, or 1e-40 at `t = 0`, in one function for all methods | | relative to the length of the solve, it refused steps that a long solve needs at its start |
| The status then says why the last attempt failed; a finite error that is too large is `StepTooSmall`, no longer `NonFinite` | | "NaN or infinite" was wrong for it |
| The first step is at least four times the shortest one | | otherwise a solve far from `t = 0` ended without one attempt |

## 30 December 2026: explicit Runge-Kutta with events, saved times and derivatives

| Decision | | Why |
|---|---|---|
| Bs3, Dopri5 and Tsit5 are names of `StiffMethod` too, with the same interface as the others. `bde.solve` stays as the small loop for a plain solve of a closure | | one interface. `StiffMethod` is no longer a good name: *open* |
| They share the polynomial inside a step, the tape and the way back with ESDIRK, as the case `gamma = 0` | | the formulas are the same; one copy to read and test |
| The polynomial of Tsit5 and Dopri5 is the published one, that of Bs3 the cubic through both states and slopes | | for Tsit5 and Dopri5 it is that cubic with one more term, which ESDIRK has already |
| The error between steps counts where a saved time or an event needs a state there. It costs one evaluation for such a step | | without it that error was up to 9 times larger at loose tolerances; the price was at most 2% more steps with Tsit5 at 1e-5 and 1e-7 |
| In a recorded solve, a step times the largest eigenvalue of `J` stays below 1.5 | | at the edge of stability the derivative of the steps grows without bound; [sensitivities.md](sensitivities.md#explicit-runge-kutta) |
| A mass matrix is refused, also one that is not singular (`NotForDaes`) | | nothing needs it yet |
| The tape keeps the time and state of each point, and the way back computes `J` and df/dp there again. All methods; for Rosenbrock also the slopes of the stages, for the second derivatives | | BCR at 1e-9 needs 27,858 steps, and stored matrices do not fit in memory; [sensitivities.md](sensitivities.md#what-the-tape-keeps) |
| New in `Problem`: `memory_size`, `memory` and `recall`, and in `Ask`: `Memory` and `Recall`. A model that can change and does not say its memory keeps the matrices on the tape | | the way back must see the equations of that time |
| A model in Blood without events and stops needs none of them | | it has no occasion to change |
| Explicit methods estimate the largest eigenvalue from one `J` per step, at its end, instead of those of all stages | | the tape no longer has them. EGFR: the same 208 steps, and gradients equal to 4e-9 |
| Prepared models from Python: the flags of the switches are the memory | | their compiled functions read nothing else that changes |

## 30 December 2026: the explicit methods from Python

| Decision | | Why |
|---|---|---|
| `Bs3`, `Dopri5` and `Tsit5` for every model, with events, doses, sensitivities and `record`. The rule "`Tsit5` only for `Model.from_function`, without events" is gone | | so that they can be compared with other packages |
| `Model.from_function` uses the same loop for them as for the others, no longer the plain `bde.solve` | | one path; events and saved times come with it |
| There they get an empty pattern | | nothing asks for `J`, and a full pattern would need the square of the number of states |
| A `balance` or a mass matrix is refused before the solve | | as for `Rosenbrock23`; the solver itself would refuse it too |

## 30 December 2026: the LU is planned when a method needs it

| Decision | | Why |
|---|---|---|
| The first factorisation plans the LU, no longer `Stiff.new` | | explicit methods never need it, and for 1000 states with a full pattern it took 0.5 s (development build) |
| `solve_batch` takes `mut` work and plans before the threads start; `Stiff.ready` does the same for others who copy a `Stiff` | | otherwise each thread, and each batch, would plan again |

## 30 December 2026: names and caching of compiled models

| Decision | | Why |
|---|---|---|
| `compile="optimized"` instead of `compile="full"` | | it says what the compiler does more of |
| Compiled models will be saved on disk and loaded in a new session. A change of the model, the option or a version compiles again. After the first benchmark | | BCR takes about 100 s to compile, the same each time |
| The first benchmark compiles everything anew; later rounds may load, and show the measured compile time with its date. `--fresh` measures all again | | compile time is one of the things we measure |

## 30 December 2026: fewer stored zeros in the LU

| Decision | | Why |
|---|---|---|
| Blocks of up to 4 columns are joined only if fewer than 30 % of their numbers are zeros, and up to 16 columns 25 % (before: always, and 80 %) | | Akzo stored 7,171 numbers where KLU stores 1,600. Measured with `bench/lu`: factorisation 27 to 12 us and solve 7.8 to 4.0 us; lorenz96 100 to 48 and 21.5 to 17.4 us; egfr 361 to 325 and 14.8 to 13.6 us; brusselator with 8,192 states 7.0 to 6.4 ms and 327 to 293 us |
| Blocks of one and of two columns have their own loops in `Factors.solve` | | with fewer joins they are most of the blocks |

## 30 December 2026: large and very small matrices, and errors that are not a number

| Decision | | Why |
|---|---|---|
| Accelerate goes in for large blocks, although one of the limits set for the trial was missed: coagulation takes 100 ms, not 90 (166 before) | | nothing got clearly slower: cahn_hilliard 1.47 to 1.14 s, brusselator 0.73 to 0.66 s, bcr 14.6 to 12.9 s, nerve and foodweb the same. The rest of coagulation is mostly solving with the factors, where ours is the faster one, and the model itself |
| It is not linked. Python gives the library the addresses of `dgetrf`, `dtrsm` and `dgemm`, and the solver asks for them as it asks for the functions of a model (`Ask.Dense`) | | the library stays free of Apple's, so it builds on Linux, where another LAPACK can take the same place. Without addresses our own code does everything |
| A block goes there if it takes as much work as a full matrix of 32. The pair of complex matrices in Radau5, and the batches of four lanes, stay with our own code | | measured at 12, 20, 32, 64, 100 and 200 |
| The setting is `linear="auto"` or `"own"`, for all implicit methods: `BDF(linear="own")` | | an override is sometimes needed. `"own"` also gives the same rounding on every computer |
| Up to 6 states, the matrix is one full block with its own short code. No setting: the numbers are the same kind of numbers | | 10 to 18 % fewer instructions for robertson, 9 to 14 % for the doses. With a limit of 9, boehm (8 states) got slower |
| In a full matrix, the order of elimination is not searched | | that took 17 ms of the 120 of coagulation, for nothing |
| Two errors are joined by `larger`, never by `max` | | `max` drops a value that is not a number, so a step could be accepted with wrong derivatives |
| `Model.from_c`: only the equations come from C (`rhs`, and if you like `jacobian`, `by_parameters`, `by_time`). Start, parameters, events, doses and outputs stay in Python | | so parameters, batches, events and exact gradients work as in every other model |
| The C functions have plain names and take `(t, y, p, out)`. Their matrices are full, or have the entries of a pattern given in Python | | a file that is easy to write by hand |
| A C file is compiled with `cc -O3` for this processor, and saved like other code. The key is the text with all its headers | | a changed header is compiled again |
| Without df/dp and df/dy in C, gradients are refused. With Rosenbrock methods too, as they need second derivatives. Integrals in outputs are not built for C models | | clear errors rather than differences |
| Powers such as `r^(-3/2)` are compiled as `1 / (r sqrt(r))` | | a general power takes about 11 ns, ten times a root. pleiades with Tsit5: 2.37 to 0.60 ms, where Julia takes 2.10 |
| The sum of the slopes takes 32 states at a time, and the error estimate 16 | | lorenz96 with Tsit5: 2.6 to 2.1 ms with formulas, 1.58 to 1.39 ms with the model in C. Julia takes 0.92 ms: this one stays open, the rest should come from loops in the models |
| The products of the way back (`J' x`, `(df/dp)' x`) keep four sums at a time, and df/dp is written where it is needed instead of copied there | | gradient of egfr backwards with Tsit5: 121 to 44 ms (Julia 64.5), Kvaerno5 705 to 658 ms, BDF 115 to 104 ms |
| Forwards, the explicit methods multiply `J` with eight columns at a time, as the implicit ones do | | the same with Tsit5: 1294 to 525 ms (Julia 475) |
| The room for remembered steps is half of the computer's memory, shared equally by the solves of a call. No option. Beyond it the solve ends with status `TapeFull` (13 in the C interface), where `recorded` brings the limit in | | a clear error, before the computer gets slow; one number that nobody has to know |
| With `StiffMethod` renamed to `Method`, the trait for the tables of explicit methods is `Tableau`, and `solve_outside` is `integrate_outside` | | `Method` was taken, and it says better what it holds. Names in the C interface and in Python stay |

