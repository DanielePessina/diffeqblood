# Start with Blood

The solver is a Blood package with the name `bde`. This page is for programs in Blood. From Python, begin with [Start with Python](python.md).

## Set up

You need Blood 0.0.30 and Clang, see [Install](getting-started.md#install). There is no release yet. The way that we test is a package of your own in a copy of this repository:

1. Make a folder, such as `mine/`, and add `"mine"` to `members` in `workspace.blood`.
2. Put this in `mine/package.blood`:

```blood
Package {
    name: "mine"
    caps: [.Stdio, .Scheduler]
    deps: [Dep { name: "bde" }]
}
```

3. Write a program in `mine/main.blood`, such as the one [below](#a-model), and start it with `blood run --release mine.main`.

There are two ways to solve:

| | For |
|---|---|
| `bde.solve` | a plain solve of a problem that is not stiff, from a closure |
| `bde.integrate` | everything else: all methods, events, saved times, derivatives, constraints |

Both change `y` in place, from the state at the start to the state at the end.

## The short way

```blood
let y: Vec<f64> = [1.0, 1.0]
let work = bde.Work.new()
let report = bde.solve<bde.Tsit5>({ t, y, dy =>
    dy[0] = 1.5 * y[0] - y[0] * y[1]
    dy[1] = -3.0 * y[1] + y[0] * y[1]
}, mut y, 0.0, 10.0, bde.Options { rtol: 1e-8, atol: 1e-8 }, mut work)
```

`y` is now the state at `t = 10`. `work` is memory that the solver uses again in the next solve. The other methods for `bde.solve` are `bde.Bs3` and `bde.Dopri5`. `bde.solve_fixed` takes steps of equal size, for a first look or for teaching.

## A model

For `integrate`, a model is a type that implements `bde.Problem`. Only `size` and `rhs`, the rates of change, are required. This drug goes from the gut to the blood, and leaves it. A second dose comes at 24 hours. The two blocks here are one file, `mine/main.blood`.

```blood
namespace mine

@derive(Copy)
pub struct Drug { ka: f64 = 1.0, ke: f64 = 0.1 }

impl bde.Problem for Drug {
    fn size(p: Drug) -> u64 { 2 }
    fn rhs(mut p: Drug, t: f64, y: [f64], mut out: [f64]) {
        let absorbed = p.ka * y[0]
        out[0] = -absorbed
        out[1] = absorbed - p.ke * y[1]
    }
    fn next_stop(p: Drug, t: f64) -> f64 {
        if t < 24.0 { 24.0 } else { std.f64.INFINITY }
    }
    fn on_stop(mut p: Drug, t: f64, mut y: [f64]) { y[0] += 50.0 }
}
```

Solve it, and save the states at three times:

```blood
pub fn main() fails { std.sys.IoError } {
    provide { std.sys.Host } {
        let model = Drug {}
        let y: Vec<f64> = [100.0, 0.0]
        let work = bde.Stiff.new(model)
        let saves = bde.Saves.at([12.0, 24.0, 48.0])
        let options = bde.Options { rtol: 1e-6, atol: 1e-9 }
        let report = bde.integrate(.Bdf, mut model, mut y, 0.0, 48.0, options, mut work, mut saves)
        // y[1] is 5.9543, the amount in the blood at 48 hours.
        std.sys.Stdio.write_out("${report.status}: ${y[1]} left, after ${report.accepted} steps\n")?
    }
}
```

- `saves.states` has one state after another: state `i` is `saves.states[i * n..(i + 1) * n]`, for `n` states.
- A state saved at the time of a dose is the one after it.
- Without saved times, pass `mut bde.Saves.none()`.
- Make `work` once per model, and use it for many solves.

## Did it work?

Always look at `report.status`. It is `.Success`, `.Stopped` if an event ended the solve, or the reason of a failure. `y` then belongs to the time `report.t`. The report also counts steps, evaluations and factorisations. All statuses are explained in `bde/solve.blood`.

## What else a model can tell

Each function below is optional. [bde/problem.blood](../bde/problem.blood) describes them all.

| Function | Says | Without it |
|---|---|---|
| `pattern` | which states each equation reads | the solver assumes that each reads all. Slow for large models |
| `jacobian` | the derivatives of the rates by the states | the solver takes differences |
| `mass` | the matrix `M` in `M y' = f(t, y)`. A singular one makes a DAE | `M` is the identity |
| `events`, `event`, `on_event` | functions to watch, and what to do where one crosses zero | no events |
| `next_stop`, `on_stop` | times at which the state changes, such as doses | no stops |
| `parameters`, `by_parameters`, ... | derivatives by the parameters | no sensitivities |

Examples: `models/small.blood` is the shortest, and has a DAE. `models/network.blood` has a pattern and a Jacobian. More on [events](events.md) and [sensitivities](sensitivities.md).

## Many solves

`solve_batch` solves many systems of one model on all cores. A function makes system `i`: its model and its start.

```blood
fn patient(i: u64) -> (Drug, Vec<f64>) {
    (Drug { ke: 0.05 + 0.01 * i.to_f64() }, [100.0, 0.0])
}

let work = bde.Stiff.new(patient(0).0)
let times: [f64; 2] = [24.0, 48.0]
let all = provide { std.tasks.PoolTasks } {
    bde.solve_batch(
        .Bdf, 100, { i => patient(i) }, 0.0, 48.0, bde.Options {}, mut work, times)
}
// all[5].y, all[5].report, all[5].saves.states
```

- Each system has its own steps and report, so one that fails does not affect the others.
- All systems must have the same pattern.
- `PoolTasks` shares the work among the cores, and needs `.Scheduler` in the `caps` of your package.
