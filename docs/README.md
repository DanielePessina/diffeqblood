# Documentation

`diffeqblood` solves ordinary differential equations (ODEs), and ODEs with constraints (DAEs), with events, many at once, and with exact derivatives. The solver is written in Blood, a compiled language. You can use it from Python without knowing Blood.

New here? [Getting started](getting-started.md): build the package, and solve a first model in a few minutes.

## Start here

| | |
|---|---|
| [Getting started](getting-started.md) | Install it, solve a first model, and check its numbers |
| [Examples](examples.md) | Seven complete programs to copy, and what they print |
| [Methods and tolerances](methods.md) | Which of the 19 methods to take, and how accurate the result is |

## How do I…

| I want to | Read |
|---|---|
| Give doses, or react when something crosses a limit | [Doses and events](doses-and-events.md) |
| Solve one model for many parameters | [Many solves](many-solves.md) |
| Find the parameters that explain measurements | [Fit a model to data](fitting.md) |
| Use a solve inside JAX or PyTorch | [JAX and PyTorch](jax-and-pytorch.md) |
| Find out why a solve fails, or looks wrong | [When a solve fails](failed-solves.md) |

## Look up

| | |
|---|---|
| [The Python package](python.md) | All parts of a model, a result and a solver |
| [Start with Blood](blood.md) | The same solver in a Blood program |
| [How it works](how-it-works.md) | What happens from a Python function to a result, and where the code is |

## In detail

You do not need these pages to use the package. They say exactly what it does, and why.

| Subject | |
|---|---|
| [Models from Python](models-from-python.md) | How a Python function becomes compiled equations, and the exact rules |
| [Events](events.md) | What counts as an event, and in which order things happen |
| [Sensitivities](sensitivities.md) | Derivatives by parameters, forwards and backwards |
| [Error control](error-control.md) | How the error reached compares with the tolerance |
| [LU or GMRES](gmres.md) | The two ways in which BDF solves its linear systems, and what that gains |
| [Keeping a Jacobian](jacobian-reuse.md) | When a Jacobian is kept for several steps |
| [Loops](loops.md) | How a large model becomes loops in machine code |
| [Sparse LU](sparse-lu.md) | The linear solver |

## Notes of the project

For those who work on the code: [Decisions](decisions.md) says what was decided about the design and the names, and why.

The code is on [GitHub](https://github.com/DanielePessina/diffeqblood). Its author is [Daniele Pessina](https://danielepessina.github.io/). The same solver in Rust: [diffeqrust](https://github.com/DanielePessina/diffeqrust).
