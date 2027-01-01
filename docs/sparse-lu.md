# Sparse LU

An implicit method solves linear systems with the matrix `M - h J` in every step. In a large model, most entries of that matrix are zero, always in the same places: it is **sparse**, with a fixed **pattern**. An **LU factorisation** writes it as a lower triangle `L` times an upper triangle `U`. After that, a solve is cheap. In large models, factorisations are most of the work, so `lu/` is made for them.

## The idea

- **Plan once per model.** The pattern does not change, so the order of the work is worked out once: `plan.blood`.
- **Few new entries.** Eliminating a column can put numbers where zeros were. The order of the columns decides how many. `lu.best_order` tries two ways, and keeps the better one: minimum degree (`order.blood`), which takes a column with few neighbours next, and nested dissection (`dissect.blood`), which cuts the graph of the matrix in two parts, again and again.
- **Dense blocks.** Columns with entries in the same rows are eliminated together, in a small full matrix. This is the multifrontal method. The time then goes into products of full matrices, which processors do well (`factor.blood`, `kernels.blood`).

The papers are named at the top of each file.

## Special cases

- **Up to 6 states**, looking for zeros takes longer than computing with them: the matrix is one full block, with short code of its own (`factor_tiny`, `solve_tiny`).
- **Full matrices** that are eliminated in their own order are one block already, column after column. They go to the elimination, or to the library of the next point, without being collected (`eliminate_full`).
- **Large blocks** can go to a LAPACK on the computer: `Factors.factor_with` hands them to a function that does what `Dense` says, once to eliminate the columns, once to subtract the product. From Python on a Mac that is Apple's Accelerate. `BDF(accelerate=False)` keeps everything in our code.
- **Four matrices at once** (`batch.blood`), one in each lane of a SIMD register, for batches with Rodas5P.
- **Complex matrices** (`complex.blood`) for Radau, **up to sixteen right sides at once** (`many.blood`) for sensitivities, and the **transposed matrix** (`transpose.blood`) for going backwards.

## What to keep in mind

`lu` swaps rows only inside a block, and the version for four matrices never does. For some matrices that makes a solution inaccurate, or a factorisation fail. Newton's method notices when its corrections do not shrink, and Rosenbrock methods check their solutions. The solver then takes a shorter step.
