"""Reference for the food web in models/foodweb.blood, by SciPy alone.

SciPy has no solver for DAEs. But the predators follow from the prey, `0 = f2(prey, predators)`, so Newton's
method finds them in each evaluation, and what is left is an ODE in the prey.
Run: uv run --with scipy tools/foodweb_reference.py
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import splu, spsolve

SIDE = 20
at = np.linspace(0, 1, SIDE)
x, y = np.tile(at, SIDE), np.repeat(at, SIDE)
line = diags([np.ones(SIDE - 1), -2 * np.ones(SIDE), np.ones(SIDE - 1)], [-1, 0, 1]).tolil()
line[0, 1] = line[-1, -2] = 2  # No flow through the walls.
line = line * (SIDE - 1) ** 2
spread = (kron(eye(SIDE), line) + kron(line, eye(SIDE))).tocsc()
food = 1 + 50 * x * y + 1000 * np.sin(4 * np.pi * x) * np.sin(4 * np.pi * y)


def matrix(prey, c):
    return (0.05 * spread + diags(-food + 1e4 * prey - 2 * c)).tocsc()


def hunt(prey):
    c = 1e4 * prey  # Without diffusion and growth this is it; the other solution, no predators, is far away.
    for _ in range(50):
        step = spsolve(matrix(prey, c), 0.05 * (spread @ c) + c * (-food + 1e4 * prey - c))
        c = c - step
        if np.max(np.abs(step / c)) < 1e-14:
            break
    else:
        assert np.max(np.abs(step / c)) < 1e-12
    return c


def slope(t, prey):
    return spread @ prey + prey * (food - prey - 0.5e-6 * hunt(prey))


def jacobian(t, prey):
    c = hunt(prey)
    follow = splu(matrix(prey, c)).solve(np.diag(-1e4 * c))
    return spread.toarray() + np.diag(food - 2 * prey - 0.5e-6 * c) - 0.5e-6 * prey[:, None] * follow


start = 10 + (16 * x * (1 - x) * y * (1 - y)) ** 2
print("t = 0", *(f"{v:.11e}" for v in hunt(start)[[0, 27, -1]]))
times = [1e-3, 1e-2, 1e-1, 1.0]
for method in ("Radau", "BDF"):
    s = solve_ivp(slope, (0, 1), start, method, times, jac=jacobian, rtol=1e-10 if method == "Radau" else 1e-9, atol=1e-10)
    print(method, s.message, s.nfev)
    for i, t in enumerate(times):
        prey = s.y[:, i]
        # The corner (0, 0), the point 7 to the right and 1 up, and the corner (1, 1).
        print(t, *(f"{v:.11e}" for v in [*prey[[0, 27, -1]], *hunt(prey)[[0, 27, -1]]]))
