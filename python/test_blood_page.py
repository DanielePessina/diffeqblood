"""Compiles and runs the programs of docs/blood.md from the page itself. Needs Blood, and takes a while: it compiles the solver."""
import re
import shutil
import subprocess
from math import exp
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

ROOT = Path(__file__).parents[1]
PAGE = (ROOT / "docs" / "blood.md").read_text()


def blocks(heading):
    """The code below a heading."""
    return re.findall(r"(?s)```blood\n(.*?)```", re.search(rf"(?ms)^## {heading}\n(.*?)(?=^## |\Z)", PAGE)[1])


@pytest.mark.skipif(shutil.which("blood") is None, reason="Blood is not on the PATH")
def test_the_programs_run(tmp_path):
    for part in ("bde", "lu"):
        shutil.copytree(ROOT / part, tmp_path / part)
    pin = re.search(r'toolchain: "[^"]+"', (ROOT / "workspace.blood").read_text())[0]
    (tmp_path / "workspace.blood").write_text(f'Workspace {{\n    members: ["bde", "lu", "mine"]\n    {pin}\n}}\n')
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "package.blood").write_text(blocks("Set up")[0])
    model, main = blocks("A model")
    (mine / "main.blood").write_text(f"{model}\n{main}")

    # The other two examples are not whole programs. Here they become one, which prints what they found.
    short, many = blocks("The short way")[0], blocks("Many solves")[0]
    system, solve = many.split("\n\n", 1)
    (mine / "more.blood").write_text(f"""namespace mine.more

{model.split("namespace mine", 1)[1]}
{system}

priv fn short() -> f64 {{
{short}
    if report.status == .Success {{ y[0] }} else {{ 0.0 }}
}}

pub fn main() fails {{ std.sys.IoError }} {{
{solve}
    provide {{ std.sys.Host }} {{
        std.sys.Stdio.write_out("${{short()}} ${{all[5].y[1]}} ${{all[5].saves.states[1]}} ${{all[5].report.status}}\\n")?
    }}
}}
""")

    def run(name):
        done = subprocess.run(["blood", "run", "--release", name], cwd=tmp_path, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout.split()

    status, left, *_ = run("mine.main")
    assert status == "Status.Success:" and abs(float(left) - 5.9543) < 5e-5
    prey, end, saved, status = run("mine.more.main")
    exact = solve_ivp(lambda t, y: [1.5 * y[0] - y[0] * y[1], -3 * y[1] + y[0] * y[1]], (0, 10), [1, 1], "DOP853", rtol=1e-11, atol=1e-12).y[0, -1]
    drug = lambda t: 100 / 0.9 * (exp(-0.1 * t) - exp(-t))  # Of system 5, whose `ke` is 0.1, after the first dose.
    np.testing.assert_allclose([float(prey), float(saved), float(end)], [exact, drug(24), drug(48) + drug(24) / 2], rtol=1e-5)
    assert status == "Status.Success"
