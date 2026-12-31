"""The solvers on a normal distribution, whose way from noise is known. Usage, from the repository: python -m tests.test_solver"""
import torch

from magi2.model import SHIFT
from magi2.solver import SOLVERS


def error(name, steps, mean=0.7, deviation=0.3):
    t, shift = SOLVERS[name].times(steps), SHIFT["video"]
    solver = SOLVERS[name](shift * t / (1 + (shift - 1) * t))
    x = noise = torch.linspace(-2, 2, 9)
    for i, s in enumerate(solver.sigmas[:-1]):
        away = (x - (1 - s) * mean) / ((1 - s) ** 2 * deviation ** 2 + s ** 2)
        x = solver.step(i, x, s * away - mean - (1 - s) * deviation ** 2 * away)
    return (x - mean - deviation * noise).abs().max().item()


def test_solvers():
    for steps in 8, 16, 32:
        print(steps, "steps:", *(f"{name} {error(name, steps):.4f}" for name in SOLVERS))
    assert error("unipc", 8) < error("euler", 32) < error("euler", 16)


if __name__ == "__main__":
    test_solvers()
