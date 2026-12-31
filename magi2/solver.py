"""From noise to a clip along the model's velocities. sigmas: share of noise in x at every step, from 1 to 0.
times(steps): where on the way from 1 to 0 the steps are. jumps(steps): those that can take over what the routed layers
changed in an earlier step."""
import torch


class Euler:
    @staticmethod
    def times(steps):
        return torch.linspace(1, 0, steps + 1)

    @staticmethod
    def jumps(steps):
        return {round(n * steps / 16) for n in (6, 8, 10, 11, 13, 14)} if steps >= 12 else set()

    def __init__(self, sigmas):
        self.sigmas = sigmas

    def step(self, i, x, v):
        """x of step i + 1 from x and the velocity at step i."""
        return x - v * (self.sigmas[i] - self.sigmas[i + 1])


class UniPC:
    """Second order with corrector, B2(h) (arXiv 2302.04867)."""

    @staticmethod
    def times(steps):
        """The first step is as small as one of Euler's 16: it settles what is in the picture, and larger ones make things up.
        The others are even in the log of signal to noise, so that the last ones, which make the details, are small."""
        first, last = torch.logit(torch.tensor([15 / 16, 0.01]))
        return torch.cat([torch.ones(1), torch.sigmoid(torch.linspace(first, last, steps - 1)), torch.zeros(1)])

    @staticmethod
    def jumps(steps):
        return set(range(steps - steps // 4, steps))

    def __init__(self, sigmas):
        self.sigmas, self.snr = sigmas, torch.log((1 - sigmas) / sigmas)
        self.clean = []  # what the model took for the finished clip at the last two steps

    def step(self, i, x, v):
        clean = x - self.sigmas[i] * v
        self.x = self.move(i - 1, clean) if i else x
        self.clean = self.clean[-1:] + [clean]
        return self.move(i)

    def move(self, i, end=None):
        """self.x of step i taken to step i + 1. end: clean of step i + 1 if it is known."""
        h, sigma, mean = self.snr[i + 1] - self.snr[i], self.sigmas[i + 1], self.clean[-1]
        grow = torch.expm1(-h)
        if i and sigma > 0:
            r = (self.snr[i - 1] - self.snr[i]) / h
            slope = (self.clean[-2] - mean) / r
        else:
            r, slope = -torch.inf, 0
        if end is None:
            mean = mean + slope / 2
        else:
            b1 = -(1 / h + 1 / grow)
            b2 = -(2 * b1 / h + 1 / grow)
            part = (b1 - b2) / (1 - r)
            mean = mean + part * slope + (b1 - part) * (end - self.clean[-1])
        return sigma / self.sigmas[i] * self.x - (1 - sigma) * grow * mean


SOLVERS = {"unipc": UniPC, "euler": Euler}
