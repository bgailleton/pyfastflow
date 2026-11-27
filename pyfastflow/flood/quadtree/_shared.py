"""What the quadtree flood solvers share: the steady test.

Author: B.G (11/2026)
"""

import cupy as cp
import numpy as np


class SteadyState:
    """Tells when a transient flood has settled.

    Steady when the stored volume changes by at most ``balance`` of the rain and
    no leaf's depth by more than ``depth_change``, both held for ``held``
    simulated seconds. Past ``maximum`` simulated seconds since the first
    :meth:`update` after a :meth:`reset` it stops waiting. Needs rain. Call :meth:`reset` after a
    refinement: the leaves changed, so depths cannot be compared.

    Parameters
    ----------
    balance : float
        Share of the rain; 0.01 is 1 %.
    depth_change : float
        m per simulated minute.
    held, maximum : float
        Simulated seconds.

    Attributes
    ----------
    imbalance, rate, passing : float
        Last reading: share of the rain, m per simulated minute, seconds held.
    """

    def __init__(self, balance=0.01, depth_change=1.0e-4, held=300.0, maximum=21600.0):
        self.balance, self.depth_change = float(balance), float(depth_change)
        self.held, self.maximum = float(held), float(maximum)
        self.started = None
        self.reset()

    def reset(self):
        self.previous, self.volume, self.time, self.since = None, 0.0, 0.0, None
        self.started = None
        self.imbalance, self.rate, self.passing = float("inf"), float("inf"), 0.0

    def update(self, flood):
        """Compare with the last call; return ``"steady"``, ``"limit"`` or ``None``."""
        n, now = flood.tree.n, flood.time
        h, volume = flood.h[:n].copy(), flood.volume()
        if self.started is None:
            self.started = now
        if self.previous is not None and now > self.time:
            elapsed = now - self.time
            rain = max(flood.rain_total(), 1.0e-30)
            self.imbalance = abs(volume - self.volume) / elapsed / rain
            self.rate = float(cp.abs(h - self.previous).max()) / elapsed * 60.0
            if self.imbalance <= self.balance and self.rate <= self.depth_change:
                self.since = self.time if self.since is None else self.since
                self.passing = now - self.since
            else:
                self.since, self.passing = None, 0.0
        self.previous, self.volume, self.time = h, volume, now
        if self.since is not None and self.passing >= self.held:
            return "steady"
        return "limit" if now - self.started >= self.maximum else None
