"""Cumulative logical-work budgets. OS readahead and page cache are not measured."""
from __future__ import annotations

import math
from time import monotonic

DEFAULTS = {
    'max_total_bytes': 8 * 1024 ** 3,
    'max_total_elements': 2 ** 31,
    'max_total_read_bytes': 24 * 1024 ** 3,
    'max_seconds': 3600.0,
}


class BudgetExceeded(ValueError):
    pass


class Budget:
    def __init__(self, **limits):
        self.limits: dict[str, float | int] = {}
        for name in DEFAULTS:
            value = limits[name]
            if name == 'max_seconds':
                if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 86400:
                    raise ValueError(name + ' must be finite and in (0, 86400]')
                value = float(value)
            elif type(value) is not int or not 0 < value <= 2 ** 63 - 1:
                raise ValueError(name + ' must be a positive integer in [1, 2^63-1]')
            self.limits[name] = value
        self.started = monotonic()
        self.read_bytes = 0
        self.reserved_read_bytes = 0

    @property
    def max_seconds(self):
        return self.limits['max_seconds']

    def check_time(self):
        if monotonic() - self.started > self.max_seconds:
            raise BudgetExceeded('max_seconds exhausted')

    def read_allowance(self, requested):
        self.check_time()
        if type(requested) is not int or requested <= 0:
            raise ValueError('read request must be a positive integer')
        remaining = self.limits['max_total_read_bytes'] - self.read_bytes
        if remaining <= 0:
            raise BudgetExceeded('max_total_read_bytes exhausted')
        return min(requested, remaining)

    def read(self, amount):
        self.check_time()
        amount = int(amount)
        if amount < 0 or self.read_bytes + amount > self.limits['max_total_read_bytes']:
            raise BudgetExceeded('max_total_read_bytes exhausted')
        self.read_bytes += amount

    def reserve_reads(self, amount):
        """Record an estimate; descriptor reads charge actual bytes, never both."""
        self.check_time()
        amount = int(amount)
        if amount < 0:
            raise BudgetExceeded('invalid scheduled logical reads')
        self.reserved_read_bytes += amount

    def final_check(self):
        self.check_time()
        if self.read_bytes > self.limits['max_total_read_bytes']:
            raise BudgetExceeded('max_total_read_bytes exhausted')
