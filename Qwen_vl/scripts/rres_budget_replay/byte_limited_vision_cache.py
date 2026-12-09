"""Keep equal-budget native visual embeddings across successive original questions."""

from collections import OrderedDict
from contextlib import contextmanager

from scripts.rres_budget_replay.shared_cache import PairVisualCache


def tensor_bytes(value):
    return value.numel() * value.element_size()


class Embeddings(OrderedDict):
    def __init__(self, budget, max_grids):
        super().__init__()
        self.budget = budget
        self.max_grids = max_grids
        self.admit_new = True

    @property
    def retained_bytes(self):
        return sum(map(tensor_bytes, self.values()))

    def __setitem__(self, key, value):
        size = tensor_bytes(value)
        if size > self.budget or (not self.admit_new and key not in self):
            return
        self.pop(key, None)
        while len(self) >= self.max_grids or self.retained_bytes + size > self.budget:
            self.popitem(last=False)
        super().__setitem__(key, value)


class ByteLimitedVisionCache(PairVisualCache):
    """Use the stock feature path with LRU admission and bounded resident bytes."""

    def __init__(self, engine, *, byte_budget, max_grids=2):
        if byte_budget < 0 or max_grids < 1:
            raise ValueError("The resident budget must be nonnegative with a positive grid limit")
        super().__init__(engine)
        self.entries = Embeddings(byte_budget, max_grids)

    @property
    def retained_bytes(self):
        return self.entries.retained_bytes

    def has_grid(self, grid):
        return any(key[1] == tuple(grid) for key in self.entries)

    def clear(self):
        self.entries.clear()

    @contextmanager
    def request(self, *, keep_for_next, admit=True):
        if self.request_open:
            raise RuntimeError("Concurrent requests cannot share a serial visual bank")
        self.requests = 0
        self.entries.admit_new = admit
        try:
            with super().request(keep_for_next=keep_for_next) as trace:
                yield trace
        finally:
            self.entries.admit_new = True
            if not keep_for_next:
                self.clear()
        trace["resident_visual_bytes"] = self.retained_bytes
        trace["resident_visual_grids"] = [list(key[1]) for key in self.entries]
