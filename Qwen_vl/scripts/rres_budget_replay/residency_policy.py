"""A causal low-grid rebuild decision from same-runtime latency measurements."""

from dataclasses import dataclass
from math import isfinite


NATIVE, HIGH = "rres20", "uniform118"


@dataclass(frozen=True)
class Latency:
    """Matched cold and warm wall times, in a common unit and output-length band."""

    native_cold: float
    native_warm: float
    high_cold: float
    high_warm: float

    def __post_init__(self):
        if any(not isfinite(value) or value <= 0 for value in
               (self.native_cold, self.native_warm, self.high_cold, self.high_warm)):
            raise ValueError("Latency calibration must use finite positive paired measurements")

    @property
    def warm_high_premium(self):
        return max(0.0, self.high_warm - self.native_warm)

    def rebuild_price(self, both_fit):
        # With a single resident grid, a later high request can require a second build.
        native = max(0.0, self.native_cold - self.native_warm)
        return native if both_fit else native + max(0.0, self.high_cold - self.high_warm)


class RebuildPolicy:
    """Maintain the cost paid since high became the only usable image prefix."""

    def __init__(self):
        self.warm_high_premiums = 0.0

    def select(self, requested, resident, estimate, *, both_fit, allow_substitution=True):
        if requested not in (NATIVE, HIGH):
            raise ValueError(f"Unknown native whole-image profile: {requested}")
        if NATIVE in resident or HIGH not in resident or not allow_substitution:
            self.warm_high_premiums = 0.0
            return requested
        if requested == HIGH:
            if not both_fit:
                self.warm_high_premiums = 0.0
            return HIGH
        if estimate is None:
            self.warm_high_premiums = 0.0
            return NATIVE
        rent = self.warm_high_premiums + estimate.warm_high_premium
        if rent >= estimate.rebuild_price(both_fit):
            self.warm_high_premiums = 0.0
            return NATIVE
        self.warm_high_premiums = rent
        return HIGH
