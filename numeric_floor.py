"""
Numeric questions whose answer stays at a known value unless something happens
before the deadline: the current record of an all-time-high or period-maximum
question, a count or total that can only grow, any value that can only move
one way. The forecast prompt asks each model for that value and the chance
nothing moves it ("Status quo value: X" / "Chance of no change: P%"); this
module puts that share of the distribution on the value and none on the side
where the outcome is impossible, within Metaculus's CDF limits.

Why the model's percentiles alone can't do it: forecasting-tools turns
P10..P90 into a 201-point CDF by linear interpolation and Metaculus's
standardization caps every bin at 0.19 and rescales the rest. So "P10 = P20 =
P40 = P60 = record" gives one bin 19%, spreads the remaining ~41% over every
bin, and keeps ~10% below the record (the tail below P10 runs down to the
lower bound). Here the share goes into whole bins starting at the bin that
holds the value, at most status_quo_bin_share() each, and the CDF below them
stays at STATUS_QUO_OUTSIDE (Metaculus still requires a small minimum slope
and, for an open bound, some mass beyond it; standardization adds that).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

from forecasting_tools import NumericDistribution, NumericQuestion, Percentile
from forecasting_tools.data_models.numeric_report import NumericDefaults

# Share of forecasting-tools' per-bin cap (0.19 for 200 bins: Metaculus's 0.2
# less 5%; 0.2 * 200 / bins for discrete questions) put in each status-quo bin,
# so standardization never rescales it.
STATUS_QUO_CAP_FRACTION = 0.95
# CDF just before the status-quo bins (floor) or 1 minus it just after (ceiling).
STATUS_QUO_OUTSIDE = 0.001
# Model percentiles are dropped if this close (in CDF height) to the block's end.
MIN_PERCENTILE_GAP = 0.005

_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


@dataclass(frozen=True)
class StatusQuo:
    value: float
    chance: float  # probability (0-1) that the answer stays at value


def parse_status_quo(text: str) -> StatusQuo | None:
    """The last "Status quo value: X" / "Chance of no change: P%" pair, or None (none, missing, unparsable)."""
    values = re.findall(r"Status quo value\W*:\W*([^\n]*)", text, flags=re.IGNORECASE)
    chances = re.findall(
        rf"Chance of no change\W*:\W*({_NUMBER})\s*%", text, flags=re.IGNORECASE
    )
    if not values or not chances:
        return None
    number = re.search(_NUMBER, values[-1].replace("$", ""))
    if number is None:
        return None
    chance = float(chances[-1].replace(",", "")) / 100
    if not 0 <= chance <= 1:
        return None
    return StatusQuo(value=float(number.group().replace(",", "")), chance=chance)


def status_quo_direction(
    percentiles: list[Percentile], value: float
) -> Literal["floor", "ceiling"] | None:
    """floor: the answer can only be >= value; ceiling: <= value; None: can't tell."""
    above = sum(p.value > value for p in percentiles)
    below = sum(p.value < value for p in percentiles)
    if above > below or (above == below == 0):
        return "floor"
    if below > above:
        return "ceiling"
    return None


class ExactBoundsDistribution(NumericDistribution):
    """
    forecasting-tools' NumericDistribution, except that declared values near a
    closed bound stay where they are. The parent moves every value within 1% of
    a closed bound (1 unit for ranges over 100) to bound +/- that buffer, which
    merges the first or last bins, so a status-quo share at a closed bound (a
    count that is already at the question's minimum) would land in the wrong
    bins. Values at or beyond a closed bound are dropped instead (the bound's
    own 0 or 1 point replaces them).
    """

    def _add_explicit_upper_lower_bound_percentiles(
        self, input_percentiles: list[Percentile]
    ) -> list[Percentile]:
        points = sorted(
            (
                p
                for p in input_percentiles
                if (self.open_lower_bound or p.value > self.lower_bound)
                and (self.open_upper_bound or p.value < self.upper_bound)
            ),
            key=lambda p: p.percentile,
        )
        if not points:
            return super()._add_explicit_upper_lower_bound_percentiles(input_percentiles)
        if not self.open_upper_bound:
            points.append(Percentile(percentile=1.0, value=self.upper_bound))
        elif self.upper_bound > points[-1].value:
            halfway = 1 - 0.5 * (1 - points[-1].percentile)
            points.append(Percentile(percentile=halfway, value=self.upper_bound))
        if not self.open_lower_bound:
            points.insert(0, Percentile(percentile=0.0, value=self.lower_bound))
        elif self.lower_bound < points[0].value:
            points.insert(0, Percentile(percentile=0.5 * points[0].percentile, value=self.lower_bound))
        return points


def exact_bounds_distribution(
    percentiles: list[Percentile], question: NumericQuestion
) -> ExactBoundsDistribution:
    """Like NumericDistribution.from_question, as an ExactBoundsDistribution."""
    return ExactBoundsDistribution(
        declared_percentiles=percentiles,
        open_upper_bound=question.open_upper_bound,
        open_lower_bound=question.open_lower_bound,
        upper_bound=question.upper_bound,
        lower_bound=question.lower_bound,
        zero_point=question.zero_point,
        cdf_size=question.cdf_size,
    )


def _locator(question: NumericQuestion) -> NumericDistribution:
    """A distribution with the question's bounds and scaling, used only to convert values <-> CDF locations."""
    return NumericDistribution.model_construct(
        declared_percentiles=[],
        open_upper_bound=question.open_upper_bound,
        open_lower_bound=question.open_lower_bound,
        upper_bound=question.upper_bound,
        lower_bound=question.lower_bound,
        zero_point=question.zero_point,
        cdf_size=question.cdf_size,
    )


def status_quo_bin_share(cdf_size: int | None) -> float:
    """Most of the status-quo share one bin takes (0.18 for 200 bins; a whole discrete outcome can take it all)."""
    cap = NumericDefaults.get_max_pmf_value(cdf_size or NumericDefaults.DEFAULT_CDF_SIZE)
    return min(1.0, STATUS_QUO_CAP_FRACTION * cap)


def status_quo_bins(chance: float, cdf_size: int | None) -> int:
    """How many bins a status-quo share of `chance` takes."""
    return max(1, math.ceil(chance / status_quo_bin_share(cdf_size) - 1e-9))


def _floor_points(
    points: list[tuple[float, float]], location: float, chance: float, bins: int
) -> list[tuple[float, float]]:
    """
    (CDF location, height) points for a floor at `location`: the model's points
    moved off the impossible side, then `chance` in whole bins from the start of
    the bin holding the floor, then the model's points above that.
    """
    first_bin = min(math.floor(location * bins + 1e-9), bins - 1)
    share = status_quo_bin_share(bins + 1)
    result = [(first_bin / bins, STATUS_QUO_OUTSIDE)]
    filled = 0.0
    edge = first_bin
    while filled < chance - 1e-12 and edge < bins:
        filled = min(chance, filled + share)
        edge += 1
        result.append((edge / bins, STATUS_QUO_OUTSIDE + filled))
    end_location, end_height = result[-1]
    for loc, height in points:
        if height <= end_height + MIN_PERCENTILE_GAP:
            continue  # inside the status-quo share
        previous_location = result[-1][0]
        result.append((max(loc, previous_location + 1e-6, end_location), height))
    return result


def apply_status_quo(
    percentiles: list[Percentile], question: NumericQuestion, status_quo: StatusQuo
) -> list[Percentile] | None:
    """
    The model's percentiles with `status_quo.chance` at `status_quo.value` and
    nothing on the impossible side, or None if it can't be applied (direction
    unclear, or the value is outside the question's range: an out-of-range
    share is already handled by the open-bound tail).
    """
    direction = status_quo_direction(percentiles, status_quo.value)
    if direction is None:
        return None
    if not question.lower_bound <= status_quo.value <= question.upper_bound:
        return None
    # Leave room for the minimum mass outside the status-quo bins.
    chance = min(status_quo.chance, 1 - 3 * STATUS_QUO_OUTSIDE)
    locator = _locator(question)
    bins = (question.cdf_size or 201) - 1
    location = locator._nominal_location_to_cdf_location(status_quo.value)
    points = sorted(
        (locator._nominal_location_to_cdf_location(p.value), p.percentile)
        for p in percentiles
    )
    if direction == "floor":
        built = _floor_points(points, location, chance, bins)
    else:
        # A ceiling is a floor seen from the other end of the axis.
        mirrored = sorted((1 - loc, 1 - height) for loc, height in points)
        built = sorted(
            (1 - loc, 1 - height)
            for loc, height in _floor_points(mirrored, 1 - location, chance, bins)
        )
    return [
        Percentile(percentile=round(height, 6), value=locator._cdf_location_to_nominal_location(loc))
        for loc, height in built
    ]


def status_quo_share(
    distribution: NumericDistribution, status_quo: StatusQuo, direction: Literal["floor", "ceiling"]
) -> tuple[float, float] | None:
    """
    (share in the status-quo bins, share on the impossible side) of the CDF that
    would be posted (after standardization), for the comment; None if the value
    is outside the range.
    """
    lower, upper = distribution.lower_bound, distribution.upper_bound
    if not lower <= status_quo.value <= upper:
        return None
    cdf = [p.percentile for p in distribution.get_cdf()]
    bins = len(cdf) - 1
    location = distribution._nominal_location_to_cdf_location(status_quo.value)
    span = status_quo_bins(status_quo.chance, len(cdf))
    if direction == "floor":
        first = min(math.floor(location * bins + 1e-9), bins - 1)
        last = min(first + span, bins)
        return cdf[last] - cdf[first], cdf[first]
    end = max(math.ceil(location * bins - 1e-9), 1)
    start = max(end - span, 0)
    return cdf[end] - cdf[start], 1 - cdf[end]
