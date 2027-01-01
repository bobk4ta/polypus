"""
Numeric questions whose answer stays at a known value unless something happens
before the deadline: the current record of an all-time-high or period-maximum
question, a count or total that can only grow, any value that can only move
one way. The forecast prompt asks each model for that value and the chance
nothing moves it ("Status quo value: X" / "Chance of no change: P%"); this
module puts that share of the distribution on the value, within Metaculus's CDF
limits. Step 36: the side the model calls impossible keeps 10%
(STATUS_QUO_SIDE_SHARE), because that judgment is itself sometimes wrong; the rest is
scaled to 90%. Also step 36: the tails beyond every model's P10 and P90
(tailed_distribution).

Why the model's percentiles alone can't do it: forecasting-tools turns
P10..P90 into a 201-point CDF by linear interpolation and Metaculus's
standardization caps every bin at 0.19 and rescales the rest. So "P10 = P20 =
P40 = P60 = record" gives one bin 19%, spreads the remaining ~41% over every
bin, and keeps ~10% below the record (the tail below P10 runs down to the
lower bound). Here the share goes into whole bins starting at the bin that
holds the value, at most status_quo_bin_share() each, with the CDF below them
at STATUS_QUO_OUTSIDE (apply_status_quo); status_quo_distribution then gives
that side its share.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
from forecasting_tools import DateQuestion, NumericDistribution, NumericQuestion, Percentile
from forecasting_tools.data_models.numeric_report import NumericDefaults

# Share of forecasting-tools' per-bin cap (0.19 for 200 bins: Metaculus's 0.2
# less 5%; 0.2 * 200 / bins for discrete questions) put in each status-quo bin,
# so standardization never rescales it.
STATUS_QUO_CAP_FRACTION = 0.95
# CDF just before the status-quo bins (floor) or 1 minus it just after (ceiling), before the side gets its share.
STATUS_QUO_OUTSIDE = 0.001
# Model percentiles are dropped if this close (in CDF height) to the block's end.
MIN_PERCENTILE_GAP = 0.005
# Step 36: share of the final distribution on the side the status quo calls impossible, next to the value and
# halving every bin or every SIDE_HALVING_RANGE of the range, whichever is larger; the rest is scaled to fit.
STATUS_QUO_SIDE_SHARE = 0.10
SIDE_HALVING_RANGE = 0.01
# Step 36: the tails beyond the model's first and last percentile halve over the distance to the next one
# (P10 to P20, P80 to P90), at least half a bin and this part of the distance between the first and the last.
TAIL_MIN_HALVING_SPAN = 0.05
# A uniform part of every shaped CDF, so a tail that has died out still rises and rounding never takes a bin
# under Metaculus's minimum slope (which standardization adds exactly).
UNIFORM_PART = 1e-5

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


# ---------------------------------------------------------------- CDF heights on the question's grid (step 36)

# `heights` is the CDF before standardization at the grid's locations 0, 1/bins, ..., 1 (bins = cdf_size - 1). All
# distances are CDF locations, so log-scaled questions work like linear ones.


def mirrored(heights: list[float]) -> list[float]:
    """The same distribution seen from the other end of the axis (an upper tail becomes a lower one)."""
    return [1 - h for h in reversed(heights)]


def with_lower_tail(
    heights: list[float], location: float, height: float, halving: float, open_bound: bool
) -> list[float]:
    """
    The CDF below `location` (where it is `height`) replaced by height * 2^(-distance / halving): what the
    formula gives at an open bound is the mass outside the range; at a closed one the tail is rescaled to end at 0.
    """
    bins = len(heights) - 1
    at_bound = 0.0 if open_bound else 2 ** (-max(location, 0.0) / halving)
    result = list(heights)
    for i in range(bins + 1):
        distance = location - i / bins
        if distance <= 1e-12:
            break
        result[i] = height * (2 ** (-distance / halving) - at_bound) / (1 - at_bound)
    return result


def with_side_share(heights: list[float], edge: int, open_bound: bool) -> list[float]:
    """
    A floor whose status-quo bins start at grid point `edge`: STATUS_QUO_SIDE_SHARE below it, the rest scaled to
    what is left, its shape kept. Unchanged when there is nothing below (the edge is a closed bound).
    """
    bins = len(heights) - 1
    below = heights[edge]
    if (edge == 0 and not open_bound) or below >= 1:
        return list(heights)
    keep = (1 - STATUS_QUO_SIDE_SHARE) / (1 - below)
    scaled = [STATUS_QUO_SIDE_SHARE + keep * (h - below) for h in heights]
    return with_lower_tail(
        scaled, edge / bins, STATUS_QUO_SIDE_SHARE, max(1 / bins, SIDE_HALVING_RANGE), open_bound
    )


def tail_halvings(points: list[tuple[float, float]], bins: int) -> tuple[float, float]:
    """(lower, upper) halving distance from the model's (location, height) points: P10 to P20 and P80 to P90."""
    locations, heights = [loc for loc, _ in points], [height for _, height in points]
    first, last = points[0], points[-1]
    least = max(0.5 / bins, TAIL_MIN_HALVING_SPAN * (last[0] - first[0]))
    double = float(np.interp(2 * first[1], heights, locations))
    half = float(np.interp(1 - 2 * (1 - last[1]), heights, locations))
    return max(double - first[0], least), max(last[0] - half, least)


class ShapedDistribution(ExactBoundsDistribution):
    """A distribution whose CDF before standardization is given on the grid; declared_percentiles are for display."""

    heights: list[float]

    def _get_cdf_at(self, cdf_location: float) -> float:
        bins = len(self.heights) - 1
        location = min(1.0, max(0.0, cdf_location))
        i = min(int(location * bins), bins - 1)
        height = self.heights[i] + (self.heights[i + 1] - self.heights[i]) * (location * bins - i)
        return (1 - UNIFORM_PART) * height + UNIFORM_PART * location


def _in_range(distribution: NumericDistribution, value: float) -> bool:
    slack = 1e-9 * (distribution.upper_bound - distribution.lower_bound)
    return distribution.lower_bound - slack <= value <= distribution.upper_bound + slack


def _grid_heights(distribution: NumericDistribution) -> list[float]:
    bins = (distribution.cdf_size or NumericDefaults.DEFAULT_CDF_SIZE) - 1
    return [distribution._get_cdf_at(i / bins) for i in range(bins + 1)]


def _shaped(
    distribution: NumericDistribution, heights: list[float], declared: list[Percentile] | None = None
) -> ShapedDistribution:
    fields = {name: getattr(distribution, name) for name in NumericDistribution.model_fields}
    if declared is not None:
        fields["declared_percentiles"] = declared
    return ShapedDistribution(**fields, heights=heights)


def tailed_distribution(
    percentiles: list[Percentile], question: NumericQuestion | DateQuestion
) -> ShapedDistribution:
    """
    NumericDistribution.from_question with both tails replaced (step 36). forecasting-tools puts half of the mass
    beyond P10 or P90 outside an open bound however far away it is and spreads the other half evenly up to it;
    here it halves over a distance taken from the model's own percentiles. Unchanged between them, and on a side
    whose outer percentile is already outside the range.
    """
    plain = NumericDistribution.from_question(percentiles, question)
    declared = plain.declared_percentiles
    heights = _grid_heights(plain)
    first, last = declared[0], declared[-1]
    # As the parent places them (it moves values at a closed bound a little inside), without its bound points.
    points = [
        (plain._nominal_location_to_cdf_location(p.value), p.percentile)
        for p in plain._add_explicit_upper_lower_bound_percentiles(declared)
        if first.percentile - 1e-9 <= p.percentile <= last.percentile + 1e-9
    ]
    lower, upper = tail_halvings(points, len(heights) - 1)
    if _in_range(plain, first.value):
        heights = with_lower_tail(heights, *points[0], lower, plain.open_lower_bound)
    if _in_range(plain, last.value):
        location, height = points[-1]
        heights = mirrored(
            with_lower_tail(mirrored(heights), 1 - location, 1 - height, upper, plain.open_upper_bound)
        )
    return _shaped(plain, heights)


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


def _first_bin(location: float, bins: int, mirrored: bool) -> int:
    """
    The bin that holds a floor at `location`. Metaculus counts a value exactly on a grid line in the bin below the
    line (step 37); seen from the other end of the axis (a ceiling, `mirrored`) that is the bin above it.
    """
    if mirrored:
        return min(math.floor(location * bins + 1e-9), bins - 1)
    return max(math.ceil(location * bins - 1e-9) - 1, 0)


def _floor_points(
    points: list[tuple[float, float]], location: float, chance: float, bins: int, mirrored: bool = False
) -> list[tuple[float, float]]:
    """
    (CDF location, height) points for a floor at `location`: the model's points
    moved off the impossible side, then `chance` in whole bins from the start of
    the bin holding the floor, then the model's points above that.
    """
    first_bin = _first_bin(location, bins, mirrored)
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
            for loc, height in _floor_points(mirrored, 1 - location, chance, bins, mirrored=True)
        )
    return [
        Percentile(percentile=round(height, 6), value=locator._cdf_location_to_nominal_location(loc))
        for loc, height in built
    ]


def status_quo_distribution(
    percentiles: list[Percentile], question: NumericQuestion, status_quo: StatusQuo
) -> ShapedDistribution | None:
    """
    The whole forecast of a model that stated a status quo (step 36): apply_status_quo's bins, the tail of
    tailed_distribution on the side where the answer can still move, and STATUS_QUO_SIDE_SHARE on the side the
    model calls impossible. None when apply_status_quo can't be applied.
    """
    built = apply_status_quo(percentiles, question, status_quo)
    if built is None:
        return None
    exact = exact_bounds_distribution(built, question)
    floor = status_quo_direction(percentiles, status_quo.value) == "floor"
    heights = _grid_heights(exact)
    bins = len(heights) - 1
    points = [(exact._nominal_location_to_cdf_location(p.value), p.percentile) for p in percentiles]
    shaped = [(exact._nominal_location_to_cdf_location(p.value), p.percentile) for p in built]
    halving_below, halving_above = tail_halvings(points, bins)
    location = exact._nominal_location_to_cdf_location(status_quo.value)
    if floor:  # seen from the other end, the side where the answer can still move is the lower one
        outer, halving, open_free, open_side = percentiles[-1], halving_above, exact.open_upper_bound, exact.open_lower_bound
        anchor = (1 - shaped[-1][0], 1 - shaped[-1][1])
        heights = mirrored(heights)
    else:
        outer, halving, open_free, open_side = percentiles[0], halving_below, exact.open_lower_bound, exact.open_upper_bound
        anchor = shaped[0]
        location = 1 - location
    if _in_range(exact, outer.value):
        heights = with_lower_tail(heights, *anchor, halving, open_free)
    heights = mirrored(heights)  # now the impossible side is the lower one
    edge = _first_bin(location, bins, mirrored=not floor)
    with_side = with_side_share(heights, edge, open_side)
    declared = built
    if with_side != heights:
        # For display: the built points at their new heights and a few points of the side.
        def scaled(height: float) -> float:
            return 1 - (1 - STATUS_QUO_SIDE_SHARE) * (1 - height) / (1 - STATUS_QUO_OUTSIDE)

        side = [(i / bins, with_side[i]) for i in range(max(0, edge - 4), edge) if with_side[i] > 0.001]
        if floor:
            shown = side + [(loc, scaled(height)) for loc, height in shaped]
        else:
            shown = [(loc, 1 - scaled(1 - height)) for loc, height in shaped]
            shown += sorted((1 - loc, 1 - height) for loc, height in side)
        declared = [
            Percentile(percentile=round(height, 6), value=exact._cdf_location_to_nominal_location(loc))
            for loc, height in shown
        ]
    return _shaped(exact, with_side if floor else mirrored(with_side), declared)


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
        first = _first_bin(location, bins, mirrored=False)
        last = min(first + span, bins)
        return cdf[last] - cdf[first], cdf[first]
    end = max(math.ceil(location * bins - 1e-9), 1)
    start = max(end - span, 0)
    return cdf[end] - cdf[start], 1 - cdf[end]
