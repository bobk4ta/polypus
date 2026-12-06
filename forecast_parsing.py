"""
Regex parsers for the final-answer formats the forecast prompts ask for
(main.py). They run first; the parser LLM is only called when one returns
None (an answer in another format, missing lines, units to convert). Each
takes the last occurrence in the text, so drafts earlier in a rationale are
ignored. No network, no LLM.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

PERCENTILES = (10, 20, 40, 60, 80, 90)

_PROBABILITY = re.compile(r"Probability\s*\**\s*:\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*%", re.I)
_PERCENTILE_LINE = re.compile(r"Percentile\s*(\d{1,2})\s*\**\s*:\s*\**\s*([^\n]*)", re.I)
_NUMBER = re.compile(r"^[^\d\-]{0,3}(-?\d[\d,]*(?:\.\d+)?)(.*)$")
_DATE = re.compile(r"^\W{0,3}(\d{4}-\d{2}-\d{2})(?:T(\d{2}:\d{2}:\d{2})Z?)?")
# After the number: a scale word or exponent means the value needs converting (left to the parser LLM).
_SCALE = re.compile(r"^\s*(e[+\-]?\d|x\s*10|×|k\b|m\b|bn?\b|thousand|million|billion|trillion|percent of)", re.I)
_LINE_START = r"^[\s*\-•\"'`]*(?:option[\s_]*)?"


def parse_binary(text: str) -> float | None:
    """The last "Probability: ZZ%" as a decimal, or None."""
    matches = _PROBABILITY.findall(text)
    if not matches:
        return None
    value = float(matches[-1])
    return value / 100 if 0 <= value <= 100 else None


def parse_options(text: str, options: list[str]) -> list[tuple[str, float]] | None:
    """
    "Option: probability" for every option (each one's last such line), as
    decimals in the question's option order; None unless all are found. The
    numbers are percentages if any has a % sign or is above 1 ("65 / 34 / 1"),
    otherwise decimals ("0.65 / 0.34 / 0.01").
    """
    found: list[tuple[str, float, bool]] = []
    for option in options:
        pattern = re.compile(
            _LINE_START + re.escape(option) + r"[\s*\"'`]*:\s*\**\s*(\d{1,3}(?:\.\d+)?)\s*(%?)",
            re.I | re.M,
        )
        matches = pattern.findall(text)
        if not matches:
            return None
        number, percent = matches[-1]
        found.append((option, float(number), bool(percent)))
    percentages = any(percent or value > 1 for _, value, percent in found)
    values = [(option, value / 100 if percentages else value) for option, value, _ in found]
    if any(not 0 <= value <= 1 for _, value in values):
        return None
    return values


def _percentile_lines(text: str) -> dict[int, str] | None:
    lines: dict[int, str] = {}
    for percentile, rest in _PERCENTILE_LINE.findall(text):
        lines[int(percentile)] = rest.strip().strip("*").strip()
    return lines if all(p in lines for p in PERCENTILES) else None


def parse_percentiles(text: str) -> list[tuple[int, float]] | None:
    """
    The six "Percentile N: value" lines (last occurrence of each) as numbers,
    non-decreasing; None if any is missing, isn't a plain number or carries a
    scale word ("1.2 million") or exponent.
    """
    lines = _percentile_lines(text)
    if lines is None:
        return None
    values = []
    for percentile in PERCENTILES:
        match = _NUMBER.match(lines[percentile].replace("$", "").replace("€", "").replace("£", ""))
        if not match or _SCALE.match(match.group(2)):
            return None
        try:
            values.append((percentile, float(match.group(1).replace(",", ""))))
        except ValueError:
            return None
    if any(a[1] > b[1] for a, b in zip(values, values[1:])):
        return None
    return values


def parse_date_percentiles(text: str) -> list[tuple[int, datetime]] | None:
    """The six "Percentile N: YYYY-MM-DD[THH:MM:SSZ]" lines as UTC datetimes, non-decreasing; else None."""
    lines = _percentile_lines(text)
    if lines is None:
        return None
    values = []
    for percentile in PERCENTILES:
        match = _DATE.match(lines[percentile])
        if not match:
            return None
        try:
            moment = datetime.fromisoformat(f"{match.group(1)}T{match.group(2) or '00:00:00'}")
        except ValueError:
            return None
        values.append((percentile, moment.replace(tzinfo=timezone.utc)))
    if any(a[1] > b[1] for a, b in zip(values, values[1:])):
        return None
    return values
