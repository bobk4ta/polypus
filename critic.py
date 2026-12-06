"""
Critique step (v5.1): the parts
that need no LLM and no question object, so they can be tested on their own.

After the drafts, one critic model (Gemini 3.8 Flash, else Azure gpt-5-mini;
main.py makes the call) reviews every draft against the research, the market
lines and the resolution criteria, and answers with one verdict line per draft
and its own forecast:

    VERDICTS:
    Draft 1: keep | error: none | <reason>
    Draft 2: discard | error: criteria | <reason>
    OWN FORECAST:
    <reasoning and a final answer in the drafts' format>

Aggregation is a weighted median: keep = one vote, down-weight = half a vote,
discard = no vote, the critic's own forecast = one vote. Weights are counted
in half votes, so the weighted median is the plain median of a list in which
each forecast is repeated `weight` times (with every draft kept and no critic
that is exactly v5.0's median).

A draft flagged with a factual or criteria error (and not kept) may be revised
by its own model, at most MAX_REVISIONS_PER_QUESTION per question; a revised
draft counts at least half a vote.

Three limits on the critic: verdicts are used only if every draft got one; if
it discards more than half of the drafts (or leaves fewer than two), its
discards count as half votes instead; and one model has one vote, so when the
critic is also the author of a draft (the Azure fallback), its forecast as the
critic replaces that draft instead of being added to it.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

KEEP, DOWN_WEIGHT, DISCARD = "keep", "down-weight", "discard"
ERRORS = ("none", "factual", "criteria")
OWN_FORECAST_MARKER = "OWN FORECAST"

# Votes in half-vote units.
VOTE_WEIGHTS = {KEEP: 2, DOWN_WEIGHT: 1, DISCARD: 0}
CRITIC_WEIGHT = 2
REVISED_MIN_WEIGHT = 1
MAX_REVISIONS_PER_QUESTION = 2
MIN_SURVIVING_DRAFTS = 2
MAX_REASON_CHARS = 400

# The final binary forecast (after the median) is kept inside these bounds.
BINARY_CLAMP = (0.02, 0.98)

_VERDICT_LINE = re.compile(
    r"^[\s*#>-]*draft\s+(\d+)\s*\**\s*[:|-]\s*\**\s*(keep|down[\s-]?weight|discard)\w*\**"
    r"(?:\s*\|\s*\**\s*error\s*\**\s*:\s*\**\s*([a-z]+)\**)?"
    r"(?:\s*\|\s*(.*))?$",
    re.I | re.M,
)
_MARKER = re.compile(r"^[\s*#>-]*own\s+forecast\s*\**\s*:?\s*\**\s*$", re.I | re.M)


@dataclass(frozen=True)
class Verdict:
    verdict: str  # KEEP, DOWN_WEIGHT or DISCARD
    error: str = "none"  # "none", "factual" or "criteria"
    reason: str = ""

    @property
    def flagged(self) -> bool:
        """A factual or criteria error that cost the draft votes: its model may revise it."""
        return self.verdict != KEEP and self.error in ("factual", "criteria")

    def text(self) -> str:
        label = self.verdict if self.error == "none" else f"{self.verdict}, {self.error} error"
        return f"{label}. {self.reason}".strip() if self.reason else f"{label}."


def split_answer(text: str) -> tuple[str, str]:
    """(the verdict part, the critic's own forecast); the second is "" without the marker line."""
    matches = list(_MARKER.finditer(text))
    if not matches:
        return text, ""
    return text[: matches[0].start()], text[matches[-1].end():].strip()


def parse_verdicts(text: str, drafts: int) -> list[Verdict] | None:
    """
    One Verdict per draft, in draft order, from the part before OWN FORECAST.
    None unless every draft has a verdict line (an incomplete review is not
    used at all). The last line for a draft wins; an unknown error word is
    "none"; lines for drafts that don't exist are ignored.
    """
    found: dict[int, Verdict] = {}
    for match in _VERDICT_LINE.finditer(split_answer(text)[0]):
        number = int(match.group(1))
        if not 1 <= number <= drafts:
            continue
        verdict = match.group(2).lower()
        verdict = DOWN_WEIGHT if verdict.startswith("down") else verdict
        error = (match.group(3) or "none").lower()
        reason = " ".join((match.group(4) or "").split()).strip("*_ ")
        reason = re.sub(r"^reason\s*:\s*", "", reason, flags=re.IGNORECASE)  # the format's own label, copied
        if len(reason) > MAX_REASON_CHARS:
            reason = reason[:MAX_REASON_CHARS].rsplit(" ", 1)[0] + " …"
        found[number] = Verdict(verdict, error if error in ERRORS else "none", reason)
    if len(found) != drafts:
        return None
    return [found[n] for n in range(1, drafts + 1)]


def vote_weights(verdicts: Sequence[Verdict]) -> tuple[list[int], str]:
    """
    (weight per draft in half votes, note). If the critic discards more than
    half of the drafts, or leaves fewer than MIN_SURVIVING_DRAFTS, its discards
    count as half votes: one model overruling most of the ensemble is more
    often the critic's mistake than theirs. The note says so ("" otherwise).
    """
    weights = [VOTE_WEIGHTS[v.verdict] for v in verdicts]
    discards = weights.count(0)
    if discards and (2 * discards > len(weights) or len(weights) - discards < MIN_SURVIVING_DRAFTS):
        softened = [weight or VOTE_WEIGHTS[DOWN_WEIGHT] for weight in weights]
        return softened, (
            f"the critic discarded {discards} of {len(weights)} drafts; its discards count as half votes"
        )
    return weights, ""


def revision_order(verdicts: Sequence[Verdict]) -> list[int]:
    """Indices of the flagged drafts, discards first (they would otherwise be lost), then in draft order."""
    flagged = [i for i, v in enumerate(verdicts) if v.flagged]
    return sorted(flagged, key=lambda i: (verdicts[i].verdict != DISCARD, i))


def expand_votes(predictions: Sequence[Any], weights: Sequence[int]) -> list[Any]:
    """Each prediction repeated `weight` times: the plain median of the result is the weighted median."""
    return [p for p, weight in zip(predictions, weights, strict=True) for _ in range(weight)]


def clamp_binary(probability: float) -> float:
    low, high = BINARY_CLAMP
    return max(low, min(high, probability))


@dataclass
class CritiqueRecord:
    """What the critique step did for one question: for the comment and the job summary."""

    page_url: str
    critic: str = ""  # label of the model that reviewed; "" = no critique (plain median)
    # One per draft: "<model> (<forecast>): <verdict>. <reason>[ Revised to ...]"
    draft_lines: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    own: str = ""  # the critic's own forecast, one line; "" = none
    plain: str = ""  # plain median of the drafts (v5.0's forecast), one line
    posted: str = ""  # the final forecast, one line (set when it is aggregated)
    revisions: int = 0  # revision requests sent

    def lines(self) -> list[str]:
        """Markdown lines, the same in the comment and the job summary."""
        if not self.critic:
            why = "; ".join(self.notes) or "not run"
            return [f"*Critic*: none ({why}); plain median of the drafts"]
        lines = [f"*Critic* ({self.critic}): verdict for each draft"]
        lines += [f"- {line}" for line in self.draft_lines]
        lines.append(f"- Critic's own forecast (one vote): {self.own or 'none (it could not be read)'}")
        if self.plain:
            lines.append(f"- Plain median of the drafts: {self.plain}")
        if self.posted:
            lines.append(f"- Posted (median of the surviving drafts and the critic): {self.posted}")
        lines += [f"- Note: {note}" for note in self.notes]
        return lines
