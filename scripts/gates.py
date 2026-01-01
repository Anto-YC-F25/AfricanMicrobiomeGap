"""Clinical readiness gate definitions for the African microbiome mapping.

This module is the single source of truth for the six-gate funnel reported in
the paper. The figure script and any number quoted in ``main.tex`` derive from
the definitions here, so a change to a gate propagates everywhere.

A study passes gate ``g`` only if it passes every gate before it. The ordering
follows the order in which a modeller loses options: without a clinical
population there is no outcome label, and without an outcome label there is no
supervised task however deeply the samples are sequenced.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

Row = Mapping[str, str]


def _yes(row: Row, field: str) -> bool:
    return str(row.get(field, "")).strip().lower() == "yes"


def _completeness(row: Row) -> int:
    raw = str(row.get("metadata_completeness", "")).strip()
    return int(raw) if raw.isdigit() else 0


@dataclass(frozen=True)
class Gate:
    """One gate of the clinical readiness funnel.

    ``short`` is the label drawn on the figure. ``question`` is the plain
    question the gate asks, used in the caption and in the appendix table.
    """

    number: int
    short: str
    question: str
    predicate: Callable[[Row], bool]


GATES: Sequence[Gate] = (
    Gate(
        number=1,
        short="African-resident cohort",
        question="Does the study sample a population resident in an African country?",
        # Every row in studies.csv satisfies this by construction; the gate is
        # kept explicit so the funnel states its own denominator.
        predicate=lambda row: bool(str(row.get("countries", "")).strip()),
    ),
    Gate(
        number=2,
        short="Defined clinical population",
        question="Does the study enrol a defined disease or treatment population?",
        predicate=lambda row: str(row.get("population_type", "")).strip().lower() == "clinical",
    ),
    Gate(
        number=3,
        short="Drug exposure recorded",
        question="Does the study record medication or antibiotic exposure?",
        predicate=lambda row: _yes(row, "medication_recorded") or _yes(row, "antibiotic_recorded"),
    ),
    Gate(
        number=4,
        short="Clinical outcome recorded",
        question="Does the study record response, toxicity, progression, or survival?",
        predicate=lambda row: _yes(row, "clinical_outcome_recorded"),
    ),
    Gate(
        number=5,
        short="Longitudinal pre/post treatment",
        question="Does the study sample before and after treatment?",
        predicate=lambda row: (
            str(row.get("design", "")).strip().lower() == "longitudinal"
            and _yes(row, "pre_post_treatment")
        ),
    ),
    Gate(
        number=6,
        short="Reusable data and metadata",
        question="Is raw data public and paired with modelling-adequate metadata?",
        predicate=lambda row: (
            str(row.get("data_public", "")).strip().lower() == "yes"
            and _completeness(row) >= 2
        ),
    ),
)


def passes_through(row: Row, gate_number: int) -> bool:
    """True when ``row`` passes every gate up to and including ``gate_number``."""
    return all(gate.predicate(row) for gate in GATES if gate.number <= gate_number)


def funnel_counts(rows: Sequence[Row]) -> list[int]:
    """Cumulative pass count at each gate, in gate order."""
    return [sum(1 for row in rows if passes_through(row, gate.number)) for gate in GATES]


def retention(counts: Sequence[int]) -> list[float | None]:
    """Conditional retention r_g = n_g / n_{g-1}. First entry is None."""
    out: list[float | None] = [None]
    for previous, current in zip(counts, counts[1:]):
        out.append(current / previous if previous else 0.0)
    return out


def deep_sequenced(row: Row) -> bool:
    """True for studies that can resolve strain-level gene content."""
    return str(row.get("sequencing_method", "")).strip().lower() in {"shotgun", "multiomic"}


def largest_drop(counts: Sequence[int]) -> int:
    """Gate number at which conditional retention is lowest.

    This is the number the Results section quotes as the location of the
    binding constraint, so it is computed rather than eyeballed.
    """
    ratios = retention(counts)
    candidates = [(value, index) for index, value in enumerate(ratios) if value is not None]
    if not candidates:
        return GATES[0].number
    return GATES[min(candidates, key=lambda pair: pair[0])[1]].number
