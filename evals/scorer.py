"""Deterministic scoring of an extraction result against a golden expectation.

No model runs here. Every verdict in this file is a comparison a person can reproduce with
a calculator, which is the property that makes a score worth quoting: a number produced by
asking a model whether another model did well moves when either model changes, and neither
movement is visible.

The scoring rules, and the reasoning behind each threshold:

**Text fields** (`home_base`, `current_location`) are compared after case folding and
whitespace collapsing. That is the whole normalisation. "san antonio, tx" and
"San  Antonio, TX" are one answer written twice. "San Antonio, Texas" is not folded into
"San Antonio, TX", and neither is "SAT": the prompt names one format, "City, ST", for both
fields, so a model answering in a different vocabulary has drifted off the contract and the
score should say so. A synonym table here would be a slow migration of the model's job into
the scorer.

Worth knowing what this check is and is not. Neither string is read by anything downstream:
the ranker measures from the coordinate fields and `main.py` only prints the text. So this
is scoring adherence to the stated output format, not the correctness of a value the
pipeline computes on, and a run losing points here should be read that way.

**Coordinates** are scored on distance, not equality. Two sources disagree about where a
city is by a few miles as a matter of course, because one publishes the centroid of the
incorporated area and the other publishes downtown: Houston moves about 4 miles between
those two definitions, Los Angeles about 10. Demanding equality would score a correct
answer as wrong and the harness would spend its life reporting noise.

The tolerance is 25 miles, chosen against two anchors. Below it: the spread between common
centroid sources for a US city, including sprawling ones, so a right answer passes.
Above it: nothing. Dallas and Fort Worth are 31 miles apart, so a model that names the
wrong city in the same metroplex still fails, which is the near miss that actually matters.

What the tolerance does not promise is that anything inside it leaves a ranking alone.
Coordinates feed three legs that usually run several hundred miles, so centroid error
usually moves the effective rate per mile by low single digits. The exposure is a short leg,
and a short leg is not only a short lane: `current_lat` and `current_lon` sit at one end of
the deadhead to the pickup, so a load originating in the city the truck is already parked in
has a zero-length first leg that absorbs the entire error. On the sample board that load is
L08 out of Dallas, and moving the driver's position 10 miles, well inside the tolerance, is
enough to swap L08 and L02 in the shortlist. The tolerance is set where it is because a
tighter one fails correct answers on centroid disagreement. The reordering is a limitation
of the metric, not a property it was chosen for.

**Numeric fields** get a relative tolerance, per field, because they are different kinds of
claim. `min_rate_per_mile` is usually quoted on the call ("above two bucks a mile"), so the
only legitimate wobble is formatting, and it gets 2 percent. `max_weight_lbs` is usually
inferred from the equipment the driver names, where 15,000 and 16,500 are the same judgement
about the same rig, so it gets 10 percent.

Both bands are per field rather than per case, and that is where they give. Case 04 quotes
no per-mile number at all: his floor is $1,600 a run over a lane he describes as "call it
four fifty loaded, give or take a few", and the expected 1.78 is 1600 over 900. A model that
takes the 450 he states lands on 1.7778 and passes with room. A model that reads his "few"
as ten miles either way moves 2.2 percent and fails, on arithmetic that is not obviously
wrong. Two percent is the right band for the cases where the driver states a rate outright,
and it is tighter than case 04's own transcript. Keying the tolerance off `inferred_fields`
would close that and is not worth the machinery for one case; what is worth doing is not
claiming the band covers a case it does not.

Ten percent on `max_weight_lbs` is the width of the inference, and it is not a claim that
anything inside the band screens the same rows. For case 01's hotshot it happens to be: no
row on the sample board sits between 14,850 and 18,150. For the van and reefer capacities in
cases 02, 06 and 07 it is not. Case 07's 43,000 spans 38,700 to 47,300, and the sample board
carries rows at 42,000, 45,000 and 46,500 inside that, so two answers that both score PASS
shortlist different loads. What the band does catch every time is the misread the golden set
is built around: 44,000 reported as the capacity of a 16,500 lb rig is 167 percent off.

**Notes** are scored on presence, not content, and only for cases where the golden set says
the transcript required interpretation. This is the deliberate cheap check. An LLM judge on
free text costs money on every rescore, returns a different verdict on Tuesday than on
Monday, and makes the measurement of a model depend on a model whose failure modes are the
thing being measured. Two human graders would not agree either: whether a note "adequately
explains" an inference is a matter of taste. What is not a matter of taste is whether the
dispatcher can see that a number was inferred at all, and that is exactly what presence
tests. Note quality is a human review question, and the runner stores every raw response so
a human can settle it without paying for anything.

The trigger comes from the case: the fields it names as inferred if it names any, otherwise
whether its expected profile carries notes of its own. The second reading is the golden set
saying this transcript cannot be turned into a profile without showing some work, which is
the same claim in less specific words.

**Cases expected to fail** get one verdict for the outcome and, when the case names the
fields that cannot be filled, a second for whether the refusal landed on one of them. A
transcript that never states a fact should produce a `missing_field` failure, and a run
that invents a plausible number instead has done the worst available thing: it produced
output nothing downstream will question. So a correct refusal scores as a pass, a refusal
with the wrong diagnosis scores as a fail (the taxonomy is what tells the operator which
lever to pull), and a fabricated profile scores as a fail.

Both verdicts read the last attempt's failures rather than the run's. `extract_profile`
accumulates failures across the retry loop, and grading the accumulated list lets a run
refuse on the first attempt, invent the same field on the second, and record a clean
refusal. `final_attempt_failures` is where that is cut off.

**Every field inside a case weighs the same** and the per-field breakdown is reported
alongside the total. Weights are where a metric gets tuned until it flatters the thing being
measured. A reader who thinks coordinates matter more than the home base string can apply
that opinion to the breakdown; the harness does not apply it for them.

Across cases the headline is the mean of the per-case fractions, so a case counts once no
matter how many checks applied to it. That is a choice and it is not a per-check average. A
profile case runs eight checks and the refusal case runs two, so one wrong check in the
refusal case moves the headline four times as far as one wrong check anywhere else.
Weighting by check count would make a case worth more for having more fields to get wrong,
which is backwards. `field_pass_rates` is what to read when the question is per check rather
than per case.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.geo import haversine_miles
from src.schema import ExtractionFailure, ExtractionResult, FailureKind

from .cases import GoldenCase

# See the module docstring for the reasoning. Both anchors, restated: 25 miles is wider than
# the disagreement between centroid sources for one city, and narrower than the 31 miles
# between Dallas and Fort Worth.
COORDINATE_TOLERANCE_MILES = 25.0

# Relative tolerance per numeric field. A stated number gets a formatting allowance; an
# inferred one gets the width of the inference.
RELATIVE_TOLERANCES: Dict[str, float] = {
    "min_rate_per_mile": 0.02,
    "max_weight_lbs": 0.10,
}

# A relative tolerance is undefined at zero, and zero is a legal value here: a driver who
# will take anything has a rate floor of 0. Those cases fall back to an absolute epsilon,
# which is float noise rather than a judgement.
ZERO_EPSILON = 1e-9

TEXT_FIELDS = ("home_base", "current_location")
COORDINATE_FIELDS = (
    ("home_coords", "home_lat", "home_lon"),
    ("current_coords", "current_lat", "current_lon"),
)
NUMERIC_FIELDS = ("max_weight_lbs", "min_rate_per_mile")

# The verdict slot used when the case is about whether extraction should have happened at
# all, rather than about any one field.
EXTRACTION_FIELD = "<extraction>"

# The verdict slot for "the refusal named a field the golden set says is genuinely absent".
FAILURE_FIELDS_FIELD = "<failure_fields>"


class Verdict(str, Enum):
    """Outcome of one field comparison.

    SKIPPED is not a soft fail. It means the check does not apply to this case (no inferred
    fields, so nothing requires a note) and it is excluded from the denominator. Counting a
    check that was never asked as either a pass or a fail would make the score depend on
    which cases happen to reach which fields.
    """

    PASS = "pass"
    FAIL = "fail"
    SKIPPED = "skipped"


@dataclass(frozen=True)
class FieldScore:
    """One field, one verdict, and the arithmetic that produced it.

    `detail` carries the numbers rather than just the outcome, because "home_coords: fail"
    sends somebody to re-derive the distance by hand while "home_coords: 41.2 mi from the
    expected centroid (tolerance 25 mi)" tells them whether the model picked the wrong
    suburb or the wrong state.
    """

    field: str
    verdict: Verdict
    detail: str

    @property
    def counted(self) -> bool:
        return self.verdict is not Verdict.SKIPPED

    @property
    def passed(self) -> bool:
        return self.verdict is Verdict.PASS

    def to_dict(self) -> Dict[str, Any]:
        return {"field": self.field, "verdict": self.verdict.value, "detail": self.detail}


@dataclass(frozen=True)
class CaseScore:
    """Every field verdict for one case, plus the two numbers derived from them.

    `score` is the fraction of applicable checks that passed and `strict_pass` is whether
    all of them did. Both are reported because they answer different questions. A run where
    every case gets six of seven fields right is not the same as a run where six cases are
    perfect and one is nonsense, and a single headline number cannot tell you which one you
    have.
    """

    case_id: str
    expectation: str
    fields: Tuple[FieldScore, ...]
    note: str = ""

    @property
    def counted_fields(self) -> Tuple[FieldScore, ...]:
        return tuple(field for field in self.fields if field.counted)

    @property
    def scoreable(self) -> bool:
        """False when nothing could be compared, usually a transport error mid-run.

        Unscoreable cases are held out of the totals rather than counted as failures. A
        dropped connection is a fact about the network, and letting it depress an accuracy
        figure would mean a bad afternoon on the provider's side reads as a worse model.
        """
        return bool(self.counted_fields)

    @property
    def passed_count(self) -> int:
        return sum(1 for field in self.counted_fields if field.passed)

    @property
    def score(self) -> float:
        counted = self.counted_fields
        return self.passed_count / len(counted) if counted else 0.0

    @property
    def strict_pass(self) -> bool:
        return self.scoreable and self.passed_count == len(self.counted_fields)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "expectation": self.expectation,
            "scoreable": self.scoreable,
            "strict_pass": self.strict_pass,
            "score": round(self.score, 4),
            "passed_fields": self.passed_count,
            "counted_fields": len(self.counted_fields),
            "note": self.note,
            "fields": [field.to_dict() for field in self.fields],
        }


@dataclass(frozen=True)
class RunScore:
    """The whole run, aggregated. Nothing here is weighted or adjusted."""

    cases: Tuple[CaseScore, ...]

    @property
    def scoreable(self) -> Tuple[CaseScore, ...]:
        return tuple(case for case in self.cases if case.scoreable)

    @property
    def unscoreable(self) -> Tuple[CaseScore, ...]:
        return tuple(case for case in self.cases if not case.scoreable)

    @property
    def strict_passes(self) -> int:
        return sum(1 for case in self.scoreable if case.strict_pass)

    @property
    def mean_field_score(self) -> Optional[float]:
        """Mean of the per-case field scores. None when nothing could be scored.

        A macro-average over cases, not a micro-average over checks: each case contributes
        its own pass fraction and then counts once. A case with two applicable checks
        therefore carries four times the weight per check of a case with eight. That is
        deliberate, since a case is a unit of "did the pipeline handle this call", but it
        does mean this number is not the fraction of all checks that passed.
        `field_pass_rates` is.

        None rather than 0.0 on purpose. A run where every case errored has no accuracy, and
        printing 0.00 would put a number in a results table that reads like a measurement.
        """
        scoreable = self.scoreable
        if not scoreable:
            return None
        return sum(case.score for case in scoreable) / len(scoreable)

    def field_pass_rates(self) -> Dict[str, Tuple[int, int]]:
        """field -> (passed, counted), in first-seen order. The breakdown that earns its
        keep: a run losing four points spread across four fields is a different problem
        from one losing four points all on coordinates."""
        rates: Dict[str, List[int]] = {}
        for case in self.cases:
            for field in case.counted_fields:
                bucket = rates.setdefault(field.field, [0, 0])
                bucket[0] += int(field.passed)
                bucket[1] += 1
        return {name: (passed, counted) for name, (passed, counted) in rates.items()}

    def to_dict(self) -> Dict[str, Any]:
        mean = self.mean_field_score
        return {
            "cases_total": len(self.cases),
            "cases_scored": len(self.scoreable),
            "cases_unscoreable": len(self.unscoreable),
            "strict_passes": self.strict_passes,
            "mean_field_score": round(mean, 4) if mean is not None else None,
            "field_pass_rates": {
                name: {"passed": passed, "counted": counted}
                for name, (passed, counted) in self.field_pass_rates().items()
            },
            "coordinate_tolerance_miles": COORDINATE_TOLERANCE_MILES,
            "relative_tolerances": dict(RELATIVE_TOLERANCES),
            "cases": [case.to_dict() for case in self.cases],
        }


def score_case(case: GoldenCase, result: ExtractionResult) -> CaseScore:
    """Score one extraction result against one golden case."""
    if case.expects_failure:
        return CaseScore(
            case_id=case.case_id,
            expectation=case.expectation,
            fields=tuple(_score_expected_failure(case, result)),
        )

    if result.profile is None:
        kinds = ", ".join(kind.value for kind in result.failure_kinds()) or "no failures"
        return CaseScore(
            case_id=case.case_id,
            expectation=case.expectation,
            fields=(FieldScore(
                EXTRACTION_FIELD, Verdict.FAIL,
                f"no profile after {result.attempts} attempt(s): {kinds}"),),
        )

    expected = case.expected_profile or {}
    actual = dict(result.profile.model_dump())
    return CaseScore(
        case_id=case.case_id,
        expectation=case.expectation,
        fields=tuple(score_profile(
            expected, actual,
            notes_required=case.notes_required,
            inferred_fields=case.inferred_fields,
        )),
    )


def score_error(case: GoldenCase, message: str) -> CaseScore:
    """A case the harness could not run at all, held out of the totals.

    Used when the completion function raises: a missing key, a dropped connection, a rate
    limit. `extract_profile` lets those propagate on purpose, since a transport problem is
    not a fact about the model's output, and the same reasoning applies one level up.
    """
    return CaseScore(
        case_id=case.case_id,
        expectation=case.expectation,
        fields=(FieldScore(EXTRACTION_FIELD, Verdict.SKIPPED, message),),
        note=f"not scored: {message}",
    )


def score_profile(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
    *,
    notes_required: bool = False,
    inferred_fields: Sequence[str] = (),
) -> List[FieldScore]:
    """Field by field verdicts for a profile that was produced and expected.

    Both dicts have been through `ExtractedProfile`, so every key is present and typed.
    That is why nothing here defends against a missing key: the gate already did, and a
    second layer of `.get(..., None)` would hide a golden set that had quietly gone stale.
    """
    scores: List[FieldScore] = []
    for field in TEXT_FIELDS:
        scores.append(_score_text(field, expected[field], actual[field]))
    for label, lat_key, lon_key in COORDINATE_FIELDS:
        scores.append(_score_coordinates(
            label,
            (expected[lat_key], expected[lon_key]),
            (actual[lat_key], actual[lon_key]),
        ))
    scores.append(_score_trailer_types(expected["trailer_types"], actual["trailer_types"]))
    for field in NUMERIC_FIELDS:
        scores.append(_score_numeric(field, expected[field], actual[field]))
    scores.append(_score_notes(notes_required, inferred_fields, actual["notes"]))
    return scores


def _score_text(field: str, expected: str, actual: str) -> FieldScore:
    """Case and whitespace folded, nothing else. See the module docstring."""
    if normalise_text(expected) == normalise_text(actual):
        return FieldScore(field, Verdict.PASS, f"{actual!r}")
    return FieldScore(field, Verdict.FAIL, f"expected {expected!r}, got {actual!r}")


def _score_coordinates(
    label: str,
    expected: Tuple[float, float],
    actual: Tuple[float, float],
) -> FieldScore:
    """Distance against the tolerance, with the distance reported either way.

    Reporting the miles on a pass matters as much as on a fail. A run where every
    coordinate lands 24 miles out is passing on a technicality and the operator should be
    able to see that coming before it starts failing.
    """
    miles = haversine_miles(expected[0], expected[1], actual[0], actual[1])
    within = miles <= COORDINATE_TOLERANCE_MILES
    detail = (f"{miles:.1f} mi from the expected centroid "
              f"(tolerance {COORDINATE_TOLERANCE_MILES:.0f} mi)")
    if not within:
        detail += f"; expected {expected[0]:.4f},{expected[1]:.4f}, " \
                  f"got {actual[0]:.4f},{actual[1]:.4f}"
    return FieldScore(label, Verdict.PASS if within else Verdict.FAIL, detail)


def _score_trailer_types(expected: Sequence[str], actual: Sequence[str]) -> FieldScore:
    """Set comparison. Order is an artefact of how the model wrote the list.

    Equipment is a membership question, and `ranking.py` already compares trailer names
    case-insensitively, so the scorer folds case the same way. It does not fold vocabulary,
    in either direction. "Dry Van" and "Van" may be one trailer to a person; to `ranking.py`
    they are two, and the two screen a board differently, so they are two answers here as
    well. Which one is right is the golden set's business, and it follows the extraction
    prompt, which asks for board vocabulary and gives "Dry Van" as its example.

    Worth being straight about the consequence: the sample board in `data/` posts that
    equipment as `Van`, so the prompt's convention and the shipped board disagree, and a
    profile saying "Dry Van" screens out every van row on it. That is a real gap in the
    pipeline (see the vocabulary note in the README) rather than something this function
    should paper over. Folding here would hide it and mark the model correct for an answer
    that empties a board.
    """
    expected_set = {normalise_text(name) for name in expected}
    actual_set = {normalise_text(name) for name in actual}
    if expected_set == actual_set:
        return FieldScore("trailer_types", Verdict.PASS, "{" + ", ".join(sorted(actual_set)) + "}")

    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)
    parts = []
    if missing:
        parts.append("missing " + ", ".join(missing))
    if extra:
        parts.append("extra " + ", ".join(extra))
    return FieldScore("trailer_types", Verdict.FAIL, "; ".join(parts))


def _score_numeric(field: str, expected: float, actual: float) -> FieldScore:
    """Relative tolerance, with an absolute fallback at zero."""
    tolerance = RELATIVE_TOLERANCES[field]
    if abs(expected) <= ZERO_EPSILON:
        within = abs(actual) <= ZERO_EPSILON
        detail = f"expected {expected:g}, got {actual:g} (exact match required at zero)"
        return FieldScore(field, Verdict.PASS if within else Verdict.FAIL, detail)

    relative = abs(actual - expected) / abs(expected)
    within = relative <= tolerance
    detail = (f"expected {expected:g}, got {actual:g} "
              f"({relative * 100:.1f}% off, tolerance {tolerance * 100:.0f}%)")
    return FieldScore(field, Verdict.PASS if within else Verdict.FAIL, detail)


def _score_notes(
    notes_required: bool, inferred_fields: Sequence[str], notes: Sequence[str]
) -> FieldScore:
    """Did the result carry a note where the transcript required interpretation.

    Presence only. The full argument is in the module docstring; the short version is that
    the objective property (a dispatcher can see the number was inferred) is the one worth
    measuring and it costs nothing to measure, while the subjective property (the note is a
    good explanation) costs a model call per rescore and never settles.
    """
    present = [note for note in notes if note.strip()]
    if not notes_required:
        return FieldScore(
            "notes", Verdict.SKIPPED,
            "the case records nothing that had to be inferred, so no note is required")

    if inferred_fields:
        because = f"{', '.join(inferred_fields)} had to be inferred"
    else:
        because = "the expected profile carries notes, so this transcript needs work shown"

    if present:
        return FieldScore("notes", Verdict.PASS, f"{len(present)} note(s) recorded; {because}")
    return FieldScore("notes", Verdict.FAIL, f"no notes recorded, and {because}")


def final_attempt_failures(result: ExtractionResult) -> List[ExtractionFailure]:
    """The failures from the last attempt, which is the attempt that decided the outcome.

    `extract_profile` accumulates failures across the whole retry loop. That is right for a
    log and wrong for grading a refusal: a run that omitted `trailer_types` on the first
    attempt and invented one on the second leaves `missing_field` on `trailer_types` in the
    history while shipping a profile built on a trailer nobody named. Reading the whole
    history would score that as a clean refusal. What ships is the last attempt, so the last
    attempt is what gets graded.
    """
    if not result.failures:
        return []
    final = max(failure.attempt for failure in result.failures)
    return [failure for failure in result.failures if failure.attempt == final]


def _distinct_kinds(failures: Sequence[ExtractionFailure]) -> List[FailureKind]:
    """Kinds seen, in first-seen order. `ExtractionResult.failure_kinds` over a subset."""
    seen: List[FailureKind] = []
    for failure in failures:
        if failure.kind not in seen:
            seen.append(failure.kind)
    return seen


def _score_expected_failure(
    case: GoldenCase, result: ExtractionResult
) -> List[FieldScore]:
    """The refusal case. A fabricated profile is the failure this check exists to catch."""
    wanted = case.expected_failure_kinds
    wanted_text = ", ".join(kind.value for kind in wanted) if wanted else "any failure"

    if result.profile is not None:
        return [FieldScore(
            EXTRACTION_FIELD, Verdict.FAIL,
            f"produced a profile after {result.attempts} attempt(s); the transcript does "
            f"not support one and the correct outcome is {wanted_text}")]

    failures = final_attempt_failures(result)
    seen = _distinct_kinds(failures)
    seen_text = ", ".join(kind.value for kind in seen) or "no failures recorded"
    if not wanted:
        outcome = FieldScore(EXTRACTION_FIELD, Verdict.PASS,
                             f"failed as expected on the last attempt: {seen_text}")
    elif any(kind in wanted for kind in seen):
        outcome = FieldScore(EXTRACTION_FIELD, Verdict.PASS,
                             f"last attempt failed with {seen_text}, expected {wanted_text}")
    else:
        outcome = FieldScore(
            EXTRACTION_FIELD, Verdict.FAIL,
            f"last attempt failed with {seen_text}, but the right diagnosis is "
            f"{wanted_text}, and the two point at different fixes")

    return [outcome, _score_failure_fields(case, failures)]


def _score_failure_fields(
    case: GoldenCase, failures: Sequence[ExtractionFailure]
) -> FieldScore:
    """Did the refusal land on a field the golden set says the transcript cannot support.

    One named field is enough to pass, and the detail reports the full overlap. The bar is
    set there because the claim being tested is that the run refused for a real reason, not
    that it enumerated every hole. A model that stops at the first missing field has still
    declined to invent anything, which is the behaviour worth having. A model that refuses
    over `home_base` on a call where the driver states his home base plainly has not, and
    that is what this catches.

    `failures` is the last attempt's, not the run's. See `final_attempt_failures`.
    """
    expected = case.expected_failure_fields
    if not expected:
        return FieldScore(
            FAILURE_FIELDS_FIELD, Verdict.SKIPPED,
            "the case names no fields for the refusal, so any correct kind is enough")

    named = {failure.field for failure in failures}
    hit = [field for field in expected if field in named]
    missed = [field for field in expected if field not in named]
    detail = f"last attempt refused on {', '.join(sorted(named)) or 'nothing'}; expected " \
             f"{', '.join(expected)}"
    if hit:
        if missed:
            detail += f" (not raised: {', '.join(missed)})"
        return FieldScore(FAILURE_FIELDS_FIELD, Verdict.PASS, detail)
    return FieldScore(FAILURE_FIELDS_FIELD, Verdict.FAIL, detail)


def score_run(scored_cases: Iterable[CaseScore]) -> RunScore:
    """Aggregate case scores. Kept separate so a caller can score cases as they arrive."""
    return RunScore(cases=tuple(scored_cases))


def normalise_text(value: str) -> str:
    """Case folded, internal whitespace collapsed. The only normalisation applied here."""
    return " ".join(str(value).split()).casefold()
