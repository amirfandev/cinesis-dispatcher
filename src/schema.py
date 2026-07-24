"""Validation schema and failure taxonomy for the LLM extraction step.

Everything downstream of extraction is arithmetic. `ranking.py` divides a price by a sum
of haversine legs and compares the result against `min_rate_per_mile`. Arithmetic has no
opinion about whether its inputs are sane, so a latitude of 999, a `max_weight_lbs` of
`"16500"` or a missing `min_rate_per_mile` does not announce itself. It either raises a
TypeError from somewhere deep in the call stack or, worse, produces a confident and wrong
ranking. This module is the point where model output stops being a suggestion and becomes
data we are willing to compute on.

Two ideas carry the design:

Constraints are physical, not decorative. A latitude outside [-90, 90] is not a value
judgement, it is not a place. A driver with no trailer types cannot haul anything. Encoding
those as schema constraints means a bad extraction fails loudly at the boundary rather than
quietly at the ranking step, where the symptom (a strange load order) is several layers
from the cause.

Failures are classified, not just counted. `FailureKind` exists because the useful question
after a failed extraction is never "did it fail" but "what kind of broken was it". A model
that emits prose instead of JSON needs a different fix (prompt, response format, provider
settings) than a model that emits clean JSON with a hallucinated longitude (retry with
feedback, or a better model). Collapsing those into one boolean throws away the only
information that would tell you which lever to pull.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, List, Optional, Tuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

# Sanity ceilings. These are not business rules, they are unit-error tripwires.
# A legal US tractor-trailer grosses 80,000 lb and the heaviest realistic payload is well
# under 50,000, so 200,000 lb cannot be a truck's capacity: it is a model that confused
# kilograms for pounds, or added a digit. Likewise spot rates live between roughly $1 and
# $10 per mile, so a min_rate_per_mile of 1100 is the load's total price in the wrong
# field. Both are generous by several multiples, which is the point. A ceiling this loose
# never rejects a real driver, but it does catch the specific mistake where the model
# reports the right quantity in the wrong unit and every downstream comparison inverts.
MAX_PLAUSIBLE_WEIGHT_LBS = 200_000.0
MAX_PLAUSIBLE_RATE_PER_MILE = 100.0

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Latitude = Annotated[float, Field(ge=-90.0, le=90.0)]
Longitude = Annotated[float, Field(ge=-180.0, le=180.0)]


class FailureKind(str, Enum):
    """Why an extraction attempt did not produce a usable profile.

    The taxonomy is deliberately about the *shape* of the breakage rather than the field
    that broke, because the shape is what determines the response. Inheriting from `str`
    keeps these readable in logs and JSON-serialisable without a custom encoder.
    """

    # The model returned text that is not JSON at all: prose, an apology, a truncated
    # object. Retrying can help, but a persistent rate of this points at the request
    # (no JSON response format, a model too small to follow the instruction).
    UNPARSEABLE_JSON = "unparseable_json"

    # Valid JSON, but a required key is absent or empty. Usually the transcript genuinely
    # does not contain the fact, which makes this the one failure kind that a retry often
    # cannot fix. It is also the failure the old code turned into a TypeError raised from
    # inside a dataclass constructor.
    MISSING_FIELD = "missing_field"

    # The key is present with the wrong type, or a string that does not parse as a number.
    # This is the quiet one. `"16500"` reaching a comparison against a float is a bug that
    # produces no traceback on Python 3, just a wrong answer.
    WRONG_TYPE = "wrong_type"

    # The right type, outside the range the physical world allows. A hallucinated
    # longitude of 190 is well formed and completely wrong.
    OUT_OF_RANGE = "out_of_range"

    # The model returned nothing, or an empty object. Distinct from UNPARSEABLE_JSON
    # because an empty response usually means a truncated or filtered completion rather
    # than a formatting failure.
    EMPTY_RESULT = "empty_result"


# Maps pydantic v2 error type tags onto the taxonomy. Pydantic emits a stable machine
# readable `type` on every error, so we classify on that rather than pattern matching the
# human readable message, which changes between releases.
_RANGE_ERROR_TYPES = frozenset({
    "greater_than",
    "greater_than_equal",
    "less_than",
    "less_than_equal",
})

# An empty required string or an empty required list is reported by pydantic as a length
# constraint, but it means the model found no value. Downstream the consequence is
# identical to the key being absent, so it is classified as missing rather than range.
_EMPTY_VALUE_ERROR_TYPES = frozenset({
    "string_too_short",
    "too_short",
})


def classify_error_type(error_type: str) -> FailureKind:
    """Map a pydantic error tag to a FailureKind.

    Unknown tags fall through to WRONG_TYPE. That default is chosen so a pydantic upgrade
    that introduces a new tag degrades to a slightly imprecise label instead of raising a
    KeyError inside the error handler, which would replace a recoverable extraction
    failure with an unrecoverable crash.
    """
    if error_type == "missing":
        return FailureKind.MISSING_FIELD
    if error_type in _EMPTY_VALUE_ERROR_TYPES:
        return FailureKind.MISSING_FIELD
    if error_type in _RANGE_ERROR_TYPES:
        return FailureKind.OUT_OF_RANGE
    return FailureKind.WRONG_TYPE


@dataclass(frozen=True)
class ExtractionFailure:
    """One specific thing that was wrong with one attempt.

    Kept per field rather than per attempt because the retry prompt is only useful if it
    can name the exact field and the exact problem. "Your JSON was invalid" gets you
    another invalid guess; "current_lon: Input should be greater than or equal to -180,
    you sent 190.5" gets you a fix.
    """

    kind: FailureKind
    field: str
    message: str
    attempt: int
    received: Optional[str] = None

    def describe(self) -> str:
        """Render as a single feedback line for the retry prompt or a log."""
        line = f"{self.field}: {self.message}"
        if self.received is not None:
            line += f" (you sent: {self.received})"
        return line


@dataclass(frozen=True)
class ExtractionResult:
    """Outcome of an extraction, successful or not.

    Returning this instead of a bare dict is the difference between a caller that can make
    a decision and one that can only crash. A dict forces the caller to guess whether an
    absent key means the driver never mentioned it or the API timed out. Here, `profile is
    None` says it failed, `failures` says how, and `attempts` says how much it cost to find
    out. The raw responses are retained because the first question anyone asks about a
    failed extraction is what the model actually said.
    """

    profile: Optional["ExtractedProfile"]
    failures: List[ExtractionFailure] = field(default_factory=list)
    attempts: int = 0
    raw_responses: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when a validated profile is available."""
        return self.profile is not None

    def failure_kinds(self) -> List[FailureKind]:
        """Distinct kinds seen, in first-seen order. Useful for metrics and log lines."""
        seen: List[FailureKind] = []
        for failure in self.failures:
            if failure.kind not in seen:
                seen.append(failure.kind)
        return seen

    def summary(self) -> str:
        """One line suitable for an operator log."""
        if self.ok:
            return f"extraction succeeded after {self.attempts} attempt(s)"
        kinds = ", ".join(kind.value for kind in self.failure_kinds()) or "no failures recorded"
        return f"extraction failed after {self.attempts} attempt(s): {kinds}"


def _clean_number(value: Any) -> Any:
    """Normalise the formatting artefacts around a number, without guessing at meaning.

    The line drawn here matters more than it looks. `"16,500"` and `"$2.00"` are the same
    number wearing punctuation: there is exactly one reading, so stripping the separator
    and the currency symbol adds no interpretation. `"16.5k"`, `"about 16000"` and
    `"44000 lbs"` are different. Each needs a decision about scale or units, and a
    validator that starts making those decisions is silently doing the model's job while
    the caller believes it is doing arithmetic on a verified value.

    So anything beyond punctuation is passed through untouched and allowed to fail. The
    resulting error is fed back to the model, which is a far better guesser than a regex
    and, unlike the regex, has the transcript in front of it.

    Booleans are rejected outright. Pydantic accepts `True` as a float in lax mode, which
    would turn a latitude of `true` into 1.0: a real coordinate, off the coast of Africa,
    with nothing anywhere to indicate the value was invented.
    """
    if isinstance(value, bool):
        raise ValueError("Input should be a valid number, booleans are not accepted")
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "").replace("_", "")
        if cleaned.startswith("$"):
            cleaned = cleaned[1:].strip()
        return cleaned or value
    return value


class ExtractedProfile(BaseModel):
    """The contract the model must satisfy before its output is allowed downstream.

    Field names mirror `DriverProfile` in models.py so a validated instance hands over with
    `DriverProfile(**profile.model_dump())`. The mirror is deliberate rather than a shared
    base class: `DriverProfile` is the domain object the ranking code uses and should not
    grow a pydantic dependency, while this model is a boundary guard whose only job is to
    distrust its input. They change for different reasons.

    Every field is required except `notes`. The original prompt invited the model to emit
    null for anything it could not derive, which reads as helpful and is not: a null
    latitude reaches `haversine_miles` and raises a TypeError from inside a math call,
    several frames from the thing that actually went wrong. If a value cannot be
    determined, the honest outcomes are a documented estimate plus a note, or a hard
    failure. A silent null is neither.
    """

    # extra="ignore" rather than "forbid" on purpose. An unexpected key cannot corrupt the
    # ranking, since nothing reads it, so failing the whole extraction over one costs a
    # retry and buys nothing. The real risk from a drifting model is a *renamed* key
    # ("max_weight" for "max_weight_lbs"), and that is already caught: the field it was
    # supposed to fill comes back as MISSING_FIELD.
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    home_base: NonEmptyText
    home_lat: Latitude
    home_lon: Longitude

    current_location: NonEmptyText
    current_lat: Latitude
    current_lon: Longitude

    # Non-empty because a driver who runs no trailer types is not eligible for any load on
    # the board. The filter in ranking.py would return an empty result set and the reason
    # string would blame every load individually, which points the investigation at the
    # load board when the fault is in the profile.
    trailer_types: Annotated[List[NonEmptyText], Field(min_length=1)]

    # Strictly positive: a zero-capacity truck fails every weight check, again producing a
    # confusing all-rejected board rather than an error.
    max_weight_lbs: Annotated[float, Field(gt=0.0, le=MAX_PLAUSIBLE_WEIGHT_LBS)]

    # Zero is allowed. A driver who will take anything is unusual but real, and it is not
    # this layer's place to decide he is wrong.
    min_rate_per_mile: Annotated[float, Field(ge=0.0, le=MAX_PLAUSIBLE_RATE_PER_MILE)]

    # The audit trail for implied constraints. Optional because a transcript where the
    # driver states everything plainly needs no interpretation, though in practice one
    # never does.
    notes: List[NonEmptyText] = Field(default_factory=list)

    @field_validator(
        "home_lat", "home_lon", "current_lat", "current_lon",
        "max_weight_lbs", "min_rate_per_mile",
        mode="before",
    )
    @classmethod
    def _coerce_numeric(cls, value: Any) -> Any:
        return _clean_number(value)

    @field_validator("trailer_types", "notes", mode="before")
    @classmethod
    def _drop_blank_entries(cls, value: Any) -> Any:
        """Drop blank list entries before the length constraint is applied.

        Models pad lists with empty strings. Removing them is formatting cleanup, not
        interpretation, and it lets `min_length=1` mean what it says: a list of `[""]`
        should fail as empty rather than pass as a driver who runs one nameless trailer.
        Non-list input is handed straight to pydantic so the error stays a clean list_type.
        """
        if isinstance(value, list):
            return [item for item in value
                    if not isinstance(item, str) or item.strip()]
        return value


def failures_from_validation_error(
    error: ValidationError, attempt: int
) -> List[ExtractionFailure]:
    """Convert a pydantic ValidationError into classified, per-field failures."""
    failures: List[ExtractionFailure] = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"]) or "<root>"
        received = None
        if detail["type"] != "missing":
            received = _short_repr(detail.get("input"))
        failures.append(ExtractionFailure(
            kind=classify_error_type(detail["type"]),
            field=location,
            message=detail["msg"],
            attempt=attempt,
            received=received,
        ))
    return failures


def validate_payload(
    payload: Any, attempt: int
) -> Tuple[Optional[ExtractedProfile], List[ExtractionFailure]]:
    """Validate a parsed JSON payload against the schema.

    Returns the profile and an empty failure list, or None and every failure found.
    Pydantic reports all field errors at once rather than stopping at the first, which is
    what makes a single retry worth attempting: the model gets the complete list of
    problems in one message instead of being corrected one field at a time.
    """
    if payload is None or payload == {} or payload == []:
        return None, [ExtractionFailure(
            kind=FailureKind.EMPTY_RESULT,
            field="<root>",
            message="Model returned an empty result",
            attempt=attempt,
        )]

    if not isinstance(payload, dict):
        return None, [ExtractionFailure(
            kind=FailureKind.WRONG_TYPE,
            field="<root>",
            message="Top-level JSON must be an object with the profile fields",
            attempt=attempt,
            received=_short_repr(payload),
        )]

    try:
        return ExtractedProfile.model_validate(payload), []
    except ValidationError as error:
        return None, failures_from_validation_error(error, attempt)


def _short_repr(value: Any, limit: int = 80) -> str:
    """Compact repr for feedback and logs, truncated so one huge field cannot dominate."""
    text = repr(value)
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text
