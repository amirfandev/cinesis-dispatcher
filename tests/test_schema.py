"""The validation gate: what the schema accepts, what it refuses, and how it classifies.

These drive `validate_payload` directly with parsed payloads. Keeping them separate from
the extraction cases is deliberate: the gate is the single point where a bad value either
stops or gets through to the arithmetic, and the arithmetic never complains. A latitude of
191 divides just as happily as a real one.

Each case asserts on the FailureKind rather than the message text, because the kind is what
a caller branches on and the wording belongs to pydantic, which is free to change it.
"""
import dataclasses

import pytest

from src.models import DriverProfile
from src.schema import (
    MAX_PLAUSIBLE_RATE_PER_MILE,
    MAX_PLAUSIBLE_WEIGHT_LBS,
    FailureKind,
    validate_payload,
)


def kinds(failures):
    return [failure.kind for failure in failures]


def test_a_well_formed_payload_validates(payloads):
    profile, failures = validate_payload(payloads.valid(), attempt=1)

    assert failures == []
    assert profile is not None
    assert profile.max_weight_lbs == 16500.0
    assert profile.trailer_types == ["Hotshot", "Gooseneck"]


def test_a_validated_profile_hands_over_to_the_domain_object(payloads):
    """The two records are mirrors, not a shared base class, so nothing enforces the mirror
    except this. Rename a field on one side and the seam breaks here, rather than at a
    TypeError from inside a dataclass constructor on a live transcript."""
    profile, _ = validate_payload(payloads.valid(), attempt=1)

    dumped = profile.model_dump()
    assert set(dumped) == {f.name for f in dataclasses.fields(DriverProfile)}

    driver = DriverProfile(**dumped)
    assert driver.home_base == "San Antonio, TX"
    assert driver.trailer_types == ["Hotshot", "Gooseneck"]


def test_a_missing_required_field_is_classified_as_missing(payloads):
    profile, failures = validate_payload(payloads.without("min_rate_per_mile"), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.MISSING_FIELD]
    assert failures[0].field == "min_rate_per_mile"
    assert failures[0].attempt == 1


def test_a_string_where_a_number_belongs_is_classified_as_wrong_type(payloads):
    """The string "sixteen thousand" is not a number under any reading, so it is refused
    rather than interpreted."""
    profile, failures = validate_payload(
        payloads.having(max_weight_lbs="sixteen thousand"), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.WRONG_TYPE]
    assert failures[0].field == "max_weight_lbs"


def test_a_latitude_outside_the_globe_is_classified_as_out_of_range(payloads):
    """91.7 degrees north is a well formed float and not a place. Nothing downstream would
    notice: haversine returns a number for it, and the shortlist comes out wrong with no
    error raised anywhere in the run."""
    profile, failures = validate_payload(payloads.having(home_lat=91.7), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.OUT_OF_RANGE]
    assert failures[0].field == "home_lat"
    assert "91.7" in failures[0].received


def test_a_longitude_outside_the_globe_is_classified_as_out_of_range(payloads):
    profile, failures = validate_payload(payloads.having(current_lon=-190.25), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.OUT_OF_RANGE]
    assert failures[0].field == "current_lon"


def test_an_empty_payload_is_classified_as_empty_result():
    profile, failures = validate_payload({}, attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.EMPTY_RESULT]


def test_a_json_array_at_the_top_level_is_classified_as_wrong_type(payloads):
    profile, failures = validate_payload([payloads.valid()], attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.WRONG_TYPE]
    assert failures[0].field == "<root>"


def test_a_boolean_is_not_accepted_as_a_coordinate(payloads):
    """The sharpest argument for a gate that does more than check types.

    Pydantic in lax mode reads `True` as 1.0. A latitude of `true` would become a valid
    coordinate in the Gulf of Guinea, clear every range check, and yield a complete ranking
    built on a place the driver has never been, with nothing in the output to flag it.
    """
    profile, failures = validate_payload(payloads.having(home_lat=True), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.WRONG_TYPE]


def test_numeric_punctuation_is_stripped_rather_than_rejected(payloads):
    """Both "16,500" and "$2.00" have exactly one reading each. Bouncing them back to the
    model would spend an API call to delete a comma."""
    profile, failures = validate_payload(
        payloads.having(max_weight_lbs="16,500", min_rate_per_mile="$2.00"), attempt=1)

    assert failures == []
    assert profile.max_weight_lbs == 16500.0
    assert profile.min_rate_per_mile == 2.0


@pytest.mark.parametrize("value", ["16.5k", "about 16000", "44000 lbs", "16500-ish"])
def test_numbers_needing_a_guess_about_scale_or_units_are_refused(payloads, value):
    """Where the coercion stops, and why it stops there. Every one of these needs a decision
    about magnitude or units. A validator making those decisions is doing the model's job
    while the caller believes it is holding a verified number. The refusal turns into an
    error that goes back to the model, which has the transcript and is the better guesser."""
    profile, failures = validate_payload(payloads.having(max_weight_lbs=value), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.WRONG_TYPE]


def test_an_empty_trailer_list_is_classified_as_missing_not_out_of_range(payloads):
    """Pydantic reports this as a length constraint. Downstream, a driver with no trailer
    types breaks in exactly the same way as the key being absent: every load on the board is
    rejected for equipment, and the reason strings point the investigation at the load board
    when the fault is in the profile. The taxonomy names the consequence."""
    profile, failures = validate_payload(payloads.having(trailer_types=[]), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.MISSING_FIELD]
    assert failures[0].field == "trailer_types"


def test_a_list_of_blank_strings_is_the_same_as_an_empty_list(payloads):
    """Models pad lists with empty strings. Dropping the blanks is formatting cleanup, and
    it lets the non-empty constraint mean what it says instead of admitting a driver who
    runs one nameless trailer."""
    profile, failures = validate_payload(payloads.having(trailer_types=["", "  "]), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.MISSING_FIELD]


def test_an_empty_home_base_is_classified_as_missing(payloads):
    profile, failures = validate_payload(payloads.having(home_base="   "), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.MISSING_FIELD]
    assert failures[0].field == "home_base"


def test_a_null_value_does_not_pass_as_an_omitted_optional(payloads):
    """The prompt used to invite `null` for anything the model could not derive, which reads
    as helpful and is not. A null latitude reaches `haversine_miles` and raises a TypeError
    from inside a math call, several frames from the thing that actually went wrong."""
    profile, failures = validate_payload(payloads.having(current_lat=None), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.WRONG_TYPE]
    assert failures[0].field == "current_lat"


def test_zero_capacity_is_refused(payloads):
    """A zero-capacity truck fails every weight check and produces an all-rejected board
    that looks like a bad day on the load board rather than a bad profile."""
    profile, failures = validate_payload(payloads.having(max_weight_lbs=0), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.OUT_OF_RANGE]


def test_a_zero_rate_floor_is_allowed(payloads):
    """A driver who will take anything is unusual and real. The gate is not the place to
    decide he is wrong about his own business."""
    profile, failures = validate_payload(payloads.having(min_rate_per_mile=0), attempt=1)

    assert failures == []
    assert profile.min_rate_per_mile == 0.0


def test_a_weight_in_the_wrong_unit_trips_the_sanity_ceiling(payloads):
    """The tripwire case: a capacity in a unit nobody hauls in. The ceiling sits several
    times above any real rig, so it never rejects a legitimate driver, but it does catch the
    model reporting the right quantity in the wrong unit."""
    profile, failures = validate_payload(
        payloads.having(max_weight_lbs=MAX_PLAUSIBLE_WEIGHT_LBS + 1), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.OUT_OF_RANGE]


def test_a_load_price_landing_in_the_rate_field_trips_the_sanity_ceiling(payloads):
    """A figure like 1100 is a load's total price, not a per-mile rate. Left alone it inverts every
    comparison downstream, silently: every load on the board fails the floor and the output
    is an empty shortlist with plausible looking reasons attached to each rejection."""
    profile, failures = validate_payload(
        payloads.having(min_rate_per_mile=MAX_PLAUSIBLE_RATE_PER_MILE + 1), attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.OUT_OF_RANGE]


def test_an_unexpected_key_is_ignored_rather_than_fatal(payloads):
    """An extra key cannot corrupt the ranking because nothing reads it, so failing the
    extraction over one costs a retry and buys nothing. The drift that does matter, a
    renamed key, still surfaces as MISSING_FIELD on the field it was supposed to fill."""
    profile, failures = validate_payload(
        payloads.having(confidence=0.91, model_version="2026-07"), attempt=1)

    assert failures == []
    assert not hasattr(profile, "confidence")


def test_a_renamed_key_is_caught_as_a_missing_field(payloads):
    drifted = payloads.without("max_weight_lbs")
    drifted["max_weight"] = 16500

    profile, failures = validate_payload(drifted, attempt=1)

    assert profile is None
    assert kinds(failures) == [FailureKind.MISSING_FIELD]
    assert failures[0].field == "max_weight_lbs"


def test_every_problem_in_a_payload_is_reported_in_one_pass(payloads):
    """This is what makes a single retry worth paying for. The model gets the complete list
    of what was wrong in one message, instead of being corrected one field at a time across
    four round trips."""
    broken = payloads.without("home_base")
    broken.update(home_lat=120.0, max_weight_lbs="heavy", trailer_types=[])

    profile, failures = validate_payload(broken, attempt=1)

    assert profile is None
    assert len(failures) == 4
    assert {f.field for f in failures} == {
        "home_base", "home_lat", "max_weight_lbs", "trailer_types"}
    assert set(kinds(failures)) == {
        FailureKind.MISSING_FIELD, FailureKind.OUT_OF_RANGE, FailureKind.WRONG_TYPE}


def test_notes_default_to_empty_and_are_not_required(payloads):
    profile, failures = validate_payload(payloads.without("notes"), attempt=1)

    assert failures == []
    assert profile.notes == []


def test_a_failure_describes_itself_with_the_field_and_what_was_sent(payloads):
    """`describe()` goes verbatim into the retry prompt, so it has to name the field and
    quote the rejected value. "Your JSON was invalid" earns another invalid guess."""
    _, failures = validate_payload(payloads.having(home_lat=91.7), attempt=1)
    described = failures[0].describe()

    assert described.startswith("home_lat:")
    assert "91.7" in described


def test_a_missing_field_failure_does_not_claim_a_received_value(payloads):
    """Nothing was sent, so there is nothing to quote. Printing `None` there would read as
    the model having sent a null, which is a different failure with a different fix."""
    _, failures = validate_payload(payloads.without("home_lon"), attempt=1)

    assert failures[0].received is None
    assert "you sent" not in failures[0].describe()
