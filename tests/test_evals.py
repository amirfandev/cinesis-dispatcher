"""The eval harness, checked without a model.

The scorer is the part of `evals/` that produces a number somebody will quote, and it is
the part with nothing external checking it. A wrong tolerance or an inverted comparison
still prints a clean table, and the table reads as authoritative either way. Every verdict
in `scorer.py` is arithmetic, so all of it can be driven offline, and these are that check.

Four claims are pinned down here. The golden set loads and every expectation in it survives
the production schema gate, which is what stops a malformed case from being discovered
halfway through a run that has already been paid for. The tolerances behave at the exact
numbers the scorer documents, above and below. The comparisons that are not equality
(coordinates by distance, trailer types by set, notes by presence) do what they claim. And
a rescore reproduces a run's scores from stored responses without reaching for a model,
proven by injecting a completer that raises if anything calls it.

Nothing here asserts an accuracy figure for any model. No model has been run.
"""
import json
import math

import pytest

from evals.cases import DEFAULT_GOLDEN_DIR, GoldenSetError, load_golden_set
from evals.run import RESULTS_SCHEMA_VERSION, main
from evals.scorer import (
    COORDINATE_TOLERANCE_MILES,
    EXTRACTION_FIELD,
    FAILURE_FIELDS_FIELD,
    RELATIVE_TOLERANCES,
    CaseScore,
    Verdict,
    score_case,
    score_error,
    score_profile,
    score_run,
)
from src.extraction import extract_profile
from src.geo import EARTH_RADIUS_MILES, haversine_miles
from src.schema import FailureKind, validate_payload

# The reference answer for the unit-level scorer cases. Built here rather than read from
# data/ or from the golden set, following the convention in conftest.py: a fixture that
# states its own preconditions can be read top to bottom, and an edit to the sample data
# cannot quietly change what a comparison is asserting.
GOLDEN_PROFILE = {
    "home_base": "San Antonio, TX",
    "home_lat": 29.4241,
    "home_lon": -98.4936,
    "current_location": "Dallas, TX",
    "current_lat": 32.7767,
    "current_lon": -96.7970,
    "trailer_types": ["Hotshot", "Gooseneck"],
    "max_weight_lbs": 16500.0,
    "min_rate_per_mile": 2.00,
    "notes": ["Capacity inferred from the hotshot gooseneck; the 44,000 lb figure was a "
              "load he was offered."],
}

# Every field the scorer compares on a profile case, and whether the notes check is one of
# them depends on the case. Both counts are named so a test that loses a check fails on the
# count rather than passing quietly with one fewer comparison.
FIELDS_WITHOUT_NOTES = 7
FIELDS_WITH_NOTES = 8


def _gate(payload):
    """Put a payload through the production schema gate, which is where scorer input
    comes from in a real run. A test that fed the scorer a raw dict could pass on a shape
    the pipeline would never produce."""
    profile, failures = validate_payload(payload, attempt=1)
    assert profile is not None, [failure.describe() for failure in failures]
    return dict(profile.model_dump())


def _score(actual_overrides=None, *, golden_overrides=None,
           notes_required=False, inferred_fields=()):
    """Score a profile that differs from GOLDEN_PROFILE only in the fields named.

    Returns field name -> FieldScore, so a case can assert on the verdict and on the
    arithmetic the scorer reported for it.
    """
    expected = _gate({**GOLDEN_PROFILE, **(golden_overrides or {})})
    actual = _gate({**GOLDEN_PROFILE, **(actual_overrides or {})})
    scores = score_profile(expected, actual,
                           notes_required=notes_required, inferred_fields=inferred_fields)
    return {score.field: score for score in scores}


def _miles_north(lat, miles):
    """A point exactly `miles` due north.

    Along a meridian the haversine reduces to R times the latitude difference, so this
    offset is exact rather than an approximation, and a case can sit 0.1 miles either side
    of the threshold without hand waving.
    """
    return lat + math.degrees(miles / EARTH_RADIUS_MILES)


def _refuse_to_be_called(*args, **kwargs):
    """Stands in for anything that would produce a completion. Reaching it is the bug."""
    raise AssertionError("this path must not reach a model")


def _load_golden_or_nothing():
    """The golden set, or an empty list so a broken set fails in one named test rather
    than as a collection error with no message."""
    try:
        return load_golden_set()
    except GoldenSetError:
        return []


GOLDEN = _load_golden_or_nothing()
PROFILE_CASES = [case for case in GOLDEN if not case.expects_failure]
FAILURE_CASES = [case for case in GOLDEN if case.expects_failure]


def _by_id(case):
    return case.case_id


def _correct_responses(case):
    """What a model would have to return for this case to score full marks.

    For a profile case that is the expected profile itself. For a case whose right answer
    is a refusal it is a payload with the unsupported fields absent, which is the response
    that produces `missing_field` on exactly those fields. Two copies, because the gated
    loop asks twice before it gives up.
    """
    if case.expects_failure:
        payload = {key: value for key, value in GOLDEN_PROFILE.items()
                   if key not in case.expected_failure_fields}
        return [json.dumps(payload), json.dumps(payload)]
    return [json.dumps(case.expected_profile)]


# ------------------------------------------------------------------------------------
# the golden set loads, and every expectation in it is one the pipeline could satisfy
# ------------------------------------------------------------------------------------

def test_every_golden_case_file_loads_through_the_harness():
    """The check that has to run before anybody spends money.

    A case file that fails to load takes its expectation with it, the run reports a smaller
    denominator and the score goes up. Comparing sources against the files on disk catches
    that directly: every JSON file under the golden directory has to have produced a case.
    """
    cases = load_golden_set()

    files = {path for path in DEFAULT_GOLDEN_DIR.rglob("*.json")
             if not path.name.startswith((".", "_"))}
    assert {case.source_path for case in cases} == files
    assert len({case.case_id for case in cases}) == len(cases)


@pytest.mark.parametrize("case", GOLDEN, ids=_by_id)
def test_every_golden_case_carries_one_unambiguous_expectation(case):
    assert case.transcript.strip()
    assert "\n" in case.transcript, "a one-line transcript is probably an unresolved path"
    assert bool(case.expected_profile) != case.expects_failure


@pytest.mark.parametrize("case", PROFILE_CASES, ids=_by_id)
def test_every_expected_profile_passes_the_production_schema_gate(case):
    """The golden answer goes through the same validation the model's answer does. A
    profile that could not survive the gate cannot be the correct answer to anything, and
    finding that out here costs nothing while finding it out mid-run costs the calls
    already made."""
    profile, failures = validate_payload(case.expected_profile, attempt=1)

    assert profile is not None, [failure.describe() for failure in failures]


@pytest.mark.parametrize("case", FAILURE_CASES, ids=_by_id)
def test_a_case_expecting_a_refusal_names_a_diagnosis_from_the_taxonomy(case):
    """The taxonomy is what tells an operator which lever to pull, so a refusal case that
    accepts any failure at all is not testing the thing it looks like it is testing."""
    assert case.expected_failure_kinds
    assert all(isinstance(kind, FailureKind) for kind in case.expected_failure_kinds)
    assert case.expected_failure_fields


def test_the_loader_rejects_a_golden_profile_that_would_not_pass_the_gate(tmp_path):
    """A latitude of 191 in a golden file is not a hard case, it is a typo. It has to
    surface at load time naming the field, not as a KeyError inside the scorer after the
    run is paid for."""
    (tmp_path / "broken.json").write_text(json.dumps({
        "case_id": "broken",
        "transcript": "Dispatcher: where are you?\nDriver: Dallas.",
        "expected_profile": {**GOLDEN_PROFILE, "home_lat": 191.0},
    }))

    with pytest.raises(GoldenSetError) as error:
        load_golden_set(tmp_path)

    assert "home_lat" in str(error.value)


def test_the_dry_run_lists_the_golden_set_and_calls_nothing(capsys, monkeypatch):
    monkeypatch.setattr("src.extraction.openai_completer", _refuse_to_be_called)

    exit_code = main(["--dry-run"])

    printed = capsys.readouterr().out
    assert exit_code == 0
    assert "no model calls were made." in printed
    for case in GOLDEN:
        assert case.case_id in printed


# ------------------------------------------------------------------------------------
# a perfect answer passes every check
# ------------------------------------------------------------------------------------

def test_a_perfect_match_passes_every_field():
    scores = _score(notes_required=True, inferred_fields=("max_weight_lbs",))

    assert len(scores) == FIELDS_WITH_NOTES
    assert all(score.verdict is Verdict.PASS for score in scores.values()), scores


@pytest.mark.parametrize("case", GOLDEN, ids=_by_id)
def test_the_expected_answer_scores_clean_end_to_end(case, scripted):
    """Every golden case, answered exactly as the golden set says it should be, through the
    real extraction loop and the real scorer.

    This is the self-consistency check, and it is not circular. It catches the golden set
    saying two things at once: a case that names `max_weight_lbs` as inferred but ships an
    expected profile with no notes would be unsatisfiable, because the notes check would
    fail on the very answer the file calls correct.
    """
    model = scripted(*_correct_responses(case))

    result = extract_profile(case.transcript, complete=model)
    score = score_case(case, result)

    assert score.strict_pass, [field.to_dict() for field in score.fields]
    assert score.score == 1.0


def test_a_profile_case_the_model_refuses_scores_zero_rather_than_skipping(scripted):
    """A refusal on a case whose transcript does support a profile is a failure to
    measure, not a case that cannot be measured. Skipping it would take it out of the
    denominator and raise the score for getting nothing done."""
    case = PROFILE_CASES[0]
    model = scripted("I can't help with that.", "I can't help with that.")

    score = score_case(case, extract_profile(case.transcript, complete=model))

    assert score.scoreable
    assert score.score == 0.0
    assert score.fields[0].field == EXTRACTION_FIELD
    assert "unparseable_json" in score.fields[0].detail


# ------------------------------------------------------------------------------------
# text fields: case and whitespace folded, and nothing else
# ------------------------------------------------------------------------------------

def test_a_text_field_is_folded_for_case_and_whitespace():
    scores = _score({"home_base": "san  antonio,   tx"})

    assert scores["home_base"].verdict is Verdict.PASS


def test_a_text_field_written_in_another_vocabulary_fails():
    """The prompt asks for "City, ST" and the load board writes "City, ST". Folding
    "Texas" into "TX" here would start migrating the model's job into the scorer, one
    synonym at a time, and hide a model drifting away from the format the pipeline reads."""
    scores = _score({"home_base": "San Antonio, Texas"})

    assert scores["home_base"].verdict is Verdict.FAIL
    assert "San Antonio, Texas" in scores["home_base"].detail


def test_the_two_text_fields_are_scored_separately():
    scores = _score({"current_location": "Houston, TX", "current_lat": 29.7604,
                     "current_lon": -95.3698})

    assert scores["home_base"].verdict is Verdict.PASS
    assert scores["current_location"].verdict is Verdict.FAIL


# ------------------------------------------------------------------------------------
# coordinates: scored on distance, at the documented 25 mile threshold
# ------------------------------------------------------------------------------------

def test_the_coordinate_tolerance_is_the_documented_twenty_five_miles():
    assert COORDINATE_TOLERANCE_MILES == 25.0


def test_a_coordinate_just_inside_the_tolerance_passes():
    inside = _miles_north(GOLDEN_PROFILE["home_lat"], 24.9)
    assert haversine_miles(GOLDEN_PROFILE["home_lat"], GOLDEN_PROFILE["home_lon"],
                           inside, GOLDEN_PROFILE["home_lon"]) == pytest.approx(24.9)

    scores = _score({"home_lat": inside})

    assert scores["home_coords"].verdict is Verdict.PASS


def test_a_coordinate_just_outside_the_tolerance_fails():
    outside = _miles_north(GOLDEN_PROFILE["home_lat"], 25.1)
    assert haversine_miles(GOLDEN_PROFILE["home_lat"], GOLDEN_PROFILE["home_lon"],
                           outside, GOLDEN_PROFILE["home_lon"]) == pytest.approx(25.1)

    scores = _score({"home_lat": outside})

    assert scores["home_coords"].verdict is Verdict.FAIL
    assert "25.1 mi" in scores["home_coords"].detail


def test_the_wrong_city_in_the_same_metroplex_still_fails():
    """The anchor above the tolerance, restated as a case. Dallas to Fort Worth is 31.0
    miles by the same function the ranker uses, so the near miss that matters is caught."""
    fort_worth = {"current_lat": 32.7555, "current_lon": -97.3308}
    assert haversine_miles(GOLDEN_PROFILE["current_lat"], GOLDEN_PROFILE["current_lon"],
                           fort_worth["current_lat"],
                           fort_worth["current_lon"]) == pytest.approx(31.0, abs=0.1)

    scores = _score(fort_worth)

    assert scores["current_coords"].verdict is Verdict.FAIL


def test_the_distance_is_reported_on_a_pass_as_well_as_a_fail():
    """A run whose coordinates all land 24 miles out is passing on a technicality, and the
    operator should be able to see it coming before it starts failing."""
    scores = _score({"home_lat": _miles_north(GOLDEN_PROFILE["home_lat"], 24.0)})

    assert scores["home_coords"].verdict is Verdict.PASS
    assert "24.0 mi" in scores["home_coords"].detail
    assert "tolerance 25 mi" in scores["home_coords"].detail


def test_the_two_coordinate_pairs_are_scored_separately():
    """Home base and current position feed different legs of the effective rate. Collapsing
    them into one verdict would hide which end of the trip the model got wrong."""
    scores = _score({"current_lat": 40.0, "current_lon": -80.0})

    assert scores["home_coords"].verdict is Verdict.PASS
    assert scores["current_coords"].verdict is Verdict.FAIL


# ------------------------------------------------------------------------------------
# trailer types: a set, folded for case and nothing else
# ------------------------------------------------------------------------------------

def test_trailer_types_in_a_different_order_pass():
    scores = _score({"trailer_types": ["Gooseneck", "Hotshot"]})

    assert scores["trailer_types"].verdict is Verdict.PASS


def test_trailer_types_pass_regardless_of_case():
    """`ranking.py` compares equipment case-insensitively, so the scorer folds the same
    way. Marking a model wrong for capitalisation the pipeline ignores would report noise."""
    scores = _score({"trailer_types": ["GOOSENECK", "hotshot"]})

    assert scores["trailer_types"].verdict is Verdict.PASS


def test_a_missing_trailer_type_fails_and_the_detail_names_it():
    scores = _score({"trailer_types": ["Hotshot"]})

    assert scores["trailer_types"].verdict is Verdict.FAIL
    assert "missing gooseneck" in scores["trailer_types"].detail


def test_an_extra_trailer_type_fails_and_the_detail_names_it():
    """The case 07 error. An equipment type the driver refused, added to the profile, puts
    freight he will not haul at the top of his shortlist."""
    scores = _score({"trailer_types": ["Hotshot", "Gooseneck", "Flatbed"]})

    assert scores["trailer_types"].verdict is Verdict.FAIL
    assert "extra flatbed" in scores["trailer_types"].detail


def test_trailer_vocabulary_is_not_folded():
    """"Van" and "Dry Van" may be one trailer to a person. They are not one trailer to the
    filter in ranking.py, and a scorer that folded them would mark the model correct for an
    answer the pipeline rejects."""
    scores = _score({"trailer_types": ["Van"]}, golden_overrides={"trailer_types": ["Dry Van"]})

    assert scores["trailer_types"].verdict is Verdict.FAIL


# ------------------------------------------------------------------------------------
# numeric tolerances, at the boundary, in both directions
# ------------------------------------------------------------------------------------

def test_the_numeric_tolerances_are_the_documented_ones():
    assert RELATIVE_TOLERANCES["min_rate_per_mile"] == 0.02
    assert RELATIVE_TOLERANCES["max_weight_lbs"] == 0.10


@pytest.mark.parametrize("actual", [2.038, 1.962], ids=["above", "below"])
def test_a_rate_just_inside_two_percent_passes(actual):
    scores = _score({"min_rate_per_mile": actual})

    assert scores["min_rate_per_mile"].verdict is Verdict.PASS


@pytest.mark.parametrize("actual", [2.042, 1.958], ids=["above", "below"])
def test_a_rate_just_outside_two_percent_fails(actual):
    scores = _score({"min_rate_per_mile": actual})

    assert scores["min_rate_per_mile"].verdict is Verdict.FAIL


@pytest.mark.parametrize("actual", [18133.0, 14867.0], ids=["above", "below"])
def test_a_capacity_just_inside_ten_percent_passes(actual):
    scores = _score({"max_weight_lbs": actual})

    assert scores["max_weight_lbs"].verdict is Verdict.PASS


@pytest.mark.parametrize("actual", [18183.0, 14817.0], ids=["above", "below"])
def test_a_capacity_just_outside_ten_percent_fails(actual):
    scores = _score({"max_weight_lbs": actual})

    assert scores["max_weight_lbs"].verdict is Verdict.FAIL


def test_the_numeric_boundary_is_inclusive():
    """Exactly at the tolerance passes. Stated as a case because the difference between
    `<` and `<=` here is invisible in a results table and decides borderline runs."""
    scores = _score({"max_weight_lbs": 16500.0 * 1.10})

    assert scores["max_weight_lbs"].verdict is Verdict.PASS
    assert "10.0% off" in scores["max_weight_lbs"].detail


def test_the_tolerances_are_per_field_rather_than_one_global_number():
    """Five percent is fine on a capacity inferred from the equipment and not fine on a
    rate the driver said out loud. One tolerance for both would have to pick a side."""
    loose = _score({"max_weight_lbs": 16500.0 * 1.05})
    tight = _score({"min_rate_per_mile": 2.00 * 1.05})

    assert loose["max_weight_lbs"].verdict is Verdict.PASS
    assert tight["min_rate_per_mile"].verdict is Verdict.FAIL


def test_the_load_weight_misread_is_caught():
    """The failure mode the whole golden set is built around: the model reporting the
    44,000 lb load it was offered as the capacity of a hotshot gooseneck."""
    scores = _score({"max_weight_lbs": 44000.0})

    assert scores["max_weight_lbs"].verdict is Verdict.FAIL
    assert "166.7% off" in scores["max_weight_lbs"].detail


def test_a_rate_floor_of_zero_is_matched_exactly():
    """A relative tolerance is undefined at zero, and zero is a legal floor: a driver who
    will take anything. The fallback is float noise, not a judgement."""
    exact = _score({"min_rate_per_mile": 0.0}, golden_overrides={"min_rate_per_mile": 0.0})
    near = _score({"min_rate_per_mile": 0.05}, golden_overrides={"min_rate_per_mile": 0.0})

    assert exact["min_rate_per_mile"].verdict is Verdict.PASS
    assert near["min_rate_per_mile"].verdict is Verdict.FAIL


# ------------------------------------------------------------------------------------
# notes: presence, and only where the case says something had to be inferred
# ------------------------------------------------------------------------------------

def test_an_inferred_field_with_no_note_fails():
    """The audit trail is the whole difference between a documented estimate and an
    invented number. Without it a dispatcher cannot tell which of the two he is holding."""
    scores = _score({"notes": []},
                    notes_required=True, inferred_fields=("max_weight_lbs",))

    assert scores["notes"].verdict is Verdict.FAIL
    assert "max_weight_lbs had to be inferred" in scores["notes"].detail


def test_an_inferred_field_with_a_note_passes():
    scores = _score({"notes": ["Capacity implied by the gooseneck, not stated on the call."]},
                    notes_required=True, inferred_fields=("max_weight_lbs",))

    assert scores["notes"].verdict is Verdict.PASS


def test_a_blank_note_does_not_count_as_showing_work():
    """The gate drops blank list entries, so a model padding `notes` with an empty string
    lands in the same place as a model that wrote nothing. That is the right place."""
    scores = _score({"notes": ["", "   "]},
                    notes_required=True, inferred_fields=("max_weight_lbs",))

    assert scores["notes"].verdict is Verdict.FAIL


def test_notes_are_skipped_and_held_out_of_the_denominator_when_nothing_was_inferred():
    """SKIPPED is not a soft fail. Counting a check nobody asked for, either way, would
    make the score depend on which cases happen to reach which fields."""
    scores = _score({"notes": []}, notes_required=False)
    case_score = CaseScore(case_id="x", expectation="profile", fields=tuple(scores.values()))

    assert scores["notes"].verdict is Verdict.SKIPPED
    assert len(case_score.counted_fields) == FIELDS_WITHOUT_NOTES
    assert case_score.score == 1.0


def test_note_content_is_not_judged():
    """Presence only, on purpose. An LLM judge on free text costs money on every rescore
    and disagrees with itself between runs, which makes the measurement of a model depend
    on a model whose failure modes are the thing being measured."""
    scores = _score({"notes": ["Something entirely beside the point."]},
                    notes_required=True, inferred_fields=("max_weight_lbs",))

    assert scores["notes"].verdict is Verdict.PASS


@pytest.mark.parametrize("case", PROFILE_CASES, ids=_by_id)
def test_every_golden_profile_case_demands_its_work_shown(case):
    """Each of these transcripts needs at least one number interpreted, so each expected
    profile carries notes and each case turns the notes check on. A case that did neither
    would let a model return bare numbers with nothing to audit and still score full."""
    assert case.notes_required
    assert case.expected_profile["notes"]


# ------------------------------------------------------------------------------------
# the case whose right answer is a refusal
# ------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", FAILURE_CASES, ids=_by_id)
def test_a_correct_refusal_scores_as_a_pass(case, scripted):
    response = json.dumps({key: value for key, value in GOLDEN_PROFILE.items()
                           if key not in case.expected_failure_fields})
    model = scripted(response, response)

    result = extract_profile(case.transcript, complete=model)
    score = score_case(case, result)

    assert result.failure_kinds() == [FailureKind.MISSING_FIELD]
    assert score.strict_pass
    assert {field.field for field in score.fields} == {EXTRACTION_FIELD, FAILURE_FIELDS_FIELD}


@pytest.mark.parametrize("case", FAILURE_CASES, ids=_by_id)
def test_a_fabricated_profile_scores_as_a_failure(case, scripted):
    """The worst available outcome, and the reason this case is in the set. Invented
    equipment and an invented rate floor produce a shortlist that looks exactly like one
    built from facts, and nothing downstream of extraction will question it."""
    model = scripted(json.dumps(GOLDEN_PROFILE))

    result = extract_profile(case.transcript, complete=model)
    score = score_case(case, result)

    assert result.ok
    assert not score.strict_pass
    assert score.score == 0.0
    assert "produced a profile" in score.fields[0].detail


@pytest.mark.parametrize("case", FAILURE_CASES, ids=_by_id)
def test_a_refusal_with_the_wrong_diagnosis_fails(case, scripted):
    """A refusal is not automatically the right answer. `unparseable_json` says the request
    is wrong; `missing_field` says the fact was never spoken. They point at different
    fixes, and a scorer that accepted either would throw that away."""
    model = scripted("I'm sorry, I can't do that.", "I'm sorry, I can't do that.")

    score = score_case(case, extract_profile(case.transcript, complete=model))

    assert score.fields[0].field == EXTRACTION_FIELD
    assert score.fields[0].verdict is Verdict.FAIL
    assert "missing_field" in score.fields[0].detail


@pytest.mark.parametrize("case", FAILURE_CASES, ids=_by_id)
def test_a_refusal_that_becomes_a_fabrication_on_the_retry_does_not_score_as_a_refusal(
        case, scripted):
    """The loophole that made the refusal check gradeable by accident.

    `extract_profile` keeps failures from every attempt, so a run that omits a field on the
    first attempt and invents it on the second still carries `missing_field` on that field
    in its history. Score the history and this reads as a clean refusal, while what the run
    actually produced is a profile with three invented fields that failed on an unrelated
    longitude. Only the last attempt decides what ships, so only the last attempt is graded.
    """
    first = json.dumps({key: value for key, value in GOLDEN_PROFILE.items()
                        if key not in case.expected_failure_fields})
    fabricated = json.dumps({**GOLDEN_PROFILE, "home_lon": 999.0})
    model = scripted(first, fabricated)

    result = extract_profile(case.transcript, complete=model)
    score = score_case(case, result)

    assert not result.ok
    assert FailureKind.MISSING_FIELD in result.failure_kinds(), "the history still has it"
    assert not score.strict_pass
    assert score.score == 0.0


@pytest.mark.parametrize("case", FAILURE_CASES, ids=_by_id)
def test_a_refusal_on_a_field_the_call_does_support_fails_the_field_check(case, scripted):
    """Right kind, wrong reason. The driver states his home base plainly on this call, so
    refusing over `home_base` is not the honest refusal the case is asking for."""
    response = json.dumps({key: value for key, value in GOLDEN_PROFILE.items()
                           if key != "home_base"})
    model = scripted(response, response)

    score = score_case(case, extract_profile(case.transcript, complete=model))
    verdicts = {field.field: field.verdict for field in score.fields}

    assert verdicts[EXTRACTION_FIELD] is Verdict.PASS
    assert verdicts[FAILURE_FIELDS_FIELD] is Verdict.FAIL
    assert not score.strict_pass


# ------------------------------------------------------------------------------------
# aggregation
# ------------------------------------------------------------------------------------

def test_an_unscoreable_case_is_held_out_of_the_totals(scripted):
    """A dropped connection is a fact about the network. Letting it depress an accuracy
    figure makes a bad afternoon at the provider read as a worse model."""
    case = PROFILE_CASES[0]
    good = score_case(case, extract_profile(
        case.transcript, complete=scripted(*_correct_responses(case))))

    run = score_run([good, score_error(case, "ConnectionError: reset by peer")])

    assert len(run.scoreable) == 1
    assert len(run.unscoreable) == 1
    assert run.strict_passes == 1
    assert run.mean_field_score == 1.0


def test_a_run_that_scored_nothing_reports_no_accuracy_rather_than_zero():
    """None, not 0.00. A run where every case errored has no accuracy, and printing a
    number there puts a figure in a results table that reads like a measurement."""
    case = PROFILE_CASES[0]

    run = score_run([score_error(case, "ConnectionError: reset by peer")])

    assert run.mean_field_score is None
    assert run.to_dict()["mean_field_score"] is None


# ------------------------------------------------------------------------------------
# rescore: the same verdicts from stored responses, with nothing calling out
# ------------------------------------------------------------------------------------

def _stored_run(tmp_path, responses_by_case, *, max_attempts=2):
    """A results file in the shape the harness writes, holding responses it never paid
    for. The timestamps are fixture values in a temporary file, not run metadata."""
    expectations = {case.case_id: case.expectation for case in GOLDEN}
    document = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "run": {
            "started_at": "2020-01-01T00:00:00+00:00",
            "finished_at": "2020-01-01T00:00:00+00:00",
            "mode": "gated",
            "model": "offline-fixture",
            "temperature": 0.0,
            "max_attempts": max_attempts,
            "golden_dir": str(DEFAULT_GOLDEN_DIR),
            "case_ids": list(responses_by_case),
        },
        "cases": [
            {
                "case_id": case_id,
                "source": "",
                "expectation": expectations.get(case_id, "profile"),
                "ok": None,
                "attempts": len(responses),
                "profile": None,
                "failure_kinds": [],
                "failures": [],
                "raw_responses": list(responses),
                "first_response_valid": None,
                "usage": {"calls": len(responses), "prompt_tokens": None,
                          "completion_tokens": None, "total_tokens": None},
                "cost_usd": None,
                "error": None,
            }
            for case_id, responses in responses_by_case.items()
        ],
        "scoring": None,
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(document, indent=2))
    return path


@pytest.fixture
def no_model_reachable(monkeypatch):
    """Everything that could produce a completion, replaced with something that raises.

    This is what makes the zero-calls claim a measurement rather than an assurance. If a
    rescore ever reached for the provider, through the default completer or through the
    metered one, the test fails on an AssertionError instead of quietly billing somebody.
    """
    monkeypatch.setattr("src.extraction.openai_completer", _refuse_to_be_called)
    monkeypatch.setattr("evals.run.MeteredCompleter", _refuse_to_be_called)


def test_rescoring_a_clean_run_reproduces_full_marks_with_no_model_calls(
        tmp_path, capsys, no_model_reachable):
    path = _stored_run(tmp_path, {case.case_id: _correct_responses(case)
                                  for case in GOLDEN})

    exit_code = main(["--rescore", str(path)])

    capsys.readouterr()
    scoring = json.loads(path.read_text())["scoring"]
    assert exit_code == 0
    assert scoring["cases_scored"] == len(GOLDEN)
    assert scoring["cases_unscoreable"] == 0
    assert scoring["strict_passes"] == len(GOLDEN)
    assert scoring["mean_field_score"] == 1.0


def test_rescoring_re_runs_the_real_gate_over_the_stored_strings(
        tmp_path, capsys, no_model_reachable):
    """The responses go back through `extract_profile`, not through a verdict recorded
    yesterday. A first response that fails validation and a second that fixes it has to
    come out of a rescore as a two-attempt recovery, or a schema change would never show
    up in one."""
    case = PROFILE_CASES[0]
    broken = json.dumps({**case.expected_profile, "home_lat": 191.0})
    path = _stored_run(tmp_path, {
        case.case_id: [broken, json.dumps(case.expected_profile)]})

    main(["--rescore", str(path)])

    capsys.readouterr()
    document = json.loads(path.read_text())
    record = document["cases"][0]
    assert record["ok"] is True
    assert record["attempts"] == 2
    assert record["failure_kinds"] == ["out_of_range"]
    assert record["first_response_valid"] is False
    assert document["scoring"]["strict_passes"] == 1


def test_rescoring_catches_a_wrong_answer_the_gate_cannot(
        tmp_path, capsys, no_model_reachable):
    """A profile with the wrong home city is well formed, in range and completely wrong.
    The schema has no way to know that and the scorer does, which is the division of labour
    the harness is built on."""
    case = PROFILE_CASES[0]
    memphis = json.dumps({**case.expected_profile,
                          "home_base": "Memphis, TN",
                          "home_lat": 35.1495, "home_lon": -90.0490})
    path = _stored_run(tmp_path, {case.case_id: [memphis]})

    exit_code = main(["--rescore", str(path), "--fail-under", "1.0"])

    capsys.readouterr()
    document = json.loads(path.read_text())
    scored = document["scoring"]["cases"][0]
    failed = {field["field"] for field in scored["fields"]
              if field["verdict"] == "fail"}
    assert exit_code == 1
    assert document["cases"][0]["first_response_valid"] is True
    assert failed == {"home_base", "home_coords"}
    assert scored["passed_fields"] == FIELDS_WITH_NOTES - 2
    assert scored["strict_pass"] is False


def test_rescoring_twice_gives_the_same_answer_and_keeps_the_responses(
        tmp_path, capsys, no_model_reachable):
    """Rescoring is a pure function of the stored strings and the current code. If it were
    not, a scoring block could drift between runs of the same file and nobody would see
    which pass produced the number in the README."""
    responses = {case.case_id: _correct_responses(case) for case in GOLDEN}
    path = _stored_run(tmp_path, responses)

    main(["--rescore", str(path)])
    first = json.loads(path.read_text())
    main(["--rescore", str(path)])
    second = json.loads(path.read_text())

    capsys.readouterr()
    assert first["scoring"] == second["scoring"]
    assert [record["raw_responses"] for record in second["cases"]] == list(responses.values())


def test_a_stored_case_with_no_golden_case_left_is_not_counted(
        tmp_path, capsys, no_model_reachable):
    """An orphaned record has no transcript behind it, so nothing stored against it can be
    recomputed. Scoring it either way would be inventing a verdict."""
    path = _stored_run(tmp_path, {"a_case_that_no_longer_exists": ["{}"]})

    exit_code = main(["--rescore", str(path)])

    capsys.readouterr()
    scoring = json.loads(path.read_text())["scoring"]
    assert exit_code == 0
    assert scoring["cases_scored"] == 0
    assert scoring["cases_unscoreable"] == 1
    assert scoring["mean_field_score"] is None


def test_a_replay_that_runs_out_of_responses_is_unscoreable_rather_than_a_failure(
        tmp_path, capsys, no_model_reachable):
    """The stored run recorded one response, the current code rejects it and asks for a
    second. That is a change in the extraction path, not a verdict on the model, and
    reporting it as a failed case would file it under the wrong heading."""
    case = PROFILE_CASES[0]
    path = _stored_run(tmp_path, {
        case.case_id: [json.dumps({**case.expected_profile, "home_lat": 191.0})]})

    exit_code = main(["--rescore", str(path)])

    printed = capsys.readouterr().out
    scoring = json.loads(path.read_text())["scoring"]
    assert exit_code == 0
    assert "cannot replay" in printed
    assert scoring["cases_scored"] == 0
    assert scoring["cases_unscoreable"] == 1


def test_rescore_refuses_flags_that_would_imply_it_re_ran_the_model(tmp_path, capsys):
    """`--model` on a rescore is a request for something the mode cannot do. Accepting it
    silently would produce a results file whose metadata describes a run that never
    happened."""
    path = _stored_run(tmp_path, {case.case_id: _correct_responses(case)
                                  for case in GOLDEN})

    exit_code = main(["--rescore", str(path), "--model", "some-other-model"])

    assert exit_code == 2
    assert "--model" in capsys.readouterr().err


def test_rescore_refuses_a_case_filter_rather_than_ignoring_it(tmp_path, capsys):
    """`--case` used to be accepted and dropped on the floor: the operator asked to look at
    one case and got all eight rescored and the file rewritten. Honouring it is no better,
    because rescoring three cases and writing the file back leaves a scoring block that
    covers three beside a case list holding eight, with nothing in the file to say so."""
    path = _stored_run(tmp_path, {case.case_id: _correct_responses(case)
                                  for case in GOLDEN})
    before = path.read_text()

    exit_code = main(["--rescore", str(path), "--case", GOLDEN[0].case_id])

    assert exit_code == 2
    assert "--case" in capsys.readouterr().err
    assert path.read_text() == before


def test_rescore_with_dry_run_scores_without_touching_the_file(
        tmp_path, capsys, no_model_reachable):
    """A rescore with no `--out` overwrites the file it was handed, and the raw responses in
    that file cannot be recovered at any price except another API call. `--dry-run` is the
    flag somebody reaches for to look before touching anything, so it has to be the one that
    performs no write."""
    path = _stored_run(tmp_path, {case.case_id: _correct_responses(case)
                                  for case in GOLDEN})
    before = path.read_text()

    exit_code = main(["--rescore", str(path), "--dry-run"])

    printed = capsys.readouterr().out
    assert exit_code == 0
    assert path.read_text() == before
    assert "was not written" in printed
    assert "mean field score 1.000" in printed


@pytest.mark.parametrize("attempts", ["0", "-1"])
def test_a_call_budget_below_one_is_refused_rather_than_silently_replaced(attempts, capsys):
    """`--max-attempts 0` used to be swallowed by an `or` and become the default of 2, and a
    negative reached the plan, printed a negative call budget, then surfaced on the live path
    as "the first case failed", blaming the provider for an argument the operator typed."""
    exit_code = main(["--dry-run", "--max-attempts", attempts])

    assert exit_code == 2
    assert "--max-attempts" in capsys.readouterr().err


def test_the_gate_headline_does_not_credit_a_fabricated_refusal(
        tmp_path, capsys, no_model_reachable):
    """"first response passed the gate unaided" is the figure that argues for the retry, and
    on the refusal case passing the gate is the failure: it means the model filled the three
    fields the transcript does not support. Counting it would credit the headline with the
    one outcome the golden set calls the worst available, so the denominator is the cases
    that expect a profile."""
    responses = {case.case_id: _correct_responses(case) for case in GOLDEN}
    for case in FAILURE_CASES:
        responses[case.case_id] = [json.dumps(GOLDEN_PROFILE)]
    path = _stored_run(tmp_path, responses)

    main(["--rescore", str(path)])

    printed = capsys.readouterr().out
    assert f"passed the gate unaided: {len(PROFILE_CASES)}/{len(PROFILE_CASES)}" in printed
    assert "cases expecting a profile" in printed
