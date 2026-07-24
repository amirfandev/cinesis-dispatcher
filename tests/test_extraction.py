"""The extraction loop: parsing, classification, one retry, and giving up cleanly.

None of these touch the network. `extract_profile` takes the completion function as an
argument, so the whole loop can be driven by handing it canned responses. That injection
point is the reason the interesting paths (a model that answers in prose, a model that
sends a latitude of 191, a model that fixes itself when told what was wrong) are cheap to
reach and deterministic to assert on.

What the stub returns is fixture data and proves nothing on its own. What these check is
what the code does with it: which FailureKind comes back, how many calls it costs, what the
corrective prompt contains, and whether a failure arrives as a value or as a traceback.
"""
import builtins
import json

import pytest

from src.extraction import EXTRACTION_PROMPT, RETRY_PROMPT, extract_profile
from src.schema import FailureKind

TRANSCRIPT = """Dispatcher: Hey Marcus, what have you got going on?
Driver: I'm sitting in Dallas right now, based out of San Antonio though. Running the
hotshot gooseneck. As long as it's above two bucks a mile I'll look at it."""


def kinds(result):
    return [failure.kind for failure in result.failures]


def test_a_clean_response_validates_on_the_first_attempt(payloads, scripted):
    model = scripted(payloads.json())

    result = extract_profile(TRANSCRIPT, complete=model)

    assert result.ok
    assert result.attempts == 1
    assert result.failures == []
    assert model.call_count == 1
    assert result.profile.home_base == "San Antonio, TX"


def test_the_transcript_reaches_the_model_unmodified(payloads, scripted):
    """Passed through with the disfluencies intact. A cleanup pass ahead of the model can
    delete the aside that carries the constraint, and the model resolves them better than
    a regex would anyway."""
    model = scripted(payloads.json())

    extract_profile(TRANSCRIPT, complete=model)

    assert TRANSCRIPT in model.prompts[0]


def test_json_wrapped_in_a_markdown_fence_is_unwrapped(payloads, scripted):
    """Models fence their JSON out of habit. Spending a second API call to remove three
    backticks is an expensive way to be principled."""
    model = scripted(f"```json\n{payloads.json()}\n```")

    result = extract_profile(TRANSCRIPT, complete=model)

    assert result.ok
    assert result.attempts == 1


def test_prose_around_the_json_is_not_scraped_for_an_object(payloads, scripted):
    """The unwrapping is fences only, on purpose. Hunting for brackets inside an
    explanation means the pipeline occasionally computes on an example the model made up
    while reasoning out loud. Failing as UNPARSEABLE_JSON is the safer answer."""
    model = scripted(
        f"Sure, here is what I found:\n{payloads.json()}\nLet me know if you need more.",
        payloads.json())

    result = extract_profile(TRANSCRIPT, complete=model)

    assert kinds(result)[0] is FailureKind.UNPARSEABLE_JSON


def test_a_prose_response_is_classified_as_unparseable_json(scripted):
    """Different problem, different fix. A model that will not emit JSON at all needs a
    change to the request (a JSON response format, a bigger model), which is not the same
    lever as a model emitting clean JSON with one bad field."""
    apology = "I'm sorry, I don't have enough information to build that profile."
    model = scripted(apology, apology)

    result = extract_profile(TRANSCRIPT, complete=model)

    assert not result.ok
    assert kinds(result) == [FailureKind.UNPARSEABLE_JSON, FailureKind.UNPARSEABLE_JSON]
    assert result.failures[0].received.startswith("I'm sorry")


def test_an_empty_response_is_classified_separately_from_unparseable(scripted):
    """Empty usually means the completion was truncated or filtered upstream. Unparseable
    means the model wrote something other than JSON. Collapsing the two would throw away
    the only signal that says which one to go and look at."""
    model = scripted("", "   ")

    result = extract_profile(TRANSCRIPT, complete=model)

    assert not result.ok
    assert set(kinds(result)) == {FailureKind.EMPTY_RESULT}


def test_an_empty_json_object_is_classified_as_empty_result(scripted):
    model = scripted("{}", "{}")

    result = extract_profile(TRANSCRIPT, complete=model)

    assert not result.ok
    assert set(kinds(result)) == {FailureKind.EMPTY_RESULT}


def test_a_missing_field_survives_the_round_trip_as_a_missing_field(payloads, scripted):
    model = scripted(payloads.json_without("max_weight_lbs"),
                     payloads.json_without("max_weight_lbs"))

    result = extract_profile(TRANSCRIPT, complete=model)

    assert not result.ok
    assert kinds(result) == [FailureKind.MISSING_FIELD, FailureKind.MISSING_FIELD]
    assert {f.field for f in result.failures} == {"max_weight_lbs"}


def test_a_string_in_a_numeric_field_is_classified_as_wrong_type(payloads, scripted):
    """The quiet one. A capacity of "16.5k" compared against a float raises nothing on
    Python 3 in some paths and produces a wrong answer in others."""
    bad = payloads.json(max_weight_lbs="16.5k")
    model = scripted(bad, bad)

    result = extract_profile(TRANSCRIPT, complete=model)

    assert not result.ok
    assert set(kinds(result)) == {FailureKind.WRONG_TYPE}


def test_a_hallucinated_latitude_is_classified_as_out_of_range(payloads, scripted):
    bad = payloads.json(home_lat=191.0)
    model = scripted(bad, bad)

    result = extract_profile(TRANSCRIPT, complete=model)

    assert not result.ok
    assert set(kinds(result)) == {FailureKind.OUT_OF_RANGE}
    assert {f.field for f in result.failures} == {"home_lat"}


def test_the_gate_recovers_when_the_model_fixes_itself(payloads, scripted):
    """The retry path, which is the whole reason for the failure taxonomy.

    First response is well formed JSON with a longitude that is not on the planet. Second
    response is correct. The extraction succeeds, reports that it cost two attempts, and
    keeps the first attempt's failure on the result so a caller can count how often the
    model needs a second pass. Recovering silently would hide a rising error rate.
    """
    model = scripted(payloads.json(current_lon=-190.25), payloads.json())

    result = extract_profile(TRANSCRIPT, complete=model)

    assert result.ok
    assert result.attempts == 2
    assert model.call_count == 2
    assert kinds(result) == [FailureKind.OUT_OF_RANGE]
    assert result.failures[0].attempt == 1
    assert result.profile.current_lon == -96.7970
    assert "succeeded after 2 attempt" in result.summary()


def test_the_retry_prompt_carries_the_specific_errors_back_to_the_model(payloads, scripted):
    """What separates a useful retry from a coin flip.

    The second prompt is built by extraction.py from the validation failures, so its
    contents are evidence about the code rather than about the stub. It has to name the
    field, state what was wrong with it, and echo the rejected response, because "your JSON
    was invalid" earns another invalid guess. It also restates the full task, since the
    completion function carries no conversation state and cannot assume the model
    remembers what it was asked.
    """
    rejected = payloads.json(current_lon=-190.25)
    model = scripted(rejected, payloads.json())

    extract_profile(TRANSCRIPT, complete=model)
    retry_prompt = model.prompts[1]

    assert "current_lon" in retry_prompt
    assert "-190.25" in retry_prompt
    assert "greater than or equal to -180" in retry_prompt
    assert rejected in retry_prompt
    assert TRANSCRIPT in retry_prompt
    assert retry_prompt != model.prompts[0]


def test_the_retry_prompt_lists_every_field_that_failed(payloads, scripted):
    """All of them in one message. Correcting one field per round trip is how a two-call
    budget turns into five."""
    broken = payloads.without("home_base")
    broken.update(home_lat=120.0, trailer_types=[])
    model = scripted(json.dumps(broken), payloads.json())

    extract_profile(TRANSCRIPT, complete=model)
    retry_prompt = model.prompts[1]

    assert "home_base" in retry_prompt
    assert "home_lat" in retry_prompt
    assert "trailer_types" in retry_prompt


def test_the_first_prompt_is_the_plain_task_with_no_error_feedback(payloads, scripted):
    model = scripted(payloads.json())

    extract_profile(TRANSCRIPT, complete=model)

    assert model.prompts[0] == EXTRACTION_PROMPT.format(transcript=TRANSCRIPT)
    assert "failed validation" not in model.prompts[0]


def test_the_prompt_licenses_omitting_a_field_the_call_does_not_support(payloads, scripted):
    """The instruction that makes `missing_field` reachable at all.

    A prompt that says every key is required and to infer whatever is not stated has told
    the model to fabricate on a call where equipment, capacity and rate never come up. There
    is no defensible inference from silence, and the golden set's refusal case grades that
    exact transcript on producing `missing_field` rather than a plausible number. The prompt
    has to give the model somewhere to go, so it names the three fields by hand.
    """
    prompt = EXTRACTION_PROMPT.format(transcript=TRANSCRIPT)

    assert "leave the key out" in prompt
    for field in ("trailer_types", "max_weight_lbs", "min_rate_per_mile"):
        assert field in prompt


def test_the_retry_prompt_does_not_demand_that_a_real_hole_be_filled():
    """Without this the retry is a fabrication engine on the one case that matters.

    The first attempt correctly omits three fields, the gate reports them as missing, and a
    retry prompt saying "return the complete object, corrected" reads as an instruction to
    invent all three. The carve-out is what lets a correct refusal survive two attempts, and
    without it a gated run scores worse than a baseline run on the refusal case for doing
    the right thing.
    """
    assert "leave it out again" in RETRY_PROMPT


def test_both_location_strings_are_asked_for_in_the_same_format():
    """The scorer compares these as exact text after folding case and whitespace, so a
    format the prompt never states is a check the model cannot be expected to pass."""
    prompt = EXTRACTION_PROMPT.format(transcript=TRANSCRIPT)

    assert prompt.count('"City, ST"') == 2


def test_it_gives_up_cleanly_when_every_attempt_fails(payloads, scripted):
    """The give-up path. A model that cannot produce the value usually cannot produce it
    because the fact is not in the transcript, and more calls will not change that.

    Failure comes back as a value, not an exception, because bad model output is an
    expected operating condition at some low permanent rate. A dispatcher pipeline should
    be able to log it, count it and route the call to a human rather than unwind the stack
    on one bad completion out of two hundred.
    """
    model = scripted(payloads.json_without("min_rate_per_mile"), "not json at all")

    result = extract_profile(TRANSCRIPT, complete=model)

    assert not result.ok
    assert result.profile is None
    assert result.attempts == 2
    assert model.call_count == 2
    assert kinds(result) == [FailureKind.MISSING_FIELD, FailureKind.UNPARSEABLE_JSON]
    assert result.raw_responses[1] == "not json at all"
    assert result.summary() == (
        "extraction failed after 2 attempt(s): missing_field, unparseable_json")


def test_failures_from_every_attempt_are_kept_not_just_the_last(payloads, scripted):
    """Two attempts, two different problems, both recorded. The history is what tells you
    whether the model is drifting in one direction or failing at random."""
    model = scripted(payloads.json(home_lat=120.0), payloads.json(max_weight_lbs="heavy"))

    result = extract_profile(TRANSCRIPT, complete=model)

    assert [f.attempt for f in result.failures] == [1, 2]
    assert kinds(result) == [FailureKind.OUT_OF_RANGE, FailureKind.WRONG_TYPE]


def test_every_raw_response_is_retained_for_inspection(payloads, scripted):
    """The first question anyone asks about a failed extraction is what the model actually
    said. Discarding it means the answer is always "run it again and hope"."""
    model = scripted("garbage", payloads.json())

    result = extract_profile(TRANSCRIPT, complete=model)

    assert result.raw_responses == ["garbage", payloads.json()]


def test_the_retry_cap_is_real_and_not_a_placeholder(payloads, scripted):
    """One retry by default, and it stops there. The stub raises if called a third time, so
    a loop that kept going would fail here rather than quietly running up a bill."""
    model = scripted("nope", "still nope")

    result = extract_profile(TRANSCRIPT, complete=model)

    assert model.call_count == 2
    assert result.attempts == 2


def test_max_attempts_of_one_disables_the_retry(scripted):
    """Exposed for callers who disagree with the default, and it works in both directions."""
    model = scripted("nope")

    result = extract_profile(TRANSCRIPT, complete=model, max_attempts=1)

    assert model.call_count == 1
    assert result.attempts == 1
    assert not result.ok


def test_max_attempts_can_be_raised(payloads, scripted):
    model = scripted("nope", "nope", "nope", payloads.json())

    result = extract_profile(TRANSCRIPT, complete=model, max_attempts=4)

    assert result.ok
    assert result.attempts == 4
    assert len(result.failures) == 3


def test_zero_attempts_is_rejected_as_a_programming_error(scripted):
    """A budget of zero calls is a caller bug, not a model failure, and it has no honest
    slot in the taxonomy. It raises rather than returning an empty failure."""
    with pytest.raises(ValueError):
        extract_profile(TRANSCRIPT, complete=scripted(), max_attempts=0)


def test_an_error_from_the_completion_function_propagates(scripted):
    """A revoked key or a dropped connection is not a fact about the model's output. Filing
    it as a FailureKind would put a transport problem in a taxonomy about content, and
    burning the retry on it only delays the traceback that says what is actually wrong.
    """
    def dead_connection(prompt):
        raise ConnectionError("connection reset by peer")

    with pytest.raises(ConnectionError):
        extract_profile(TRANSCRIPT, complete=dead_connection)


def test_the_injected_path_never_imports_the_openai_client(payloads, scripted, monkeypatch):
    """The lazy import, verified rather than asserted in a comment.

    Half this project is deterministic ranking that has no use for an LLM client. Blocking
    the import outright and running the extraction anyway proves the client is only reached
    when the default completer is actually built, which is what lets the ranking path
    install and run with no provider package present at all.
    """
    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name.split(".")[0] == "openai":
            raise ImportError("openai must not be imported on the injected path")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)

    result = extract_profile(TRANSCRIPT, complete=scripted(payloads.json()))

    assert result.ok


def test_a_recovered_profile_is_usable_by_the_ranker(payloads, scripted, make_load):
    """End of the boundary: what comes out of a retry is a profile the ranking code can
    filter on. Anything short of this and the gate is validating a shape nobody consumes."""
    from src.models import DriverProfile
    from src.ranking import evaluate

    model = scripted(payloads.json(home_lat=120.0), payloads.json())
    result = extract_profile(TRANSCRIPT, complete=model)

    driver = DriverProfile(**result.profile.model_dump())
    loads = [
        make_load("L-VAN", origin="Fort Worth", destination="Oklahoma City",
                  price=5000.0, weight_lbs=42000.0, trailer_type="Van"),
        make_load("L-HOT", origin="Dallas", destination="McAllen", price=1700.0),
    ]

    _, eligible = evaluate(loads, driver)

    assert [row["load"].load_id for row in eligible] == ["L-HOT"]
