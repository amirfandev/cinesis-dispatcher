"""LLM extraction of a structured driver profile from a raw phone-call transcript.

A driver never states his constraints as fields. They arrive scattered through half
sentences, some of them implied and some of them contradicted a minute later. An LLM is
genuinely good at this and genuinely unreliable at it, which is the problem this module is
built around: the model is the only thing that can read the transcript, and it is the last
thing that should be trusted with the output.

So the call is wrapped in a validation gate. Raw text goes out, JSON comes back, and it is
checked against `schema.py` before anything downstream sees it. When the check fails, the
specific validation errors are handed back to the model for one more try.

Why retry with feedback rather than the two obvious alternatives:

Crashing on the first bad response throws away a recoverable situation. LLM output failures
are overwhelmingly formatting, not comprehension. The model read the transcript correctly
and then wrote `"16,500"` where a number belonged. Telling it so fixes it most of the time,
for the price of one extra call.

Accepting whatever came back is worse than crashing. Nothing downstream of here validates
anything. `ranking.py` divides a price by a distance and compares against a minimum, and
those operations are perfectly happy to run on garbage. The failure surfaces as a plausible
looking list of loads in the wrong order, which nobody catches, rather than an exception,
which everybody catches.

The retry is capped at one. A model handed an explicit list of what it got wrong either
fixes it immediately or is failing for a reason more retries will not touch, usually that
the fact is not in the transcript. Past the first retry the loop is spending money to
watch the same failure happen again.

Both prompts carry an explicit license to omit a key the call gives nothing to work from,
and that carve-out is load bearing rather than a nicety. Without it the instruction to infer
whatever the driver leaves unsaid is an instruction to fabricate on a call that ends before
equipment, capacity or rate come up, and the retry then repeats the instruction with the
missing fields named. `missing_field` would be unreachable on exactly the transcripts it
exists for, and the pipeline would ship a plausible profile built out of nothing.

The other structural decision is that `extract_profile` takes the completion function as an
argument. Nothing in the validation, retry or classification logic knows or cares that
OpenAI exists. That is what makes the interesting paths testable offline with no API key
and no network: hand it a callable that returns a canned malformed response and assert on
the FailureKind. The default is the real OpenAI call, and the import stays inside the
function so importing this module never requires the package.
"""
from __future__ import annotations

import json
from typing import Any, Callable, List, Optional

from .schema import (
    ExtractedProfile,
    ExtractionFailure,
    ExtractionResult,
    FailureKind,
    validate_payload,
)

# Takes a fully rendered prompt, returns the model's raw text.
Completion = Callable[[str], str]

DEFAULT_MODEL = "gpt-4o"

# Cap on how much of a rejected response is quoted back to the model. A response long
# enough to matter is a runaway generation, and re-sending all of it doubles the cost of
# the retry to restate a problem the error list already names.
MAX_ECHOED_RESPONSE_CHARS = 4000

EXTRACTION_PROMPT = """You are the extraction layer of an AI freight dispatcher.
Read the raw phone-call transcript between a dispatcher and a truck driver and extract a
structured driver profile. The driver speaks naturally and scatters constraints through
the conversation; some are implied rather than stated.

Return STRICT JSON using these keys:
- home_base (string, "City, ST")
- home_lat (number, -90 to 90) and home_lon (number, -180 to 180): centroid of home city
- current_location (string, "City, ST"): where the truck is standing right now
- current_lat (number, -90 to 90) and current_lon (number, -180 to 180)
- trailer_types (array of strings, at least one): the equipment the driver runs, named
  the way a load board names it, e.g. ["Reefer", "Dry Van"]
- max_weight_lbs (number, greater than 0): the capacity of the driver's own equipment
- min_rate_per_mile (number, 0 or greater): the lowest effective rate per mile the driver
  says he will accept
- notes (array of strings; for any IMPLIED constraint, state your interpretation here)

Use well-known city-centroid coordinates for home_lat/lon and current_lat/lon.

max_weight_lbs describes what the driver's truck and trailer can legally haul. Weights
mentioned for specific loads on offer are properties of those loads, not of the driver.

No value may be null. Where the driver does not state something outright but the call gives
you something to work from, infer the most defensible value, then record the inference and
the words it rests on in notes.

Where the call gives you nothing to work from, leave the key out entirely. An omitted key
comes back as a missing field and sends the call to a human, which is recoverable. An
invented number is not: it goes straight into a ranking that compares real loads against
it, and nothing downstream ever questions it. Specifically, do not fill trailer_types when
no trailer is named, do not fill max_weight_lbs when there is no equipment to infer a
capacity from, and do not read a factoring fee, a payment term or the price of a load he
already ran as min_rate_per_mile.

Numbers must be JSON numbers, not strings, and must carry no units, currency symbols or
thousands separators.

Output JSON only.

TRANSCRIPT:
{transcript}
"""

RETRY_PROMPT = """{base_prompt}

Your previous response failed validation and was rejected.

PREVIOUS RESPONSE:
{previous_response}

VALIDATION ERRORS:
{errors}

Return the complete JSON object again, corrected. Keep every value that was already
accepted and change only what the errors above identify.

One exception, and it matters more than the rest. If an error says a key is missing and the
transcript still gives you nothing to base that key on, leave it out again. Repeating the
omission is the right answer and it is what this prompt is asking for. Filling the hole to
clear the error turns a recoverable refusal into a number somebody will act on.

Output JSON only.
"""


def openai_completer(model: str = DEFAULT_MODEL, temperature: float = 0.0) -> Completion:
    """Build the default completion function, backed by the OpenAI chat API.

    The import is deliberately inside the returned closure rather than at module scope.
    Extraction is one of two halves of this project and the other half, the ranking, is
    pure standard library. Importing at module scope would make `import src.extraction`
    fail without the openai package installed, which would drag an optional dependency
    into a code path that has no use for it.

    temperature=0 because this is extraction, not writing. The same transcript should
    produce the same profile on Tuesday that it produced on Monday, and a profile that
    drifts between runs is one nobody can debug or defend to the driver.
    """

    def complete(prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            # Guarantees syntactically valid JSON from the provider, which makes
            # UNPARSEABLE_JSON rare in production. The handling stays because the
            # injected callable may be any provider, and because "rare" is not "never":
            # a length-truncated response is still valid-JSON-shaped garbage.
            response_format={"type": "json_object"},
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    return complete


def extract_profile(
    transcript: str,
    model: str = DEFAULT_MODEL,
    *,
    complete: Optional[Completion] = None,
    max_attempts: int = 2,
) -> ExtractionResult:
    """Extract a validated driver profile from a transcript.

    Args:
        transcript: The raw call text. Passed through unmodified, including the
            disfluencies, because the model resolves those better than a cleanup pass and
            a cleanup pass can delete the very aside that carries the constraint.
        model: Model name for the default OpenAI completer. Ignored when `complete` is
            supplied, since the caller's function owns its own configuration.
        complete: Prompt in, raw model text out. Defaults to the real OpenAI call. Inject
            a stub to drive the validation and retry paths offline.
        max_attempts: Total attempts including the first. The default of 2 means one
            retry, which is where the return on retrying stops.

    Returns:
        An ExtractionResult. Check `.ok` or `.profile is not None`. On failure, `.failures`
        holds every problem found on every attempt, each tagged with a FailureKind.

    A failed extraction is a return value here, not an exception, because it is an expected
    operating condition: models produce bad output at a low but permanent rate, and a
    dispatcher pipeline should be able to log it, count it and route the call to a human
    rather than unwind the stack.

    Errors from the completion function itself are a separate matter and are allowed to
    propagate. A missing API key, a revoked token or a network partition is not a fact
    about the model's output, and burning the retry on one only delays the traceback that
    tells the operator what is actually wrong.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    complete_fn = complete if complete is not None else openai_completer(model)
    base_prompt = EXTRACTION_PROMPT.format(transcript=transcript)

    all_failures: List[ExtractionFailure] = []
    raw_responses: List[str] = []
    prompt = base_prompt

    for attempt in range(1, max_attempts + 1):
        raw = complete_fn(prompt)
        raw_responses.append(raw)

        payload, parse_failures = _parse_json_response(raw, attempt)
        if parse_failures:
            attempt_failures = parse_failures
            profile: Optional[ExtractedProfile] = None
        else:
            profile, attempt_failures = validate_payload(payload, attempt)

        if profile is not None:
            return ExtractionResult(
                profile=profile,
                failures=all_failures,
                attempts=attempt,
                raw_responses=raw_responses,
            )

        all_failures.extend(attempt_failures)

        if attempt < max_attempts:
            prompt = _build_retry_prompt(base_prompt, raw, attempt_failures)

    return ExtractionResult(
        profile=None,
        failures=all_failures,
        attempts=max_attempts,
        raw_responses=raw_responses,
    )


def _parse_json_response(raw: str, attempt: int) -> tuple[Any, List[ExtractionFailure]]:
    """Parse raw model text into a JSON payload.

    Returns (payload, []) on success or (None, [failure]) on failure.

    An empty response is separated from an unparseable one. They look alike from the
    caller's seat and they are not: empty usually means the completion was truncated or
    filtered upstream, while unparseable means the model wrote something other than JSON.
    Those have different fixes, and the taxonomy is only worth having if it preserves the
    distinction.
    """
    if not raw or not raw.strip():
        return None, [ExtractionFailure(
            kind=FailureKind.EMPTY_RESULT,
            field="<root>",
            message="Model returned an empty response",
            attempt=attempt,
        )]

    text = _strip_code_fence(raw)
    try:
        return json.loads(text), []
    except json.JSONDecodeError as error:
        return None, [ExtractionFailure(
            kind=FailureKind.UNPARSEABLE_JSON,
            field="<root>",
            message=(f"Response is not valid JSON: {error.msg} "
                     f"at line {error.lineno} column {error.colno}"),
            attempt=attempt,
            received=_first_line(text),
        )]


def _strip_code_fence(text: str) -> str:
    """Unwrap a markdown code fence around the JSON, if present.

    Models wrap JSON in ```json fences out of habit, especially when the provider has no
    JSON response mode or the caller injected a different backend. Spending an API call to
    correct three backticks would be an expensive way to be principled about it. The
    unwrapping is narrow on purpose: fences only, no bracket hunting through prose, so a
    model that answered in paragraphs still fails as UNPARSEABLE_JSON instead of having a
    stray object scraped out of the middle of an explanation.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    body = lines[1:]
    if body and body[-1].strip().startswith("```"):
        body = body[:-1]
    return "\n".join(body).strip()


def _build_retry_prompt(
    base_prompt: str, previous_response: str, failures: List[ExtractionFailure]
) -> str:
    """Compose the corrective prompt for the second attempt.

    The retry restates the full task, echoes what the model sent and lists exactly what was
    wrong with it. Restating costs tokens, and it is worth them: the completion function's
    contract is a single string in and a string out, with no conversation state, so a
    prompt that assumed the model remembered its last answer would only work against
    backends that happen to be stateful. Every attempt being a self-contained prompt also
    means a failed extraction can be reproduced later from the log by replaying one string.
    """
    echoed = previous_response.strip()
    if len(echoed) > MAX_ECHOED_RESPONSE_CHARS:
        echoed = echoed[:MAX_ECHOED_RESPONSE_CHARS] + "\n... (truncated)"

    errors = "\n".join(f"- {failure.describe()}" for failure in failures)
    return RETRY_PROMPT.format(
        base_prompt=base_prompt,
        previous_response=echoed,
        errors=errors,
    )


def _first_line(text: str, limit: int = 120) -> str:
    """First line of a response, truncated. Enough to see what the model did instead."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    if len(line) > limit:
        line = line[: limit - 3] + "..."
    return line
