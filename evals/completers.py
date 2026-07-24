"""The two completion functions the harness hands to `extract_profile`.

`extract_profile` takes a `Callable[[str], str]`. Prompt in, text out. That signature is
what makes the whole pipeline testable offline, and it is also the source of the one real
tension in this harness: a bare string carries no token counts, so measuring what a run
costs means either widening the contract or working around it.

Widening it would be the wrong trade. Every caller of `extract_profile` would then have to
know about a usage object it does not want, the test suite's one-line stubs would grow a
return type, and production code would carry a field that exists to serve a harness. The
narrow signature is load bearing.

So the accounting happens on the harness side of the boundary. `MeteredCompleter` is an
object that satisfies `Callable[[str], str]` and records usage on itself as a side effect.
`extract_profile` sees a function; the harness holds the object and reads the counters
afterwards. Nothing in `src/` changes, and the harness gets per-call numbers rather than a
per-run estimate.

`ReplayCompleter` is the same trick pointed at a file instead of a provider. It returns
responses recorded during an earlier run, in order, which is what lets `--rescore` re-run
the full parse, validate and retry loop with no network access at all.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence


@dataclass(frozen=True)
class CallUsage:
    """Tokens for one model call, as reported by the provider.

    Both fields are optional because not every provider returns usage on every response,
    and an unreported count is not a count of zero. Keeping them None means a run against a
    backend that reports nothing produces "usage not reported" instead of a convincing
    total of 0 tokens.
    """

    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None

    @property
    def total_tokens(self) -> Optional[int]:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class UsageTotals:
    """Summed usage over a set of calls, with an explicit "we were not told" state."""

    calls: int
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]

    @property
    def total_tokens(self) -> Optional[int]:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens

    @property
    def reported(self) -> bool:
        return self.prompt_tokens is not None and self.completion_tokens is not None

    def to_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def sum_usage(calls: Sequence[CallUsage]) -> UsageTotals:
    """Add up per-call usage. Any missing count makes the whole total unknown.

    Skipping the unreported calls and summing the rest would produce a number that looks
    like a total and is not, which is the sort of figure that ends up in a README.
    """
    prompt: Optional[int] = 0
    completion: Optional[int] = 0
    for call in calls:
        if call.prompt_tokens is None or prompt is None:
            prompt = None
        else:
            prompt += call.prompt_tokens
        if call.completion_tokens is None or completion is None:
            completion = None
        else:
            completion += call.completion_tokens
    return UsageTotals(calls=len(calls), prompt_tokens=prompt, completion_tokens=completion)


class MeteredCompleter:
    """The real provider call, with token counts recorded on the way past.

    Usable anywhere a `Completion` is: `extract_profile(transcript, complete=metered)`.
    Every call appends a `CallUsage` to `self.calls`, so a two-attempt extraction leaves
    two entries and the retry's cost is visible separately from the first attempt's.

    The request is built here rather than by calling `extraction.openai_completer` because
    that function returns only the message content and drops the response object the usage
    lives on. Duplicating ten lines of client setup is the cheaper half of that trade: the
    alternative is a production function that returns a tuple so a harness can read the
    second element.

    Parameters mirror the production completer exactly, including
    `response_format={"type": "json_object"}` and `temperature=0`. A harness that measured a
    differently configured request would be measuring something the pipeline does not do.
    """

    def __init__(self, model: str, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature
        self.calls: List[CallUsage] = []

    def __call__(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI()
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=self.temperature,
        )
        self.calls.append(_usage_from_response(response))
        return response.choices[0].message.content or ""

    def reset(self) -> None:
        """Clear the counters. Called between cases so usage is attributed per case."""
        self.calls = []

    def totals(self) -> UsageTotals:
        return sum_usage(self.calls)


def _usage_from_response(response: Any) -> CallUsage:
    """Read token counts off a provider response without assuming they are there.

    Written defensively because usage is the part of a response body that varies most
    between providers and versions, and a harness that raises an AttributeError here would
    throw away a completion that has already been paid for.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return CallUsage()
    return CallUsage(
        prompt_tokens=_int_or_none(getattr(usage, "prompt_tokens", None)),
        completion_tokens=_int_or_none(getattr(usage, "completion_tokens", None)),
    )


def _int_or_none(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class ReplayExhausted(Exception):
    """A replay asked for a response the stored run does not have.

    This happens when the schema has changed since the run was recorded: a response that
    used to validate now fails, so the retry loop asks for an attempt that was never made.
    It is a real finding rather than a harness bug, and it has to surface as one. The
    alternatives are worse. Returning the last response again invents an attempt that never
    happened; returning an empty string files the change as an `empty_result` failure the
    model never produced.
    """


class ReplayCompleter:
    """Replays responses recorded during an earlier run, in order.

    This is what makes `--rescore` free. The stored responses go back through the same
    `extract_profile` call, so rescoring re-runs the JSON parsing, the schema validation and
    the retry loop as they exist today rather than reading a verdict recorded yesterday. A
    tightened constraint in `schema.py` changes the rescored result, which is the point:
    the gate is as much under evaluation as the model is.
    """

    def __init__(self, responses: Sequence[str], case_id: str = "") -> None:
        self.responses = list(responses)
        self.case_id = case_id
        self.served = 0

    def __call__(self, prompt: str) -> str:
        if self.served >= len(self.responses):
            where = f" for case {self.case_id}" if self.case_id else ""
            raise ReplayExhausted(
                f"the stored run{where} holds {len(self.responses)} response(s), and "
                f"replaying it now wants attempt {self.served + 1}. The extraction path "
                f"has changed since the run was recorded, so it cannot be rescored from "
                f"stored responses. Re-run the models to measure the current behaviour.")
        response = self.responses[self.served]
        self.served += 1
        return response
