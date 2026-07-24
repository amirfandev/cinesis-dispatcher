"""CLI for the extraction eval: run the golden set, score it, write an auditable result.

    # what would run, and what it would cost in calls. No network, no key needed.
    python -m evals.run --dry-run

    # the real thing: gate on, one corrective retry, as production runs it
    python -m evals.run --model gpt-4o --out evals/results/gated.json

    # the comparison: one attempt, no corrective retry
    python -m evals.run --baseline --model gpt-4o --out evals/results/baseline.json

    # score a finished run again, with no API calls at all
    python -m evals.run --rescore evals/results/gated.json

The structural decision in this file is that model calls and scoring are separate passes
over separate data. A run stores every raw model response it received, verbatim, next to
the case that produced it. Scoring then reads those strings. Nothing about a verdict
depends on state that only existed while the run was in flight.

That buys three things. A tolerance can be changed and the whole golden set rescored for
nothing, so the thresholds in `scorer.py` can be argued about with evidence instead of
opinion. A constraint can be tightened in `schema.py` and the same responses re-judged,
because rescoring feeds the stored strings back through the real `extract_profile` rather
than replaying a verdict recorded yesterday. And a result nobody believes can be checked:
the response that produced it is in the file.

Cases are written to disk as they finish, not at the end. Model calls cost money and a
process that dies on case nine of ten should not throw away the eight it already paid for.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.extraction import DEFAULT_MODEL, extract_profile
from src.schema import ExtractionResult

from .cases import DEFAULT_GOLDEN_DIR, GoldenCase, GoldenSetError, load_golden_set
from .completers import (
    CallUsage,
    MeteredCompleter,
    ReplayCompleter,
    ReplayExhausted,
    UsageTotals,
    sum_usage,
)
from .config import estimate_cost_usd
from .scorer import (
    EXTRACTION_FIELD,
    CaseScore,
    FieldScore,
    RunScore,
    Verdict,
    score_case,
    score_error,
    score_run,
)

# Bumped when the shape of a results file changes in a way that would make an older file
# rescore wrongly. Refusing to read an unknown version beats silently reading a field that
# has since come to mean something else.
RESULTS_SCHEMA_VERSION = 1

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

EPILOG = """\
modes:
  (default)   run every golden case through extract_profile and score the results
  --baseline  same, with max_attempts=1: no corrective retry, so the table can show
              what the validation gate actually buys
  --rescore   read a finished run and score it again from the stored responses.
              No API calls. Use it after changing a tolerance or a schema constraint.

Cost reporting is off until evals/config.py has a rate for the model. Token counts are
reported either way, since those are measured rather than looked up.
"""


class HarnessError(Exception):
    """The run cannot proceed, and it is the operator's to fix. Exits 2."""


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    try:
        if args.rescore is not None:
            return _rescore_command(args)
        return _run_command(args)
    except (HarnessError, GoldenSetError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="Run the driver-profile extraction eval and score it.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--golden", type=Path, default=None, metavar="DIR",
                        help=f"golden set directory (default: {DEFAULT_GOLDEN_DIR})")
    parser.add_argument("--out", type=Path, default=None, metavar="FILE",
                        help="where results go. Running: evals/results/<timestamp>.json. "
                             "Rescoring: the file being rescored, updated in place, since "
                             "only the derived scoring block changes")
    parser.add_argument("--model", default=None, metavar="ID",
                        help=f"model identifier (default: {DEFAULT_MODEL})")
    parser.add_argument("--temperature", type=float, default=None,
                        help="sampling temperature (default: 0.0, as production runs it)")
    parser.add_argument("--max-attempts", type=int, default=None, metavar="N",
                        help="attempts per case including the first (default: 2)")
    parser.add_argument("--baseline", action="store_true",
                        help="run with one attempt and no corrective retry")
    parser.add_argument("--case", action="append", default=[], dest="only", metavar="ID",
                        help="run only this case id; repeatable")
    parser.add_argument("--limit", type=int, default=None, metavar="N",
                        help="run at most N cases, for a cheap smoke run")
    parser.add_argument("--rescore", type=Path, default=None, metavar="FILE",
                        help="score a finished run again from its stored responses")
    parser.add_argument("--dry-run", action="store_true",
                        help="running: load the golden set and print the plan, without "
                             "calling out. Rescoring: score and print, without writing "
                             "the results file back")
    parser.add_argument("--fail-under", type=float, default=None, metavar="SCORE",
                        help="exit 1 if the mean field score is below this (default: off)")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------------------
# run mode
# --------------------------------------------------------------------------------------

def _run_command(args: argparse.Namespace) -> int:
    if args.baseline and args.max_attempts is not None:
        raise HarnessError("--baseline is one attempt by definition; drop --max-attempts")
    # Checked here rather than left to extract_profile. Zero would otherwise be swallowed by
    # the `or` below and silently become the default of 2, and a negative would reach the
    # plan, print a negative call budget, then raise a ValueError on the first case that the
    # broad handler reports as "the first case failed", blaming the provider for an
    # argument the operator typed.
    if args.max_attempts is not None and args.max_attempts < 1:
        raise HarnessError(
            f"--max-attempts {args.max_attempts} asks for fewer than one model call per "
            f"case, which cannot measure anything. It counts the first attempt, so 1 is "
            f"no retry and 2 is the production default.")

    golden_dir = (args.golden or DEFAULT_GOLDEN_DIR).resolve()
    cases = load_golden_set(golden_dir, only=args.only, limit=args.limit)

    model = args.model or DEFAULT_MODEL
    temperature = 0.0 if args.temperature is None else args.temperature
    max_attempts = 1 if args.baseline else (
        2 if args.max_attempts is None else args.max_attempts)
    mode = "baseline" if args.baseline else "gated"

    if args.dry_run:
        _print_plan(cases, model, max_attempts, mode)
        return 0

    _require_provider_client()
    out_path = _resolve_out_path(args.out, mode)
    print(f"{len(cases)} case(s) against {model} at temperature {temperature}, "
          f"mode {mode}, up to {len(cases) * max_attempts} model call(s).")
    print(f"writing to {out_path}\n")

    completer = MeteredCompleter(model=model, temperature=temperature)
    started_at = _utc_now()
    document: Dict[str, Any] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "run": {
            "started_at": started_at,
            "finished_at": None,
            "mode": mode,
            "model": model,
            "temperature": temperature,
            "max_attempts": max_attempts,
            "golden_dir": str(golden_dir),
            "case_ids": [case.case_id for case in cases],
        },
        "cases": [],
        "scoring": None,
    }

    records: List[Dict[str, Any]] = []
    scored: List[CaseScore] = []

    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case.case_id} ", end="", flush=True)
        completer.reset()
        try:
            result = extract_profile(
                case.transcript, model=model,
                complete=completer, max_attempts=max_attempts)
        except Exception as error:
            # Deliberately broad. A rate limit, a dropped socket or a revoked key is not a
            # fact about the model's output, and losing the nine cases already paid for to
            # a traceback on the tenth is the expensive way to find that out. The case is
            # recorded as an error and held out of the score.
            message = f"{type(error).__name__}: {error}"
            records.append(_error_record(case, completer.totals(), model, message))
            scored.append(score_error(case, message))
            print(f"error ({type(error).__name__})")
            if index == 1:
                # A failure on the very first call is configuration, not weather: a bad
                # model name, an expired key, a base URL pointing nowhere. Working through
                # the rest of the golden set would produce one copy of the same message per
                # case, and a results file that looks like a run.
                document["cases"] = records
                _write_document(out_path, document)
                raise HarnessError(
                    f"the first case failed before anything could be measured "
                    f"({message}). Stopped rather than repeating it across the whole "
                    f"golden set. Partial results: {out_path}") from None
        else:
            record = _case_record(case, result, completer.totals(), model)
            records.append(record)
            scored.append(score_case(case, result))
            print(_outcome_label(record))

        document["cases"] = records
        _write_document(out_path, document)

    run_score = score_run(scored)
    document["run"]["finished_at"] = _utc_now()
    document["scoring"] = run_score.to_dict()
    _write_document(out_path, document)

    _print_summary(document["run"], records, run_score)
    print(f"\nresults: {out_path}")
    return _exit_code(run_score, args.fail_under)


def _require_provider_client() -> None:
    """Fail before the first call if the client is not installed.

    Without this the missing import surfaces once per case, the run records eight identical
    errors and writes a results file that has to be thrown away. The check is cheap and the
    message names the extra to install.
    """
    try:
        import openai  # noqa: F401
    except ImportError:
        raise HarnessError(
            "the openai client is not installed, and a live eval needs it. "
            "Install it with: pip install -e \".[llm]\". "
            "Scoring a finished run (--rescore) and --dry-run need nothing.") from None


def _case_record(
    case: GoldenCase, result: ExtractionResult, usage: UsageTotals, model: str
) -> Dict[str, Any]:
    """Everything about one case that a later rescore or a human audit could want.

    `raw_responses` is the field that makes the file worth keeping. Every other field here
    is derived from it, and any of them can be recomputed later; the strings themselves
    cannot be recovered at any price except another API call.
    """
    return {
        "case_id": case.case_id,
        "source": str(case.source_path),
        "expectation": case.expectation,
        **_derived_fields(case, result),
        "raw_responses": list(result.raw_responses),
        "usage": usage.to_dict(),
        "cost_usd": estimate_cost_usd(model, usage.prompt_tokens, usage.completion_tokens),
        "error": None,
    }


def _derived_fields(case: GoldenCase, result: ExtractionResult) -> Dict[str, Any]:
    """The part of a case record that is computed from the responses rather than received.

    One definition, used by both the run and the rescore, because these are exactly the
    fields a rescore has to bring up to date. A rescore that refreshed `failure_kinds` and
    forgot `failures` would leave a file whose summary and whose detail disagree.
    """
    return {
        "ok": result.ok,
        "attempts": result.attempts,
        "profile": (dict(result.profile.model_dump())
                    if result.profile is not None else None),
        "failure_kinds": [kind.value for kind in result.failure_kinds()],
        "failures": [
            {
                "kind": failure.kind.value,
                "field": failure.field,
                "message": failure.message,
                "attempt": failure.attempt,
                "received": failure.received,
            }
            for failure in result.failures
        ],
        "first_response_valid": first_response_valid(case.transcript, result.raw_responses),
    }


def _error_record(
    case: GoldenCase, usage: UsageTotals, model: str, message: str
) -> Dict[str, Any]:
    return {
        "case_id": case.case_id,
        "source": str(case.source_path),
        "expectation": case.expectation,
        "ok": False,
        "attempts": usage.calls,
        "profile": None,
        "failure_kinds": [],
        "failures": [],
        "raw_responses": [],
        "first_response_valid": None,
        "usage": usage.to_dict(),
        "cost_usd": estimate_cost_usd(model, usage.prompt_tokens, usage.completion_tokens),
        "error": message,
    }


def first_response_valid(
    transcript: str, raw_responses: Sequence[str]
) -> Optional[bool]:
    """Would the model's first response have passed the gate on its own.

    This is the number that says what the retry is worth, and it is measured rather than
    inferred: the stored first response goes back through the real `extract_profile` with
    `max_attempts=1`, so the answer comes from the same parser and the same schema that
    judged it live. False here means that on an ungated pipeline, that response would have
    reached the ranker.

    It answers "did this pass the gate" and nothing more, so it is not a verdict on its own.
    On a case whose correct answer is a refusal, True here is the bad outcome: the model
    filled fields the transcript does not support and the gate had nothing to object to.
    `_print_totals` reports the figure over the profile cases only for that reason.

    Returns None when there is no first response to judge, which means the call itself
    failed and nothing was received.
    """
    if not raw_responses:
        return None
    replay = ReplayCompleter(raw_responses[:1])
    return extract_profile(transcript, complete=replay, max_attempts=1).ok


# --------------------------------------------------------------------------------------
# rescore mode
# --------------------------------------------------------------------------------------

def _rescore_command(args: argparse.Namespace) -> int:
    supplied = [flag for flag, value in (
        ("--baseline", args.baseline or None),
        ("--model", args.model),
        ("--temperature", args.temperature),
        ("--max-attempts", args.max_attempts),
        ("--limit", args.limit),
        # --case belongs here rather than being honoured. Scoring a subset and writing the
        # file back would leave a scoring block covering three cases beside a case list
        # holding eight, and nothing in the file would say which. Silently ignoring it was
        # worse: the operator asked to look at one case and got the whole run rewritten.
        ("--case", args.only or None),
    ) if value is not None]
    if supplied:
        raise HarnessError(
            f"{', '.join(supplied)} has no meaning with --rescore: rescoring makes no "
            f"model calls, covers the whole stored run and cannot change how that run was "
            f"produced")

    document = _read_document(args.rescore)
    run_meta = document["run"]
    golden_dir = Path(args.golden or run_meta.get("golden_dir") or DEFAULT_GOLDEN_DIR)
    if not golden_dir.exists():
        raise HarnessError(
            f"the run was scored against {golden_dir}, which no longer exists. "
            f"Pass --golden to point at the current golden set.")

    cases = {case.case_id: case for case in load_golden_set(golden_dir)}
    records = document["cases"]
    max_attempts = int(run_meta.get("max_attempts", 2))

    print(f"rescoring {len(records)} case(s) from {args.rescore}")
    print(f"golden set: {golden_dir}\n")

    scored: List[CaseScore] = []
    for record in records:
        case_id = record["case_id"]
        case = cases.get(case_id)
        if case is None:
            message = (f"case {case_id!r} is in the run but not in {golden_dir}, so there "
                       f"is nothing to score it against")
            print(f"  {case_id}: skipped, no longer in the golden set")
            # Without the case there is no transcript, so nothing stored against it can be
            # recomputed. Clearing the derived field is the difference between "unknown"
            # and a stale verdict presented as a current one.
            record["first_response_valid"] = None
            scored.append(_orphan_score(case_id, record.get("expectation", "profile"),
                                        message))
            continue

        if record.get("error"):
            scored.append(score_error(case, str(record["error"])))
            print(f"  {case_id}: skipped, the run recorded an error")
            continue

        responses = list(record.get("raw_responses") or [])
        if not responses:
            scored.append(score_error(case, "the run stored no model responses"))
            print(f"  {case_id}: skipped, no stored responses")
            continue

        # Computed before the replay, because it survives a replay that cannot complete:
        # judging the first response takes one attempt and can never run out of stored
        # ones. That keeps the "what the gate buys" figure current even for a case whose
        # full retry path can no longer be reconstructed.
        record["first_response_valid"] = first_response_valid(case.transcript, responses)

        try:
            result = _replay(case, responses, max_attempts)
        except ReplayExhausted as error:
            scored.append(score_error(case, str(error)))
            print(f"  {case_id}: cannot replay, {error}")
            continue

        case_score = score_case(case, result)
        record.update(_derived_fields(case, result))
        scored.append(case_score)
        print(f"  {case_id}: {case_score.passed_count}/{len(case_score.counted_fields)}")

    missing = sorted(set(cases) - {record["case_id"] for record in records})
    if missing:
        print(f"\nnote: {len(missing)} golden case(s) are not in this run and were not "
              f"scored: {', '.join(missing)}")

    run_score = score_run(scored)
    run_meta["rescored_at"] = _utc_now()
    run_meta["rescored_against"] = str(golden_dir)
    document["scoring"] = run_score.to_dict()

    out_path = Path(args.out) if args.out else Path(args.rescore)
    # A rescore with no --out overwrites the file it was handed, and the raw responses in
    # that file cannot be recovered at any price except another API call. --dry-run is the
    # flag an operator reaches for to look before touching anything, so here it means the
    # same as it does on a run: do the work, print the result, perform no side effect.
    if args.dry_run:
        print()
        _print_summary(run_meta, records, run_score)
        print(f"\ndry run: {out_path} was not written")
        return _exit_code(run_score, args.fail_under)

    _write_document(out_path, document)

    print()
    _print_summary(run_meta, records, run_score)
    print(f"\nresults: {out_path}")
    return _exit_code(run_score, args.fail_under)


def _replay(
    case: GoldenCase, responses: Sequence[str], max_attempts: int
) -> ExtractionResult:
    """Re-run the extraction loop over stored responses.

    The stored responses go through `extract_profile` itself, not a copy of its logic. That
    is what makes a rescore worth running after a change to the schema: the parse, the
    classification and the retry decision are all re-executed against the current code, and
    a constraint that was tightened yesterday shows up as a different result today.

    `max_attempts` comes from the stored run rather than the current default, because it is
    a property of how those responses were produced. A baseline run recorded one response
    and had a budget of one; rescoring it with a budget of two would invite a retry that
    the run itself never allowed.

    The budget is not quietly clipped to the number of stored responses. If the loop asks
    for an attempt the run never made, `ReplayCompleter` raises and the case is reported as
    unscoreable. Clipping instead would produce a verdict that reads like a measurement of
    today's pipeline while actually describing a shorter retry budget than today's pipeline
    uses.
    """
    replay = ReplayCompleter(responses, case_id=case.case_id)
    return extract_profile(
        case.transcript, complete=replay, max_attempts=max(1, max_attempts))


def _orphan_score(case_id: str, expectation: str, message: str) -> CaseScore:
    """A stored case with no golden case left to compare against. Held out of the totals."""
    return CaseScore(
        case_id=case_id,
        expectation=expectation,
        fields=(FieldScore(EXTRACTION_FIELD, Verdict.SKIPPED, message),),
        note=f"not scored: {message}",
    )


# --------------------------------------------------------------------------------------
# results file IO
# --------------------------------------------------------------------------------------

def _resolve_out_path(out: Optional[Path], mode: str) -> Path:
    """Where results land. The default name carries the real clock, never an invented one."""
    if out is not None:
        return Path(out)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return DEFAULT_RESULTS_DIR / f"{mode}-{stamp}.json"


def _write_document(path: Path, document: Dict[str, Any]) -> None:
    """Write the results file, replacing the previous one atomically.

    Through a temporary file and `os.replace` because this is called after every case. A
    process killed halfway through a plain write leaves a truncated JSON file, and the
    responses it was in the middle of recording are the expensive part of the run.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n")
    os.replace(temporary, path)


def _read_document(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise HarnessError(f"no results file at {path}")
    try:
        document = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise HarnessError(f"{path}: not valid JSON ({error.msg})") from None

    if not isinstance(document, dict) or "cases" not in document or "run" not in document:
        raise HarnessError(f"{path}: not a results file written by this harness")

    version = document.get("schema_version")
    if version != RESULTS_SCHEMA_VERSION:
        raise HarnessError(
            f"{path}: results schema version {version!r}, this harness writes "
            f"{RESULTS_SCHEMA_VERSION}. Rescoring it could read a field that has since "
            f"changed meaning.")
    return document


# --------------------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------------------

def _print_plan(
    cases: Sequence[GoldenCase], model: str, max_attempts: int, mode: str
) -> None:
    """What a real run would do, printed without doing any of it."""
    width = max((len(case.case_id) for case in cases), default=4)
    print(f"{len(cases)} case(s) would run against {model}, mode {mode}, "
          f"up to {len(cases) * max_attempts} model call(s).\n")
    print(f"{'case'.ljust(width)}  expect   transcript  source")
    for case in cases:
        chars = f"{len(case.transcript)} ch"
        print(f"{case.case_id.ljust(width)}  {case.expectation.ljust(7)}  "
              f"{chars.ljust(10)}  {case.source_path.name}")
    print("\nno model calls were made.")


def _outcome_label(record: Dict[str, Any]) -> str:
    if record.get("error"):
        return "error"
    if record["ok"]:
        return f"profile in {record['attempts']} attempt(s)"
    kinds = ", ".join(record["failure_kinds"]) or "no failures recorded"
    return f"failed: {kinds}"


def _print_summary(
    run_meta: Dict[str, Any], records: Sequence[Dict[str, Any]], run_score: RunScore
) -> None:
    """The table an operator reads. Fixed width, standard library only."""
    by_id = {case.case_id: case for case in run_score.cases}
    id_width = max([len(record["case_id"]) for record in records] + [4])
    outcome_width = 26

    header = (f"{'case'.ljust(id_width)}  {'expect'.ljust(7)}  "
              f"{'outcome'.ljust(outcome_width)}  {'att':>3}  {'fields':>6}  {'score':>5}  "
              f"{'tokens':>8}")
    rule = "-" * len(header)
    print(header)
    print(rule)

    for record in records:
        case_score = by_id.get(record["case_id"])
        if case_score is None or not case_score.scoreable:
            # The stored outcome is not reported for a case that could not be scored. It
            # may be a verdict from an older schema, and printing it next to an empty score
            # column reads as though the run measured something it did not.
            outcome = "error" if record.get("error") else "not scored"
            fields, score = "-", "-"
        else:
            outcome = _truncate(_outcome_label(record), outcome_width)
            fields = f"{case_score.passed_count}/{len(case_score.counted_fields)}"
            score = f"{case_score.score:.2f}"
        tokens = record.get("usage", {}).get("total_tokens")
        print(f"{record['case_id'].ljust(id_width)}  "
              f"{str(record.get('expectation', '')).ljust(7)}  "
              f"{outcome.ljust(outcome_width)}  {record.get('attempts', 0):>3}  "
              f"{fields:>6}  {score:>5}  "
              f"{(f'{tokens:,}' if tokens is not None else 'n/a'):>8}")

    print(rule)
    _print_totals(run_meta, records, run_score)


def _print_totals(
    run_meta: Dict[str, Any], records: Sequence[Dict[str, Any]], run_score: RunScore
) -> None:
    mean = run_score.mean_field_score
    mean_text = f"{mean:.3f}" if mean is not None else "n/a (nothing scored)"
    print(f"{len(run_score.scoreable)} case(s) scored, "
          f"{run_score.strict_passes} fully correct, mean field score {mean_text}")
    if run_score.unscoreable:
        ids = ", ".join(case.case_id for case in run_score.unscoreable)
        print(f"{len(run_score.unscoreable)} case(s) not scored: {ids}")

    # Only the cases whose right answer is a profile. On a case that expects a refusal,
    # passing the gate is the failure: it means the model invented the fields the transcript
    # does not support. Counting it as a success would credit the headline that argues for
    # the gate with the one outcome the golden set calls the worst available.
    judged = [record for record in records
              if record.get("first_response_valid") is not None
              and record.get("expectation") != "failure"]
    if judged:
        valid = sum(1 for record in judged if record["first_response_valid"])
        print(f"first response passed the gate unaided: {valid}/{len(judged)} "
              f"(cases expecting a profile)")
    recovered = [record["case_id"] for record in records
                 if record.get("ok") and record.get("attempts", 1) > 1]
    if recovered:
        print(f"recovered only by the corrective retry: {', '.join(recovered)}")

    rates = run_score.field_pass_rates()
    if rates:
        print("per-field: " + ", ".join(
            f"{name} {passed}/{counted}" for name, (passed, counted) in rates.items()))

    _print_usage(run_meta, records)


def _print_usage(run_meta: Dict[str, Any], records: Sequence[Dict[str, Any]]) -> None:
    """Tokens as measured, and cost only if a rate was configured."""
    per_case = [
        CallUsage(
            prompt_tokens=record.get("usage", {}).get("prompt_tokens"),
            completion_tokens=record.get("usage", {}).get("completion_tokens"),
        )
        for record in records
    ]
    totals = sum_usage(per_case)
    calls = sum(int(record.get("usage", {}).get("calls") or 0) for record in records)

    if not totals.reported:
        print(f"model calls: {calls}; tokens: not reported by the provider")
        return

    print(f"model calls: {calls}; tokens: prompt {totals.prompt_tokens:,} + completion "
          f"{totals.completion_tokens:,} = {totals.total_tokens:,}")

    cost = estimate_cost_usd(
        str(run_meta.get("model", "")), totals.prompt_tokens, totals.completion_tokens)
    if cost is None:
        print("cost: not configured. Add a rate for this model in evals/config.py.")
    else:
        print(f"cost: ${cost:.4f} at the rate configured in evals/config.py")


def _truncate(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _utc_now() -> str:
    """Real clock, ISO 8601, UTC. Never a value passed in from anywhere."""
    return datetime.now(timezone.utc).isoformat()


def _exit_code(run_score: RunScore, fail_under: Optional[float]) -> int:
    """Zero unless the caller asked for a threshold and the run missed it.

    There is no default threshold. A number baked in here would be somebody's guess at what
    good looks like, applied to a golden set they have not seen, and CI would start failing
    on it. The flag exists so a team that has agreed on a bar can enforce theirs.
    """
    if fail_under is None:
        return 0
    mean = run_score.mean_field_score
    if mean is None:
        print("nothing was scored, so --fail-under cannot be evaluated", file=sys.stderr)
        return 1
    if mean < fail_under:
        print(f"mean field score {mean:.3f} is below --fail-under {fail_under:.3f}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
