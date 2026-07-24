"""Loading the golden set, and refusing to guess when a case does not make sense.

The golden set is the only thing in this harness that says what "correct" means, so it is
the one input worth being strict about. A case that silently fails to load takes its
expectation with it, the run reports a smaller denominator, and the score goes up. That is
the failure mode this module exists to prevent: every JSON file under the golden directory
is either a case or a hard error naming the file and the problem.

Two tolerances are deliberate:

Layout is not fixed. Cases may be one object per file, a list in a single file, a
`{"cases": [...]}` wrapper, or JSON Lines. A transcript may be inline text or a path to a
sibling file. An expected profile may be inline or a path to a profile JSON. That
flexibility costs about sixty lines here and means the golden set can be organised however
it reads best without this file objecting.

Key names have aliases. `case_id` / `id` / `name` all identify a case; `profile` /
`expected` / `expected_profile` all carry the expectation. Naming is the sort of thing two
people disagree about harmlessly, and a harness that rejects a case over a synonym is a
harness people work around.

What is not tolerated is ambiguity about meaning. A case that expects both a profile and a
failure, a case that expects neither, a failure kind outside the taxonomy, a transcript
path that does not resolve, two cases sharing an id: each of those is a question this
module cannot answer on the author's behalf, so it raises.

The expected profile is validated through `src.schema.validate_payload`, the same gate the
model's output goes through. A golden profile that would not survive the gate cannot be a
correct answer, and finding that out at load time beats finding out halfway through a run
that has already been paid for.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.schema import FailureKind, validate_payload

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GOLDEN_DIR = REPO_ROOT / "evals" / "golden"

# Files under the golden directory that are not cases. Anything else that parses as JSON
# and is not a recognisable case raises, because quietly skipping a file is how a golden
# set shrinks without anybody noticing.
_SKIPPED_STEMS = ("schema", "index", "manifest")

# Suffixes that make a short single-line string a reference rather than a transcript. A
# 22 character value ending in .txt is a file name, not a phone call, and sending it to a
# model as the transcript would produce a confident profile extracted from nothing.
_REFERENCE_SUFFIXES = (".txt", ".text", ".md", ".transcript")

_ID_KEYS = ("case_id", "id", "name", "slug")
_TRANSCRIPT_KEYS = ("transcript", "transcript_text", "call", "text")
_TRANSCRIPT_PATH_KEYS = ("transcript_path", "transcript_file", "transcript_ref")
_PROFILE_KEYS = ("expected_profile", "expected", "profile", "golden", "expected_output")
_PROFILE_REF_KEYS = (
    "profile_ref", "profile_path", "profile_file",
    "expected_profile_ref", "expected_profile_path",
)
_EXPECT_KEYS = ("expect", "expects", "expectation", "outcome")
_FAILURE_KEYS = (
    "failure", "expected_failure", "expect_failure", "expected_failure_kind",
    "expected_failure_kinds", "expected_failures",
)
_FAILURE_FIELD_KEYS = (
    "unsupported_fields", "failure_fields", "expected_failure_fields", "missing_fields",
)
_INFERRED_KEYS = (
    "inferred_fields", "requires_inference", "implied_fields",
    "inferred", "notes_required_for",
)
_DESCRIPTION_KEYS = ("title", "description", "why", "summary", "about")

_PROFILE_EXPECT_WORDS = frozenset({"profile", "success", "ok", "extract", "extraction"})
_FAILURE_EXPECT_WORDS = frozenset({"failure", "fail", "refusal", "refuse", "reject", "none"})

# Every key this module reads. Unknown keys are left alone: the golden set carries
# annotations written for a human reader, and policing those is not this file's business.
_RECOGNISED = frozenset(
    _ID_KEYS + _TRANSCRIPT_KEYS + _TRANSCRIPT_PATH_KEYS + _PROFILE_KEYS
    + _PROFILE_REF_KEYS + _EXPECT_KEYS + _FAILURE_KEYS + _FAILURE_FIELD_KEYS
    + _INFERRED_KEYS
)


class GoldenSetError(Exception):
    """A golden case cannot be read as an expectation.

    Always raised with the file path in the message. The person who sees this error is the
    person editing the golden set, and "case 3 is malformed" sends them through every file
    in the directory.
    """


@dataclass(frozen=True)
class GoldenCase:
    """One transcript and the outcome the pipeline is expected to produce from it.

    Exactly one of `expected_profile` and `expects_failure` is set. A case that expects a
    failure is not a broken case: the golden set includes transcripts where the honest
    answer is a refusal, and a run that fabricates a profile for one of those has done
    something worse than getting a number wrong. It has produced output that nothing
    downstream will question.

    `notes_required` drives the notes check. It is true when the case names the fields that
    had to be inferred, and true when it does not name them but the expected profile
    carries notes of its own, which is the golden set saying this transcript cannot be
    turned into a profile without showing some work.
    """

    case_id: str
    transcript: str
    source_path: Path
    expected_profile: Optional[Dict[str, Any]] = None
    expects_failure: bool = False
    expected_failure_kinds: Tuple[FailureKind, ...] = ()
    expected_failure_fields: Tuple[str, ...] = ()
    inferred_fields: Tuple[str, ...] = ()
    notes_required: bool = False
    description: str = ""

    @property
    def expectation(self) -> str:
        """One word for the summary table: what this case is waiting to see."""
        return "failure" if self.expects_failure else "profile"


def load_golden_set(
    golden_dir: Path = DEFAULT_GOLDEN_DIR,
    *,
    only: Sequence[str] = (),
    limit: Optional[int] = None,
) -> List[GoldenCase]:
    """Read every case under `golden_dir`, sorted by case id.

    Args:
        golden_dir: Directory holding the case files.
        only: Case ids to keep. Empty means all. An id that matches nothing raises, since a
            filter that silently selects zero cases produces a run that looks clean.
        limit: Keep at most this many cases after filtering, for a cheap smoke run.

    Raises:
        GoldenSetError: The directory is missing, holds no cases, or holds a case this
            module cannot read as an unambiguous expectation.
    """
    if not golden_dir.exists():
        raise GoldenSetError(
            f"no golden set at {golden_dir}: expected a directory of case files "
            f"(pass --golden to point somewhere else)")
    if not golden_dir.is_dir():
        raise GoldenSetError(f"{golden_dir} is a file, and the golden set is a directory")

    cases: List[GoldenCase] = []
    for path in _case_files(golden_dir):
        cases.extend(_load_file(path, golden_dir))

    if not cases:
        raise GoldenSetError(
            f"{golden_dir} contains no cases: looked for .json and .jsonl files")

    _reject_duplicate_ids(cases)
    cases.sort(key=lambda case: case.case_id)

    if only:
        wanted = list(dict.fromkeys(only))
        by_id = {case.case_id: case for case in cases}
        missing = [case_id for case_id in wanted if case_id not in by_id]
        if missing:
            raise GoldenSetError(
                f"no case named {', '.join(missing)} in {golden_dir}. "
                f"Available: {', '.join(sorted(by_id))}")
        cases = [by_id[case_id] for case_id in wanted]

    if limit is not None:
        if limit < 1:
            raise GoldenSetError("--limit must be at least 1")
        cases = cases[:limit]
    return cases


def _case_files(golden_dir: Path) -> List[Path]:
    """Case files under the golden directory, in a stable order."""
    return [
        path for path in sorted(golden_dir.rglob("*"))
        if path.is_file()
        and path.suffix in (".json", ".jsonl")
        and not path.name.startswith((".", "_"))
        and path.stem.lower() not in _SKIPPED_STEMS
    ]


def _load_file(path: Path, golden_dir: Path) -> List[GoldenCase]:
    """Parse one file into cases. A file holds one case, a list, or a wrapped list."""
    try:
        text = path.read_text()
    except OSError as error:
        raise GoldenSetError(f"{path}: cannot be read ({error})") from None

    raw_cases = (_parse_jsonl(path, text) if path.suffix == ".jsonl"
                 else _parse_json(path, text))
    return [_build_case(raw, path, golden_dir, index, len(raw_cases))
            for index, raw in enumerate(raw_cases)]


def _parse_jsonl(path: Path, text: str) -> List[Any]:
    payloads: List[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payloads.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise GoldenSetError(
                f"{path} line {line_number}: not valid JSON ({error.msg})") from None
    return payloads


def _parse_json(path: Path, text: str) -> List[Any]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise GoldenSetError(
            f"{path}: not valid JSON ({error.msg} at line {error.lineno} "
            f"column {error.colno})") from None

    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("cases", "golden", "items"):
            wrapped = payload.get(key)
            if isinstance(wrapped, list):
                return wrapped
        return [payload]
    raise GoldenSetError(
        f"{path}: top level is {type(payload).__name__}, expected an object or a list of "
        f"case objects")


def _build_case(
    raw: Any, path: Path, golden_dir: Path, index: int, total: int
) -> GoldenCase:
    where = f"{path} (case {index + 1})"
    if not isinstance(raw, dict):
        raise GoldenSetError(f"{where}: expected an object, found {type(raw).__name__}")

    case_id = _case_id(raw, path, index, total)
    where = f"{path} [{case_id}]"

    if not _RECOGNISED.intersection(raw):
        raise GoldenSetError(
            f"{where}: no recognisable case keys. A case needs a transcript and either an "
            f"expected profile or an expected failure. If this file is not a case, rename "
            f"it with a leading underscore.")

    transcript = _transcript(raw, path, golden_dir, where)
    declared = _declared_expectation(raw, where)
    expects_failure, kinds, failure_fields = _expected_failure(raw, where)
    expects_failure = expects_failure or declared == "failure"
    has_profile = (_first_present(raw, _PROFILE_KEYS) is not None
                   or _first_present(raw, _PROFILE_REF_KEYS) is not None)

    # The ambiguity is settled before the profile is validated, so a case that expects a
    # failure and also carries a profile is reported as the contradiction it is rather than
    # as a list of schema complaints about a profile that should not be there.
    if has_profile and expects_failure:
        raise GoldenSetError(
            f"{where}: expects a failure and also carries an expected profile. One case, "
            f"one correct answer.")
    if not has_profile and not expects_failure:
        raise GoldenSetError(
            f"{where}: no expectation. Give it a profile (the one the transcript supports) "
            f"or a failure (the kind of refusal that is the right answer).")

    expected_profile = (None if expects_failure
                        else _expected_profile(raw, path, golden_dir, where))

    inferred = _inferred_fields(raw, where)
    notes_required = bool(inferred) or bool(
        expected_profile is not None and expected_profile.get("notes"))

    return GoldenCase(
        case_id=case_id,
        transcript=transcript,
        source_path=path,
        expected_profile=expected_profile,
        expects_failure=expects_failure,
        expected_failure_kinds=kinds,
        expected_failure_fields=failure_fields,
        inferred_fields=inferred,
        notes_required=notes_required,
        description=str(_first_present(raw, _DESCRIPTION_KEYS) or ""),
    )


def _case_id(raw: Dict[str, Any], path: Path, index: int, total: int) -> str:
    """The case id, falling back to the file stem for one-case-per-file layouts."""
    value = _first_present(raw, _ID_KEYS)
    if isinstance(value, str) and value.strip():
        return value.strip()
    if value is not None:
        raise GoldenSetError(
            f"{path} (case {index + 1}): id must be a non-empty string, found {value!r}")
    return path.stem if total == 1 else f"{path.stem}-{index + 1}"


def _declared_expectation(raw: Dict[str, Any], where: str) -> Optional[str]:
    """Read an explicit `expect: profile` / `expect: failure` marker if the case has one."""
    value = _first_present(raw, _EXPECT_KEYS)
    if value is None:
        return None
    if not isinstance(value, str):
        raise GoldenSetError(
            f"{where}: expect is {type(value).__name__}, expected 'profile' or 'failure'")
    word = value.strip().lower()
    if word in _PROFILE_EXPECT_WORDS:
        return "profile"
    if word in _FAILURE_EXPECT_WORDS:
        return "failure"
    raise GoldenSetError(f"{where}: expect is {value!r}, expected 'profile' or 'failure'")


def _transcript(raw: Dict[str, Any], path: Path, golden_dir: Path, where: str) -> str:
    """Inline transcript text, or the contents of the file the case points at.

    A value under one of the transcript keys is treated as a reference when it is a single
    short line with a text-file suffix, and as the transcript itself otherwise. The
    distinction has to be made somewhere, and a reference that fails to resolve raises
    instead of falling back to inline. Handing "cases/07.txt" to a model as if it were a
    phone call produces a profile built out of nothing, and it would score like any other
    bad extraction rather than like the harness bug it is.
    """
    inline = _first_present(raw, _TRANSCRIPT_KEYS)
    reference = _first_present(raw, _TRANSCRIPT_PATH_KEYS)

    if inline is not None and reference is not None:
        raise GoldenSetError(
            f"{where}: carries both an inline transcript and a transcript path. Keep one, "
            f"so there is no question which the run used.")

    if isinstance(inline, list):
        inline = "\n".join(str(line) for line in inline)

    if inline is not None and _looks_like_reference(inline):
        reference, inline = inline, None

    if inline is not None:
        if not isinstance(inline, str) or not inline.strip():
            raise GoldenSetError(f"{where}: transcript is empty or not text")
        return inline

    if reference is None:
        raise GoldenSetError(
            f"{where}: no transcript. Use 'transcript' for inline text or a path to a "
            f"transcript file.")
    if not isinstance(reference, str) or not reference.strip():
        raise GoldenSetError(f"{where}: transcript path is empty or not a string")

    resolved = _resolve_path(reference.strip(), path, golden_dir)
    if resolved is None:
        raise GoldenSetError(
            f"{where}: transcript path {reference!r} does not resolve. Tried relative to "
            f"{path.parent}, {golden_dir} and {REPO_ROOT}.")
    text = resolved.read_text()
    if not text.strip():
        raise GoldenSetError(f"{where}: transcript file {resolved} is empty")
    return text


def _looks_like_reference(value: Any) -> bool:
    """A short single line with a text-file suffix is a path, not a transcript."""
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return (
        "\n" not in stripped
        and len(stripped) <= 300
        and stripped.lower().endswith(_REFERENCE_SUFFIXES)
    )


def _resolve_path(reference: str, path: Path, golden_dir: Path) -> Optional[Path]:
    """Resolve a case-relative, golden-relative or repo-relative path, in that order."""
    candidate = Path(reference)
    if candidate.is_absolute():
        return candidate if candidate.is_file() else None
    for base in (path.parent, golden_dir, REPO_ROOT):
        resolved = base / candidate
        if resolved.is_file():
            return resolved
    return None


def _expected_profile(
    raw: Dict[str, Any], path: Path, golden_dir: Path, where: str
) -> Optional[Dict[str, Any]]:
    """The expected profile, inline or referenced, put through the production gate.

    Running the golden through `validate_payload` is not ceremony. The scorer reads
    `expected["home_lat"]` and its neighbours directly, so a golden profile missing a key
    would raise a KeyError from inside the scorer, mid-run, after the model calls are paid
    for. Here it is a load-time error naming the file and the field.
    """
    inline = _first_present(raw, _PROFILE_KEYS)
    reference = _first_present(raw, _PROFILE_REF_KEYS)

    if inline is not None and reference is not None:
        raise GoldenSetError(
            f"{where}: carries both an inline expected profile and a profile path. "
            f"Keep one.")

    payload: Any = inline
    if reference is not None:
        if not isinstance(reference, str) or not reference.strip():
            raise GoldenSetError(f"{where}: profile path is empty or not a string")
        resolved = _resolve_path(reference.strip(), path, golden_dir)
        if resolved is None:
            raise GoldenSetError(
                f"{where}: profile path {reference!r} does not resolve. Tried relative to "
                f"{path.parent}, {golden_dir} and {REPO_ROOT}.")
        try:
            payload = json.loads(resolved.read_text())
        except json.JSONDecodeError as error:
            raise GoldenSetError(
                f"{where}: profile file {resolved} is not valid JSON ({error.msg})") \
                from None

    if payload is None:
        return None
    if not isinstance(payload, dict):
        raise GoldenSetError(
            f"{where}: expected profile is {type(payload).__name__}, expected an object")

    profile, failures = validate_payload(payload, attempt=1)
    if profile is None:
        detail = "\n  ".join(failure.describe() for failure in failures)
        raise GoldenSetError(
            f"{where}: the expected profile does not pass the schema gate, so it cannot be "
            f"the correct answer\n  {detail}")
    return dict(profile.model_dump())


def _expected_failure(
    raw: Dict[str, Any], where: str
) -> Tuple[bool, Tuple[FailureKind, ...], Tuple[str, ...]]:
    """Whether the case expects a refusal, which diagnoses count, and on which fields.

    Accepts a bare `true` (any failure is correct), a kind, a list of kinds, or an object
    carrying `kinds` and `fields`. The fields may also sit beside the kinds at the top of
    the case. A list of kinds is a set of acceptable diagnoses, matched if any of them
    appears: the taxonomy exists so a failure can be acted on, and `missing_field` (the fact
    was never said) points somewhere different from `unparseable_json` (the request is
    wrong).
    """
    fields = _string_tuple(
        _first_present(raw, _FAILURE_FIELD_KEYS), f"{where}: unsupported fields")

    value = _first_present(raw, _FAILURE_KEYS)
    if value is None or value is False:
        return False, (), ()
    if value is True:
        return True, (), fields

    if isinstance(value, dict):
        fields = fields or _string_tuple(value.get("fields"), f"{where}: failure.fields")
        value = value.get("kinds", value.get("kind"))
        if value is None:
            return True, (), fields

    raw_kinds = value if isinstance(value, list) else [value]
    kinds: List[FailureKind] = []
    for entry in raw_kinds:
        if not isinstance(entry, str):
            raise GoldenSetError(
                f"{where}: expected failure kind is {type(entry).__name__}, expected a "
                f"string from the taxonomy")
        try:
            kinds.append(FailureKind(entry.strip().lower()))
        except ValueError:
            valid = ", ".join(kind.value for kind in FailureKind)
            raise GoldenSetError(
                f"{where}: {entry!r} is not a FailureKind. Valid kinds: {valid}") from None
    if not kinds:
        raise GoldenSetError(
            f"{where}: expected failure lists no kinds, which says nothing. Use true for "
            f"'any failure'.")
    return True, tuple(kinds), fields


def _inferred_fields(raw: Dict[str, Any], where: str) -> Tuple[str, ...]:
    """Fields the transcript does not state outright, when the case names them."""
    value = _first_present(raw, _INFERRED_KEYS)
    if value is None:
        return ()
    return _string_tuple(value, f"{where}: inferred fields")


def _string_tuple(value: Any, where: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise GoldenSetError(
            f"{where} is {type(value).__name__}, expected a list of field names")
    return tuple(str(name).strip() for name in value if str(name).strip())


def _first_present(raw: Dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in raw:
            return raw[key]
    return None


def _reject_duplicate_ids(cases: Sequence[GoldenCase]) -> None:
    seen: Dict[str, Path] = {}
    for case in cases:
        if case.case_id in seen:
            raise GoldenSetError(
                f"two cases share the id {case.case_id!r}: {seen[case.case_id]} and "
                f"{case.source_path}. Results are keyed by id, so one would overwrite the "
                f"other.")
        seen[case.case_id] = case.source_path
