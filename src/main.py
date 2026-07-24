"""End-to-end runner: load board in, ranked shortlist out.

Usage:
    # deterministic ranking using a pre-extracted profile (no API key needed):
    python -m src.main --loads data/loads.csv --profile data/profile.json

    # full pipeline including LLM extraction from a transcript (needs OPENAI_API_KEY):
    python -m src.main --loads data/loads.csv --transcript data/conversation.txt

Both routes end in the same place: a DriverProfile that has been through the validation
gate in schema.py. A profile file gets the same scrutiny as a model response because it
is the same thing, one generation later and usually hand-edited since.

The extraction import stays inside the --transcript branch so the ranking route never
touches the LLM client or its dependencies.
"""
import argparse
import csv
import json
import math
import sys

from .models import DriverProfile, Load
from .ranking import evaluate
from .schema import validate_payload


class InputError(Exception):
    """A file the run depends on cannot be turned into records worth computing on.

    Distinct from a row with a hole in it, which is the ranker's business and gets
    reported per load. This is the operator's business: the board has no load_id column,
    a price cell reads "TBD", the profile claims a latitude of 999. The run stops, and
    the message names the file and the field so somebody can go and look at the source.
    """


def _num(value: str | None, load_id: str, column: str) -> float | None:
    """Parse a CSV cell to float, or None when the cell is blank or absent.

    Blank is a real state on a load board (a rate that is not set yet), so it maps to
    None and gets handled downstream rather than defaulting to zero, which would make
    a free load look like the best rate on the board.

    A cell with content that does not parse is a different animal. "1,700" and "$1,700"
    are the same number wearing punctuation, so they are read as one. That is where the
    cleanup stops, which is the same line schema.py draws around model output.

    "TBD" is prose in a numeric column. Mapping it to None would file it as a rate the
    broker has not set, and the row would be excluded with a reason saying the price was
    absent when it was present and unreadable. So it stops the run instead, naming the row
    and the column, which is the version of this that gets the feed fixed.

    `nan`, `inf` and `1e400` get the same treatment, and they need an explicit check
    because `float()` accepts all three. There is no schema on this side of the pipeline:
    the profile has `ExtractedProfile` and the board has nothing, so a NaN that gets past
    here reaches the ranker unexamined. Every comparison against NaN is False, which
    inverts both screens at once. `weight_lbs > max_weight_lbs` is False, so an unreadable
    weight clears any capacity. `erpm < min_rate_per_mile` is False, so an unreadable price
    clears the rate floor. Then the row sorts on a key that has no order, and the shortlist
    stops being a function of the board: move the row up the CSV and it moves up the
    ranking. An infinity is worse behaved still, since it sorts to the top by construction.
    """
    if value is None:
        return None
    text = value.strip().replace(",", "")
    if text.startswith("$"):
        text = text[1:].strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        raise InputError(f"load {load_id}: column '{column}' holds {value.strip()!r}, "
                         f"which is not a number") from None
    if not math.isfinite(number):
        raise InputError(f"load {load_id}: column '{column}' holds {value.strip()!r}, "
                         f"which is not a finite number")
    return number


def _text(value: str | None) -> str | None:
    """Same idea as _num for string cells: empty and absent both become None."""
    if value is None:
        return None
    value = value.strip()
    return value or None


def load_loads(path: str) -> list[Load]:
    """Read the load board CSV. Missing columns and blank cells become None.

    The load_id column is the one exception to that tolerance. Every rejection this
    pipeline reports is addressed by id, so a board without ids produces output nobody
    can act on, and a row without one is a row the dispatcher cannot look up.
    """
    loads = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "load_id" not in reader.fieldnames:
            raise InputError(f"{path}: the board needs a load_id column, "
                             f"found {reader.fieldnames}")

        for line_number, row in enumerate(reader, start=2):
            load_id = _text(row.get("load_id"))
            if load_id is None:
                raise InputError(f"{path} line {line_number}: no load_id, and every "
                                 f"reason this pipeline reports is keyed by one")
            loads.append(Load(
                load_id=load_id,
                origin=_text(row.get("origin")),
                origin_lat=_num(row.get("origin_lat"), load_id, "origin_lat"),
                origin_lon=_num(row.get("origin_lon"), load_id, "origin_lon"),
                destination=_text(row.get("destination")),
                dest_lat=_num(row.get("dest_lat"), load_id, "dest_lat"),
                dest_lon=_num(row.get("dest_lon"), load_id, "dest_lon"),
                price=_num(row.get("price"), load_id, "price"),
                weight_lbs=_num(row.get("weight_lbs"), load_id, "weight_lbs"),
                trailer_type=_text(row.get("trailer_type")),
            ))
    return loads


def load_profile(path: str) -> DriverProfile:
    """Read a profile extracted earlier, so a run needs no API key, and revalidate it.

    A file on disk feels more trustworthy than a model response and is not: it is a model
    response that somebody has since edited by hand. This is also the route the README and
    CI both recommend, so skipping the gate here would leave the most travelled path into
    the arithmetic as the one with nothing checking its inputs. Both failure modes are
    ugly. A max_weight_lbs of "16.5k" raises a TypeError from inside a comparison in the
    ranker, several frames from the file that caused it, and a home_lat of 999 raises
    nothing at all and returns a confident, wrong shortlist.
    """
    with open(path) as f:
        try:
            payload = json.load(f)
        except json.JSONDecodeError as error:
            raise InputError(f"{path}: not valid JSON ({error})") from None

    profile, failures = validate_payload(payload, attempt=1)
    if profile is None:
        detail = "\n  ".join(failure.describe() for failure in failures)
        raise InputError(f"{path}: not a usable driver profile\n  {detail}")
    return DriverProfile(**profile.model_dump())


def profile_from_transcript(path: str) -> DriverProfile:
    """Run the LLM extraction over a raw transcript and hand back a validated profile.

    A failed extraction is a return value from extract_profile rather than an exception,
    so it has to be turned into one here. The failure kinds are printed with it because
    they are the part that says what to do next: unparseable_json is a problem with the
    request, missing_field usually means the fact was never said on the call.
    """
    from .extraction import extract_profile

    with open(path) as f:
        result = extract_profile(f.read())

    if result.profile is None:
        detail = "\n  ".join(failure.describe() for failure in result.failures)
        raise InputError(f"{path}: {result.summary()}\n  {detail}")
    return DriverProfile(**result.profile.model_dump())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--loads", required=True)
    ap.add_argument("--profile", help="pre-extracted profile JSON (no API key needed)")
    ap.add_argument("--transcript", help="raw transcript; runs LLM extraction (needs API key)")
    args = ap.parse_args()

    if not args.profile and not args.transcript:
        ap.error("provide --profile or --transcript")

    try:
        profile = (load_profile(args.profile) if args.profile
                   else profile_from_transcript(args.transcript))
        loads = load_loads(args.loads)
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None

    rows, eligible = evaluate(loads, profile)

    print(f"\nDriver: {profile.home_base} home base, "
          f"runs {'/'.join(profile.trailer_types)}, "
          f"cap {profile.max_weight_lbs:.0f} lbs, min {profile.min_rate_per_mile:.3f}/mi, "
          f"currently {profile.current_location}\n")

    print("TOP 3 ELIGIBLE LOADS (by effective rate/mile):")
    for i, r in enumerate(eligible[:3], 1):
        d_o, loaded, d_h, total = r["legs"]
        print(f"  {i}. {r['load'].load_id}  {r['load'].origin} -> {r['load'].destination}  "
              f"${r['load'].price:.0f}  erpm={r['erpm']:.3f}  "
              f"(legs: {d_o:.0f}+{loaded:.0f}+{d_h:.0f}={total:.0f} mi)")

    print("\nREJECTED / EXCLUDED:")
    for r in rows:
        if r["status"] != "eligible":
            erpm = f"{r['erpm']:.3f}" if r["erpm"] is not None else "n/a"
            print(f"  {r['load'].load_id}  [{r['status']}] erpm={erpm}  -> {r['reason']}")


if __name__ == "__main__":
    main()
