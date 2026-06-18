"""End-to-end runner for the Cinesis good-fit test.

Usage:
    # deterministic ranking using a pre-extracted profile (no API key needed):
    python -m src.main --loads data/sample_loads.csv --profile data/sample_profile.json

    # full pipeline including LLM extraction from a transcript (needs OPENAI_API_KEY):
    python -m src.main --loads data/sample_loads.csv --transcript data/sample_conversation.txt
"""
import argparse
import csv
import json

from .models import DriverProfile, Load
from .ranking import evaluate


def _num(value):
    """Parse a CSV cell to float, or None when blank/missing (messy data)."""
    if value is None:
        return None
    value = value.strip()
    return float(value) if value else None


def _text(value):
    if value is None:
        return None
    value = value.strip()
    return value or None


def load_loads(path):
    loads = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            loads.append(Load(
                load_id=row["load_id"].strip(),
                origin=_text(row.get("origin")),
                origin_lat=_num(row.get("origin_lat")),
                origin_lon=_num(row.get("origin_lon")),
                destination=_text(row.get("destination")),
                dest_lat=_num(row.get("dest_lat")),
                dest_lon=_num(row.get("dest_lon")),
                price=_num(row.get("price")),
                weight_lbs=_num(row.get("weight_lbs")),
                trailer_type=_text(row.get("trailer_type")),
            ))
    return loads


def load_profile(path):
    with open(path) as f:
        return DriverProfile(**json.load(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loads", required=True)
    ap.add_argument("--profile", help="pre-extracted profile JSON (no API key needed)")
    ap.add_argument("--transcript", help="raw transcript; runs LLM extraction (needs API key)")
    args = ap.parse_args()

    if args.profile:
        profile = load_profile(args.profile)
    elif args.transcript:
        from .extraction import extract_profile
        with open(args.transcript) as f:
            profile = DriverProfile(**extract_profile(f.read()))
    else:
        ap.error("provide --profile or --transcript")

    loads = load_loads(args.loads)
    rows, eligible = evaluate(loads, profile)

    print(f"\nDriver: {profile.home_base} home base, runs {profile.trailer_types}, "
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
