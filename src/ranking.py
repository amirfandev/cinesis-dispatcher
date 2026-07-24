"""Eligibility filtering and effective-rate ranking of a load board.

    effective rate/mile = price / (deadhead to origin + loaded miles + deadhead home)

Three decisions drive this module.

Filter first, then rank. Rate per mile says nothing about whether the driver can take
the load at all. A 46,000 lb dry van run can post the best rate on the board and still
be useless to an operator pulling a hotshot gooseneck. If you sort first and check
eligibility later, the top of the list is a load the driver has to refuse, and every
number you quote from it is wrong. So each load is checked against trailer type, weight
capacity and the driver's rate floor, and only the survivors are sorted.

Incomplete rows get their own status instead of being dropped. Boards arrive with
missing rates and blank destinations, and a row that quietly disappears looks the same
as a row that was never posted. Reporting it as excluded, with the field names that
were missing, tells the dispatcher the difference between "nothing good today" and
"the feed is broken".

Equipment names are compared case-insensitively. The two sides of the comparison come
from different places: the load board is a broker feed, the profile is whatever the
extraction step heard on a phone call. "hotshot" and "Hotshot" are the same trailer, and
a filter that disagrees rejects the entire board and points the blame at the broker.
Case is the only difference folded away here. "Dry Van" and "Van" may well be the same
equipment too, but that is a vocabulary judgement, and a filter that starts making those
is deciding what the driver hauls on his behalf.
"""
from typing import Any, TypeVar

from .geo import haversine_miles
from .models import DriverProfile, Load

Row = dict[str, Any]
T = TypeVar("T")

# Reason-string label -> the attributes whose absence it stands for. One map drives both
# the completeness check and the reason string, so no field can be required for ranking
# without also being named when it is missing. Coordinates are grouped under the place
# they describe: a row with a latitude and no longitude cannot be measured either way, and
# "missing origin" is more use to a dispatcher than "missing origin_lon".
_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "price": ("price",),
    "origin": ("origin_lat", "origin_lon"),
    "destination": ("dest_lat", "dest_lon"),
    "weight": ("weight_lbs",),
    "trailer_type": ("trailer_type",),
}


def _required(value: T | None, load: Load, field_name: str) -> T:
    """Return a value the completeness screen has already guaranteed is present.

    Reaching the error means somebody measured a row that `evaluate` would have excluded.
    Saying so names the load and the field, where the alternative is a TypeError raised
    from inside math.radians, three frames down, naming neither.
    """
    if value is None:
        raise ValueError(f"load {load.load_id}: {field_name} is required to rate this row")
    return value


def _missing_fields(load: Load) -> list[str]:
    """Names of the fields this row needs and does not have, in reporting order."""
    return [label for label, attrs in _REQUIRED_FIELDS.items()
            if any(getattr(load, attr) is None for attr in attrs)]


def _driver_runs_trailer(trailer_type: str, profile: DriverProfile) -> bool:
    """Whether this equipment is on the driver's list, ignoring case and stray spacing."""
    wanted = trailer_type.strip().casefold()
    return any(owned.strip().casefold() == wanted for owned in profile.trailer_types)


def trip_legs(load: Load, profile: DriverProfile) -> tuple[float, float, float]:
    """The three legs of the trip, in straight-line miles.

    The driver is paid for the loaded leg but drives all three, so the empty miles to
    the pickup and the empty miles home both belong in the denominator of the rate.
    """
    origin_lat = _required(load.origin_lat, load, "origin_lat")
    origin_lon = _required(load.origin_lon, load, "origin_lon")
    dest_lat = _required(load.dest_lat, load, "dest_lat")
    dest_lon = _required(load.dest_lon, load, "dest_lon")

    deadhead_to_origin = haversine_miles(
        profile.current_lat, profile.current_lon, origin_lat, origin_lon)
    loaded_miles = haversine_miles(origin_lat, origin_lon, dest_lat, dest_lon)
    deadhead_home = haversine_miles(
        dest_lat, dest_lon, profile.home_lat, profile.home_lon)
    return deadhead_to_origin, loaded_miles, deadhead_home


def effective_rate_per_mile(
    load: Load, profile: DriverProfile
) -> tuple[float | None, tuple[float, float, float, float]]:
    """Dollars per mile across the whole trip, plus the legs it was derived from.

    Returns None for the rate when the three legs sum to zero, which happens if a
    board row repeats the driver's own coordinates. Dividing there would raise, and a
    zero-mile trip has no meaningful rate to report.
    """
    price = _required(load.price, load, "price")
    d_to_origin, loaded, d_home = trip_legs(load, profile)
    total = d_to_origin + loaded + d_home
    erpm = price / total if total > 0 else None
    return erpm, (d_to_origin, loaded, d_home, total)


def evaluate(
    loads: list[Load], profile: DriverProfile
) -> tuple[list[Row], list[Row]]:
    """Returns (all_rows, eligible_sorted). Each row is a dict with status + reason.

    status is one of: 'eligible', 'ineligible', 'excluded_incomplete'.
    eligible_sorted is the eligible rows ranked by effective rate/mile, highest first.

    Every row that does not make the cut carries a reason string. That is what makes
    the ranking defensible to a driver who asks why his lane is missing from it.
    """
    rows: list[Row] = []
    for load in loads:
        missing = _missing_fields(load)
        if missing:
            rows.append({"load": load, "status": "excluded_incomplete", "erpm": None,
                         "reason": "missing " + ", ".join(missing)})
            continue

        # Past the screen above these are present. Binding them says so to the reader and
        # to the type checker, which cannot see through the comprehension in _missing_fields.
        trailer_type = _required(load.trailer_type, load, "trailer_type")
        weight_lbs = _required(load.weight_lbs, load, "weight_lbs")
        erpm, legs = effective_rate_per_mile(load, profile)

        reasons: list[str] = []
        if not _driver_runs_trailer(trailer_type, profile):
            reasons.append(f"trailer '{trailer_type}' not run by driver")
        if weight_lbs > profile.max_weight_lbs:
            reasons.append(
                f"weight {weight_lbs:.0f} over capacity {profile.max_weight_lbs:.0f}")
        if erpm is None:
            reasons.append("zero total distance")
        elif erpm < profile.min_rate_per_mile:
            reasons.append(
                f"effective rate {erpm:.3f} below minimum {profile.min_rate_per_mile:.3f}")

        rows.append({"load": load, "erpm": erpm, "legs": legs,
                     "status": "eligible" if not reasons else "ineligible",
                     "reason": "; ".join(reasons)})

    eligible = sorted((r for r in rows if r["status"] == "eligible"),
                      key=lambda r: r["erpm"], reverse=True)
    return rows, eligible
