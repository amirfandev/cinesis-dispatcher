"""Part B: filter loads by the driver's profile, then rank eligible loads by
effective rate per mile.

    effective rate/mile = price / (deadhead_to_origin + loaded_miles + deadhead_home)

The single highest-paying load is NOT necessarily eligible. We FILTER first
(trailer type, weight, minimum effective rate), then rank. That ordering is the
whole point of the exercise.
"""
from .geo import haversine_miles


def trip_legs(load, profile):
    """The three legs, all straight-line haversine miles."""
    deadhead_to_origin = haversine_miles(
        profile.current_lat, profile.current_lon, load.origin_lat, load.origin_lon)
    loaded_miles = haversine_miles(
        load.origin_lat, load.origin_lon, load.dest_lat, load.dest_lon)
    deadhead_home = haversine_miles(
        load.dest_lat, load.dest_lon, profile.home_lat, profile.home_lon)
    return deadhead_to_origin, loaded_miles, deadhead_home


def effective_rate_per_mile(load, profile):
    d_to_origin, loaded, d_home = trip_legs(load, profile)
    total = d_to_origin + loaded + d_home
    erpm = load.price / total if total > 0 else None
    return erpm, (d_to_origin, loaded, d_home, total)


def _is_complete(load):
    """A row is workable only if it has the fields needed to rank it."""
    return None not in (
        load.price, load.origin_lat, load.origin_lon, load.dest_lat, load.dest_lon,
        load.weight_lbs, load.trailer_type)


def evaluate(loads, profile):
    """Returns (all_rows, eligible_sorted). Each row is a dict with status + reason.

    status is one of: 'eligible', 'ineligible', 'excluded_incomplete'.
    eligible_sorted is the eligible rows ranked by effective rate/mile, highest first.
    """
    rows = []
    for load in loads:
        if not _is_complete(load):
            missing = [f for f in ("price", "destination", "weight", "trailer_type")
                       if getattr(load, "price" if f == "price" else
                                  "dest_lat" if f == "destination" else
                                  "weight_lbs" if f == "weight" else "trailer_type") is None]
            rows.append({"load": load, "status": "excluded_incomplete", "erpm": None,
                         "reason": "missing " + ", ".join(missing)})
            continue

        erpm, legs = effective_rate_per_mile(load, profile)
        reasons = []
        if load.trailer_type not in profile.trailer_types:
            reasons.append(f"trailer '{load.trailer_type}' not run by driver")
        if load.weight_lbs > profile.max_weight_lbs:
            reasons.append(f"weight {load.weight_lbs:.0f} over capacity {profile.max_weight_lbs:.0f}")
        if erpm is None:
            reasons.append("zero total distance")
        elif erpm < profile.min_rate_per_mile:
            reasons.append(f"effective rate {erpm:.3f} below minimum {profile.min_rate_per_mile:.3f}")

        rows.append({"load": load, "erpm": erpm, "legs": legs,
                     "status": "eligible" if not reasons else "ineligible",
                     "reason": "; ".join(reasons)})

    eligible = sorted((r for r in rows if r["status"] == "eligible"),
                      key=lambda r: r["erpm"], reverse=True)
    return rows, eligible
