"""Great-circle distance between two lat/long points, in miles.

Distance here is straight line, not routed highway miles. That is a deliberate
simplification. Routed miles are typically 5 to 15 percent longer and depend on a
routing service, truck restrictions and the time of day, none of which are available
offline. Straight-line distance makes the ranking reproducible: the same board and the
same profile always give the same order, which is what you want when you are arguing
with a driver about why load B beat load A.

The bias is systematic, so it mostly cancels between loads and rarely reorders the top
of the list. Where it does not cancel is short urban lanes, which look better than they
run. Moving to real mileage means swapping this one function for a routing call.
"""
import math

EARTH_RADIUS_MILES = 3958.7613


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in miles. Inputs are decimal degrees."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(a))
