"""Distance calculation, checked against distances that can be looked up.

The whole ranking rests on `haversine_miles`. If the radius constant or the formula is
wrong, nothing raises: every load is measured with the same wrong ruler, the output still
looks like a plausible shortlist, and the error only surfaces when a driver argues about a
number. So the values below are anchored to real city pairs rather than to whatever the
function happened to return on the day it was written.
"""
import math

import pytest

from src.geo import EARTH_RADIUS_MILES, haversine_miles

# Manhattan (40.7128, -74.0060) to downtown Los Angeles (34.0522, -118.2437). The
# great-circle distance between those centroids is about 2,445 miles. Published air
# distance for the city pair is 2,445 to 2,450 miles depending on the reference points,
# and the flown JFK to LAX route is 2,475 miles.
NYC = (40.7128, -74.0060)
LOS_ANGELES = (34.0522, -118.2437)
NYC_TO_LA_MILES = 2445.0

# Dallas to Houston: two centroids about 225 miles apart in a straight line. The drive is
# 239 miles on I-45, which is the 5 to 15 percent routing premium the module docstring
# describes and a standing reminder that these are not highway miles.
DALLAS = (32.7767, -96.7970)
HOUSTON = (29.7604, -95.3698)
DALLAS_TO_HOUSTON_MILES = 225.0


def test_transcontinental_pair_matches_published_air_distance():
    assert haversine_miles(*NYC, *LOS_ANGELES) == pytest.approx(NYC_TO_LA_MILES, abs=15.0)


def test_regional_pair_matches_published_air_distance():
    assert haversine_miles(*DALLAS, *HOUSTON) == pytest.approx(DALLAS_TO_HOUSTON_MILES, abs=5.0)


def test_one_degree_of_longitude_at_the_equator():
    """Pins the radius constant independently of any city pair.

    One degree along the equator is one 360th of the circumference. Swap the constant for
    a kilometre radius and this fails by a factor of 1.6, which is a much clearer signal
    than a city distance being quietly off by a few percent.
    """
    expected = EARTH_RADIUS_MILES * math.pi / 180
    assert haversine_miles(0.0, 0.0, 0.0, 1.0) == pytest.approx(expected, rel=1e-9)


def test_distance_is_symmetric():
    """Direction cannot change the mileage, and the ranker leans on it: the same lane is a
    loaded leg one way and a deadhead the other."""
    there = haversine_miles(*DALLAS, *HOUSTON)
    back = haversine_miles(*HOUSTON, *DALLAS)
    assert there == pytest.approx(back, rel=1e-12)


def test_identical_points_are_zero_miles():
    """A load that starts where the driver already is has a zero-mile first leg. That is a
    real case on this board rather than an edge case, and it must come back as exactly
    zero, not as a floating point residue that becomes a phantom deadhead cost."""
    assert haversine_miles(*DALLAS, *DALLAS) == 0.0


def test_crossing_the_antimeridian_takes_the_short_way():
    """179.5E to 179.5W is one degree apart, not 359. A naive coordinate subtraction would
    report the long way round and price a Pacific lane as unreachable."""
    expected = EARTH_RADIUS_MILES * math.pi / 180
    assert haversine_miles(0.0, 179.5, 0.0, -179.5) == pytest.approx(expected, rel=1e-9)
