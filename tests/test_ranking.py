"""Eligibility filtering and effective-rate ranking.

The first check in this file is the one that matters most in the repo. Everything else
here supports it: the individual filters, the reason strings that make a rejection
explainable, and the separate handling of rows the feed did not fill in.
"""
import pytest

from src.models import DriverProfile
from src.ranking import effective_rate_per_mile, evaluate, trip_legs


def ids_of(rows):
    return [row["load"].load_id for row in rows]


def row_for(rows, load_id):
    return next(row for row in rows if row["load"].load_id == load_id)


def test_the_highest_paying_load_is_filtered_out_before_ranking(driver, make_load):
    """Filter first, then rank. This is the invariant the whole module exists to hold.

    The board below is built so the best number and the best load are different loads.
    L-VAN pays $5,000 against $1,700 for the nearest competitor and, because Fort Worth is
    30 miles from where the driver is sitting, it also posts the best effective rate on the
    board by a factor of two. It is a dry van at 42,000 lb, and the driver runs a hotshot
    gooseneck rated at 16,500 lb, so he cannot physically take it.

    Rank first and the top line of the output is a load the driver has to refuse. Every
    figure quoted from it, the rate, the revenue, the comparison against the rest, is then
    wrong. Filtering first is what makes the top of the list bookable.
    """
    loads = [
        make_load("L-VAN", origin="Fort Worth", destination="Oklahoma City",
                  price=5000.0, weight_lbs=42000.0, trailer_type="Van"),
        make_load("L-GOOSE", origin="Austin", destination="Corpus Christi",
                  price=1500.0, weight_lbs=14200.0, trailer_type="Gooseneck"),
        make_load("L-HOT", origin="Dallas", destination="McAllen",
                  price=1700.0, weight_lbs=12600.0, trailer_type="Hotshot"),
        make_load("L-LAREDO", origin="Houston", destination="Laredo",
                  price=1600.0, weight_lbs=11500.0, trailer_type="Hotshot"),
    ]

    rows, eligible = evaluate(loads, driver)
    van_row = row_for(rows, "L-VAN")

    # Preconditions, asserted rather than assumed. If the rejected load did not top both
    # the price column and the rate column, the main assertion below could pass for a
    # reason that has nothing to do with filter ordering.
    assert van_row["load"].price == max(load.price for load in loads)
    assert van_row["erpm"] > max(row["erpm"] for row in eligible)

    assert "L-VAN" not in ids_of(eligible)
    assert ids_of(eligible) == ["L-GOOSE", "L-HOT", "L-LAREDO"]

    assert van_row["status"] == "ineligible"
    assert "Van" in van_row["reason"]
    assert "42000" in van_row["reason"]


def test_ranked_output_is_sorted_by_effective_rate_descending(driver, make_load):
    loads = [
        make_load("L-LAREDO", origin="Houston", destination="Laredo", price=1600.0),
        make_load("L-GOOSE", origin="Austin", destination="Corpus Christi",
                  price=1500.0, trailer_type="Gooseneck"),
        make_load("L-HOT", origin="Dallas", destination="McAllen", price=1700.0),
    ]

    _, eligible = evaluate(loads, driver)

    rates = [row["erpm"] for row in eligible]
    assert rates == sorted(rates, reverse=True)
    assert all(row["status"] == "eligible" for row in eligible)


def test_every_load_is_accounted_for_in_the_full_row_list(driver, make_load):
    """Nothing is dropped silently. A row that vanishes from the output is
    indistinguishable from a row that was never posted, and a dispatcher cannot tell a
    quiet day from a broken feed if the pipeline is allowed to delete evidence."""
    loads = [
        make_load("L-OK"),
        make_load("L-HEAVY", weight_lbs=44000.0),
        make_load("L-BROKEN", price=None),
        make_load("L-FLAT", trailer_type="Flatbed"),
    ]

    rows, eligible = evaluate(loads, driver)

    assert len(rows) == len(loads)
    assert ids_of(rows) == ["L-OK", "L-HEAVY", "L-BROKEN", "L-FLAT"]
    assert all(row["reason"] is not None for row in rows)
    assert set(ids_of(eligible)).issubset(set(ids_of(rows)))


def test_load_over_capacity_is_rejected_and_says_so(driver, make_load):
    """22,000 lb against a 16,500 lb rig. The lane, the trailer and the rate are all fine,
    so weight is the only reason in the string. Isolating it that way means the check
    fails if the weight filter stops firing, not merely if some filter fires."""
    load = make_load("L-HEAVY", origin="Dallas", destination="Houston",
                     price=1400.0, weight_lbs=22000.0, trailer_type="Hotshot")

    rows, eligible = evaluate([load], driver)
    row = rows[0]

    assert row["status"] == "ineligible"
    assert eligible == []
    assert row["reason"] == "weight 22000 over capacity 16500"


def test_load_at_exactly_the_weight_limit_is_accepted(driver, make_load):
    """The capacity check is `>`, not `>=`. A trailer rated for 16,500 lb can carry 16,500
    lb, and a boundary that rejects it costs the driver a legal load."""
    load = make_load("L-EXACT", weight_lbs=16500.0)

    rows, eligible = evaluate([load], driver)

    assert rows[0]["status"] == "eligible"
    assert ids_of(eligible) == ["L-EXACT"]


def test_wrong_trailer_type_is_rejected_even_at_a_good_rate(driver, make_load):
    """A flatbed paying 2.70 effective, comfortably over the driver's floor, and still not
    bookable. Rate says how good a load is. Equipment says whether it is a load at all."""
    load = make_load("L-FLAT", origin="Waco", destination="San Antonio",
                     price=640.0, weight_lbs=9800.0, trailer_type="Flatbed")

    rows, eligible = evaluate([load], driver)
    row = rows[0]

    assert row["erpm"] > driver.min_rate_per_mile
    assert row["status"] == "ineligible"
    assert eligible == []
    assert row["reason"] == "trailer 'Flatbed' not run by driver"


def test_rate_floor_is_applied_to_the_effective_rate_not_the_loaded_miles(driver, make_load):
    """The rate filter runs on all three legs, and that changes the answer here.

    Amarillo to Lubbock is 114 loaded miles for $500, a line-haul rate of $4.40 per mile,
    which is more than double the driver's $2.00 floor and would sail through any check
    based on the paid leg alone. But the driver is in Dallas and his home base is San
    Antonio, so he burns 334 empty miles getting to the pickup and another 349 getting
    home. Across 796 total miles the load actually pays $0.63 per mile, and taking it
    would cost him money.
    """
    load = make_load("L-TRAP", origin="Amarillo", destination="Lubbock",
                     price=500.0, weight_lbs=9000.0, trailer_type="Hotshot")

    rows, eligible = evaluate([load], driver)
    row = rows[0]
    deadhead_out, loaded, deadhead_home = trip_legs(load, driver)

    line_haul_rate = load.price / loaded
    assert line_haul_rate == pytest.approx(4.40, abs=0.05)
    assert line_haul_rate > driver.min_rate_per_mile

    assert row["erpm"] == pytest.approx(0.628, abs=0.005)
    assert row["erpm"] < driver.min_rate_per_mile
    assert deadhead_out + deadhead_home > loaded * 5

    assert row["status"] == "ineligible"
    assert eligible == []
    assert row["reason"] == "effective rate 0.628 below minimum 2.000"


def test_effective_rate_matches_the_sum_of_the_three_legs(driver, make_load):
    """Price over the whole trip, not over the paid leg. Stated as arithmetic so the
    denominator cannot quietly lose a leg during a refactor."""
    load = make_load("L-GOOSE", origin="Austin", destination="Corpus Christi",
                     price=1500.0, trailer_type="Gooseneck")

    erpm, (deadhead_out, loaded, deadhead_home, total) = effective_rate_per_mile(load, driver)

    assert total == pytest.approx(deadhead_out + loaded + deadhead_home)
    assert erpm == pytest.approx(load.price / total)
    assert erpm == pytest.approx(3.098, abs=0.005)


def test_a_load_starting_where_the_driver_is_gets_its_first_leg_free(driver, make_load):
    """The driver is in Dallas, so a Dallas pickup costs zero deadhead miles. This is why
    the profile carries current position separately from home base: the same load ranks
    differently depending on where the truck is standing when the call comes in."""
    from_here = make_load("L-HERE", origin="Dallas", destination="McAllen", price=1700.0)
    from_away = make_load("L-AWAY", origin="Amarillo", destination="McAllen", price=1700.0)

    here_out, _, _ = trip_legs(from_here, driver)
    away_out, _, _ = trip_legs(from_away, driver)

    assert here_out == 0.0
    assert away_out > 300.0

    rows, eligible = evaluate([from_away, from_here], driver)

    # Same money, same delivery city, same trailer. The 334 empty miles to the pickup are
    # the entire difference, and they are enough to push the second one under the floor.
    assert row_for(rows, "L-HERE")["erpm"] > row_for(rows, "L-AWAY")["erpm"]
    assert ids_of(eligible) == ["L-HERE"]
    assert "below minimum" in row_for(rows, "L-AWAY")["reason"]


def test_all_failing_filters_are_reported_not_just_the_first(driver, make_load):
    """A load can be wrong in several ways at once, and the reason string names all of
    them. Short-circuiting on the first failure produces a dispatcher who fixes the
    trailer type, re-runs, and discovers the weight problem on the second pass."""
    load = make_load("L-AWFUL", origin="Amarillo", destination="Lubbock",
                     price=200.0, weight_lbs=42000.0, trailer_type="Van")

    rows, _ = evaluate([load], driver)
    reason = rows[0]["reason"]

    assert reason.count(";") == 2
    assert "trailer 'Van' not run by driver" in reason
    assert "over capacity" in reason
    assert "below minimum" in reason


def test_incomplete_rows_are_excluded_with_the_missing_fields_named(driver, make_load):
    """A hole in the feed is not the same as a bad load, and the status keeps them apart.

    'ineligible' means the load is real and wrong for this driver. 'excluded_incomplete'
    means nobody can judge it, because the broker posted a lane with no rate on it. Collapse
    the two and a broken feed reads as a slow day.
    """
    loads = [
        make_load("L-NO-PRICE", price=None),
        make_load("L-NO-DEST", destination=None),
        make_load("L-NO-WEIGHT", weight_lbs=None),
        make_load("L-NO-TRAILER", trailer_type=None),
        make_load("L-NOTHING", price=None, destination=None),
        make_load("L-FINE"),
    ]

    rows, eligible = evaluate(loads, driver)

    statuses = {row["load"].load_id: row["status"] for row in rows}
    reasons = {row["load"].load_id: row["reason"] for row in rows}

    assert statuses["L-NO-PRICE"] == "excluded_incomplete"
    assert statuses["L-NO-DEST"] == "excluded_incomplete"
    assert statuses["L-NO-WEIGHT"] == "excluded_incomplete"
    assert statuses["L-NO-TRAILER"] == "excluded_incomplete"
    assert statuses["L-NOTHING"] == "excluded_incomplete"
    assert statuses["L-FINE"] == "eligible"

    assert reasons["L-NO-PRICE"] == "missing price"
    assert reasons["L-NO-DEST"] == "missing destination"
    assert reasons["L-NO-WEIGHT"] == "missing weight"
    assert reasons["L-NO-TRAILER"] == "missing trailer_type"
    assert reasons["L-NOTHING"] == "missing price, destination"

    # The good row still ranks. One broken feed entry must not take the run down with it.
    assert ids_of(eligible) == ["L-FINE"]


def test_a_row_with_no_pickup_coordinates_says_origin_in_the_reason(driver, make_load):
    """The completeness check and the reason string are driven by one map so they cannot
    disagree. When they were two lists, origin was in the first and not the second, and a
    row whose only hole was the pickup coordinates came back excluded with the reason
    'missing ' and nothing after it. That is the single case where the dispatcher cannot
    tell what the feed dropped, which is the whole reason the status exists."""
    loads = [
        make_load("L-NO-ORIGIN", origin=None),
        make_load("L-HALF-ORIGIN", origin_lon=None),
        make_load("L-HALF-DEST", dest_lon=None),
    ]

    reasons = {row["load"].load_id: row["reason"] for row in evaluate(loads, driver)[0]}

    assert reasons["L-NO-ORIGIN"] == "missing origin"
    assert reasons["L-HALF-ORIGIN"] == "missing origin"
    assert reasons["L-HALF-DEST"] == "missing destination"


def test_measuring_a_row_the_screen_would_have_excluded_names_the_load(driver, make_load):
    """`evaluate` never reaches this, and a caller reaching for `trip_legs` directly can.
    Without the guard the first thing that notices is math.radians, which raises a
    TypeError naming neither the load nor the field it was missing."""
    with pytest.raises(ValueError) as error:
        trip_legs(make_load("L-NO-ORIGIN", origin=None), driver)

    assert "L-NO-ORIGIN" in str(error.value)
    assert "origin_lat" in str(error.value)


def test_trailer_names_are_matched_without_regard_to_case(driver, make_load):
    """The board and the profile are written by different parties. A broker feed posts
    'Hotshot' and an extraction reading a phone call is as likely to return 'hotshot',
    and an exact-equality filter answers that by rejecting the entire board and blaming
    the broker for every row of it."""
    lowercase_board = [
        make_load("L-HOT", trailer_type="hotshot"),
        make_load("L-GOOSE", origin="Austin", destination="Corpus Christi",
                  price=1500.0, trailer_type=" GOOSENECK "),
        make_load("L-FLAT", trailer_type="flatbed"),
    ]

    rows, eligible = evaluate(lowercase_board, driver)

    assert set(ids_of(eligible)) == {"L-HOT", "L-GOOSE"}
    assert row_for(rows, "L-FLAT")["reason"] == "trailer 'flatbed' not run by driver"


def test_incomplete_rows_carry_no_rate_rather_than_a_zero(driver, make_load):
    """None, not 0.0. A zero would print as a real rate and sort against real rates."""
    rows, _ = evaluate([make_load("L-NO-PRICE", price=None)], driver)

    assert rows[0]["erpm"] is None


def test_a_board_of_only_incomplete_rows_returns_nothing_without_raising(driver, make_load):
    """The degenerate feed. Zero eligible loads is a legitimate answer, and every row is
    still returned with the reason it could not be judged."""
    loads = [make_load(f"L-{i}", price=None) for i in range(5)]

    rows, eligible = evaluate(loads, driver)

    assert eligible == []
    assert len(rows) == 5
    assert all(row["status"] == "excluded_incomplete" for row in rows)


def test_a_zero_mile_trip_is_reported_rather_than_dividing_by_zero(make_load):
    """A board row that repeats the driver's own coordinates gives three zero-length legs.
    Dividing there raises, and there is no honest rate to report for a trip that does not
    move, so the load is rejected with that stated as the reason."""
    stationary = DriverProfile(
        home_base="Dallas, TX",
        home_lat=32.7767,
        home_lon=-96.7970,
        current_location="Dallas, TX",
        current_lat=32.7767,
        current_lon=-96.7970,
        trailer_types=["Hotshot"],
        max_weight_lbs=16500.0,
        min_rate_per_mile=2.0,
    )
    load = make_load("L-NOWHERE", origin="Dallas", destination="Dallas", price=900.0)

    rows, eligible = evaluate([load], stationary)

    assert rows[0]["erpm"] is None
    assert rows[0]["status"] == "ineligible"
    assert rows[0]["reason"] == "zero total distance"
    assert eligible == []


def test_an_empty_board_returns_two_empty_lists(driver):
    assert evaluate([], driver) == ([], [])
