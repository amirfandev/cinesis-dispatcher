"""CSV in, ranked shortlist out, with the runner wired up the way a user runs it.

The unit-level cases elsewhere build `Load` objects directly, which is the right way to
pin down filtering logic but says nothing about the reader that produces them. Real board
feeds arrive as CSV with empty cells, and the difference between an empty cell becoming
`None` and becoming `0.0` is the difference between an excluded row and a free load
sorting to the top of the list.

Both routes into the runner are covered here. They meet at the same handover,
`DriverProfile(**profile.model_dump())` on a payload the gate has passed. The file route
goes through that gate too, because a profile on disk is a model response that somebody
has since typed over.
"""
import json

import pytest

from src.main import InputError, load_loads, load_profile, main
from src.ranking import evaluate
from src.schema import ExtractionFailure, ExtractionResult, FailureKind, validate_payload

HEADER = ("load_id,origin,origin_lat,origin_lon,destination,dest_lat,dest_lon,"
          "price,weight_lbs,trailer_type")

# L01 pays the most and is the wrong trailer. L04 has no rate yet, L05 has no destination.
BOARD_CSV = HEADER + """
L01,Fort Worth,32.7555,-97.3308,Oklahoma City,35.4676,-97.5164,5000,42000,Van
L02,Austin,30.2672,-97.7431,Corpus Christi,27.8006,-97.3964,1500,14200,Gooseneck
L03,Dallas,32.7767,-96.7970,McAllen,26.2034,-98.2300,1700,12600,Hotshot
L04,Shreveport,32.5252,-93.7502,Atlanta,33.7490,-84.3880,,46500,Van
L05,Tulsa,36.1540,-95.9928,,,,1100,13400,Hotshot
"""

PROFILE_JSON = {
    "home_base": "San Antonio, TX",
    "home_lat": 29.4241,
    "home_lon": -98.4936,
    "current_location": "Dallas, TX",
    "current_lat": 32.7767,
    "current_lon": -96.7970,
    "trailer_types": ["Hotshot", "Gooseneck"],
    "max_weight_lbs": 16500,
    "min_rate_per_mile": 2.0,
    "notes": [],
}


@pytest.fixture
def board(tmp_path):
    path = tmp_path / "loads.csv"
    path.write_text(BOARD_CSV)
    return path


@pytest.fixture
def profile_file(tmp_path):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(PROFILE_JSON))
    return path


@pytest.fixture
def transcript_file(tmp_path):
    """Contents are irrelevant: every case that uses it stubs the extraction out."""
    path = tmp_path / "call.txt"
    path.write_text("Driver: sitting in Dallas, based out of San Antonio, running hotshot.")
    return path


def stub_extraction(monkeypatch, result):
    """Replace the LLM call with one that returns `result` whatever the transcript says."""
    monkeypatch.setattr("src.extraction.extract_profile",
                        lambda transcript, *args, **kwargs: result)


def run_cli(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["load-board-matcher", *argv])
    main()


def test_blank_cells_become_none_rather_than_zero(board):
    """A rate that is not set yet is not a rate of zero. Defaulting to 0.0 would give the
    row a perfect effective rate on a free load and float it to the top of the shortlist,
    which is the worst possible failure mode for a missing value."""
    loads = {load.load_id: load for load in load_loads(str(board))}

    assert loads["L04"].price is None
    assert loads["L05"].destination is None
    assert loads["L05"].dest_lat is None
    assert loads["L05"].dest_lon is None


def test_populated_cells_are_parsed_as_numbers(board):
    loads = {load.load_id: load for load in load_loads(str(board))}

    assert loads["L03"].price == 1700.0
    assert loads["L03"].weight_lbs == 12600.0
    assert loads["L03"].origin_lat == pytest.approx(32.7767)


def test_a_profile_file_round_trips_into_the_domain_object(profile_file):
    driver = load_profile(str(profile_file))

    assert driver.home_base == "San Antonio, TX"
    assert driver.trailer_types == ["Hotshot", "Gooseneck"]
    assert driver.max_weight_lbs == 16500


def test_a_feed_with_holes_still_produces_a_ranking(board, profile_file):
    """The end-to-end shape of the answer: the highest-priced row is filtered out, the
    incomplete rows are reported rather than dropped, and what remains is ranked."""
    loads = load_loads(str(board))
    driver = load_profile(str(profile_file))

    rows, eligible = evaluate(loads, driver)
    status = {row["load"].load_id: row["status"] for row in rows}

    assert [row["load"].load_id for row in eligible] == ["L02", "L03"]
    assert status["L01"] == "ineligible"
    assert status["L04"] == "excluded_incomplete"
    assert status["L05"] == "excluded_incomplete"
    assert len(rows) == 5


def test_the_runner_prints_a_shortlist_and_the_reasons_for_every_rejection(
        board, profile_file, monkeypatch, capsys):
    """A smoke run of the command line path, using the flags a reader would type.

    The output is the product here. Everything upstream can be correct and the tool is
    still useless if the shortlist does not print, so the formatting gets checked rather
    than assumed. The rejection block matters just as much: a dispatcher who cannot see
    why a lane is missing has no way to argue with the answer.
    """
    run_cli(monkeypatch, "--loads", str(board), "--profile", str(profile_file))
    printed = capsys.readouterr().out

    assert "TOP 3 ELIGIBLE LOADS" in printed
    assert "1. L02" in printed
    assert "2. L03" in printed
    assert "L01" not in printed.split("REJECTED / EXCLUDED:")[0]

    rejected = printed.split("REJECTED / EXCLUDED:")[1]
    assert "L01  [ineligible]" in rejected
    assert "not run by driver" in rejected
    assert "L04  [excluded_incomplete] erpm=n/a  -> missing price" in rejected
    assert "L05  [excluded_incomplete] erpm=n/a  -> missing destination" in rejected


def test_the_runner_requires_a_profile_or_a_transcript(board, monkeypatch):
    """Neither flag is a usage error, not a silent empty run."""
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "--loads", str(board))


def test_the_transcript_route_ranks_the_board_from_an_extracted_profile(
        board, transcript_file, monkeypatch, capsys):
    """Part A joined to Part B, with the model stubbed out.

    The handover is `DriverProfile(**result.profile.model_dump())` on a validated payload.
    Pass the ExtractionResult itself and the constructor raises a TypeError, after the
    completion has already been paid for, on the one path a user reaches with an API key.
    No other case in the suite runs the CLI's transcript branch.
    """
    profile, _ = validate_payload(PROFILE_JSON, attempt=1)
    stub_extraction(monkeypatch, ExtractionResult(profile=profile, attempts=1))

    run_cli(monkeypatch, "--loads", str(board), "--transcript", str(transcript_file))
    printed = capsys.readouterr().out

    assert "San Antonio, TX home base" in printed
    assert "1. L02" in printed
    assert "2. L03" in printed


def test_a_failed_extraction_reports_the_failure_kinds_instead_of_crashing(
        board, transcript_file, monkeypatch, capsys):
    """The taxonomy is only worth building if it reaches the person running the tool.

    extract_profile returns failure rather than raising it, so the runner has to turn it
    into an exit. What goes to stderr is the field, the message and the kind, because
    `missing_field` means the fact was probably never said on the call while
    `unparseable_json` means the request needs changing.
    """
    stub_extraction(monkeypatch, ExtractionResult(
        profile=None,
        failures=[ExtractionFailure(
            kind=FailureKind.MISSING_FIELD,
            field="max_weight_lbs",
            message="Field required",
            attempt=1)],
        attempts=2))

    with pytest.raises(SystemExit) as exit_info:
        run_cli(monkeypatch, "--loads", str(board), "--transcript", str(transcript_file))

    assert exit_info.value.code == 2
    printed = capsys.readouterr()
    assert "max_weight_lbs" in printed.err
    assert "missing_field" in printed.err
    assert "TOP 3" not in printed.out


def test_a_profile_file_goes_through_the_same_gate_as_model_output(tmp_path):
    """A latitude of 999 is the failure the gate exists for, and it is silent without one.

    Nothing downstream objects: haversine returns a number for an impossible coordinate,
    every load then misses the rate floor, and the run prints an empty shortlist that reads
    exactly like a slow day on the board. The file route is the documented default, so
    leaving it ungated would put the busiest path into the arithmetic outside the check.
    """
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({**PROFILE_JSON, "home_lat": 999.0}))

    with pytest.raises(InputError) as error:
        load_profile(str(path))

    assert "home_lat" in str(error.value)


def test_a_profile_field_of_the_wrong_type_is_refused_at_the_boundary(tmp_path):
    """A capacity of "heavy" reaches a float comparison in the ranker and raises a
    TypeError from three frames down, naming a line that has nothing to do with the
    mistake."""
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({**PROFILE_JSON, "max_weight_lbs": "heavy"}))

    with pytest.raises(InputError) as error:
        load_profile(str(path))

    assert "max_weight_lbs" in str(error.value)


def test_punctuation_around_a_number_is_read_rather_than_refused(tmp_path):
    """Board exports quote their prices and keep the separator. "$1,700" has exactly one
    reading, so taking it costs no interpretation and refusing it costs a whole run."""
    path = tmp_path / "loads.csv"
    path.write_text(HEADER + "\nL01,Dallas,32.7767,-96.7970,McAllen,26.2034,-98.2300,"
                             '"$1,700","12,600",Hotshot\n')

    load = load_loads(str(path))[0]

    assert load.price == 1700.0
    assert load.weight_lbs == 12600.0


def test_an_unreadable_cell_names_the_row_and_the_column(tmp_path):
    """A price cell reading "TBD" is not a rate the broker has not set yet, it is prose in
    a numeric column. Reading it as absent would file the row as an unposted rate and hide
    an exporter that is writing junk. Stopping is fine; stopping without saying which row
    and which column is not."""
    path = tmp_path / "loads.csv"
    path.write_text(HEADER + "\nL42,Dallas,32.7767,-96.7970,McAllen,26.2034,-98.2300,"
                             "TBD,12600,Hotshot\n")

    with pytest.raises(InputError) as error:
        load_loads(str(path))

    assert "L42" in str(error.value)
    assert "price" in str(error.value)
    assert "TBD" in str(error.value)


@pytest.mark.parametrize("cell", ["nan", "NaN", "inf", "-inf", "Infinity", "1e400"])
def test_a_non_finite_numeric_cell_stops_the_run(tmp_path, cell):
    """`float()` accepts every one of these, and there is no schema on this side of the
    pipeline to catch what gets through. A NaN price clears the rate floor and a NaN weight
    clears the capacity check, because every comparison against NaN is False. Then the row
    sorts on a key with no order and the shortlist stops being a function of the board."""
    path = tmp_path / "loads.csv"
    path.write_text(HEADER + f"\nL42,Dallas,32.7767,-96.7970,McAllen,26.2034,-98.2300,"
                             f"{cell},12600,Hotshot\n")

    with pytest.raises(InputError) as error:
        load_loads(str(path))

    assert "L42" in str(error.value)
    assert "price" in str(error.value)


def test_a_non_finite_weight_cannot_clear_the_capacity_screen(tmp_path, profile_file):
    """The consequence, stated as its own case. Without the guard this row is eligible on a
    16,500 lb profile and sorts wherever it happened to sit in the file."""
    path = tmp_path / "loads.csv"
    path.write_text(HEADER + "\nL43,Dallas,32.7767,-96.7970,McAllen,26.2034,-98.2300,"
                             "1700,nan,Hotshot\n")

    with pytest.raises(InputError) as error:
        load_loads(str(path))

    assert "weight_lbs" in str(error.value)


def test_a_board_with_no_load_id_column_is_refused(tmp_path):
    """Every rejection this pipeline reports is addressed by id. Without the column the
    output is a list of complaints about rows nobody can look up."""
    path = tmp_path / "loads.csv"
    path.write_text("origin,price,weight_lbs,trailer_type\nDallas,1700,12600,Hotshot\n")

    with pytest.raises(InputError) as error:
        load_loads(str(path))

    assert "load_id" in str(error.value)
