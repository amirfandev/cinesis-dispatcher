"""The two records the pipeline moves between its stages.

DriverProfile is what the extraction stage produces from a phone call. Load is one row
of the board. Both are plain dataclasses on purpose: the interesting logic lives in
ranking.py, and keeping the data dumb makes it trivial to build either record by hand
in a fixture or a REPL.
"""
from dataclasses import dataclass, field


@dataclass
class DriverProfile:
    """What the driver will and will not haul, in a form the ranker can filter on.

    The driver states almost none of this as a clean field. The extraction stage does
    the interpreting, and records anything it had to infer in `notes` so a human can
    audit the guess instead of trusting it.
    """
    home_base: str
    home_lat: float
    home_lon: float
    current_location: str
    current_lat: float
    current_lon: float
    trailer_types: list[str]     # equipment the driver actually runs
    max_weight_lbs: float        # what the rig can legally carry
    min_rate_per_mile: float     # floor on the effective rate, not the line-haul rate
    notes: list[str] = field(default_factory=list)  # how implied constraints were read


@dataclass
class Load:
    """One row from the load board.

    Every field except the id is optional because real board feeds arrive with holes
    in them: a broker posts a lane before the rate is set, or leaves the destination
    blank. Modelling that as `float | None` forces the ranker to decide what to do
    with a hole rather than crashing on it partway through a run.
    """
    load_id: str
    origin: str | None
    origin_lat: float | None
    origin_lon: float | None
    destination: str | None
    dest_lat: float | None
    dest_lon: float | None
    price: float | None
    weight_lbs: float | None
    trailer_type: str | None
