"""Shared fixtures, and the offline guarantee the suite enforces on itself.

Nothing here reaches the network. The LLM boundary is driven by injecting a completion
callable into `extract_profile`, so no client is ever constructed. The autouse fixture
below strips provider credentials from the environment for the duration of the run, which
turns "these run offline" from a claim in a README into something that breaks loudly the
moment somebody adds a real API call.

Fixtures build their data inline rather than reading `data/`. A fixture that states its own
preconditions can be read top to bottom, and edits to the sample board cannot silently
change what a check is asserting.
"""
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import DriverProfile, Load  # noqa: E402

# City centroids, so the legs in these fixtures are real distances and a reader can check
# one against a map instead of trusting an invented coordinate.
CITIES = {
    "Dallas": (32.7767, -96.7970),
    "Fort Worth": (32.7555, -97.3308),
    "San Antonio": (29.4241, -98.4936),
    "Houston": (29.7604, -95.3698),
    "Austin": (30.2672, -97.7431),
    "Waco": (31.5493, -97.1467),
    "Laredo": (27.5306, -99.4803),
    "Corpus Christi": (27.8006, -97.3964),
    "McAllen": (26.2034, -98.2300),
    "Oklahoma City": (35.4676, -97.5164),
    "Amarillo": (35.2220, -101.8313),
    "Lubbock": (33.5779, -101.8552),
}

# The shape a well behaved model returns. Cases copy this and break exactly one key, so the
# difference between a payload that passes and one that fails is a single line.
VALID_PAYLOAD = {
    "home_base": "San Antonio, TX",
    "home_lat": 29.4241,
    "home_lon": -98.4936,
    "current_location": "Dallas, TX",
    "current_lat": 32.7767,
    "current_lon": -96.7970,
    "trailer_types": ["Hotshot", "Gooseneck"],
    "max_weight_lbs": 16500,
    "min_rate_per_mile": 2.0,
    "notes": ["Capacity inferred from the hotshot gooseneck the driver says he runs."],
}

CREDENTIAL_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "OPENAI_ORGANIZATION",
)


@pytest.fixture(autouse=True)
def _no_provider_credentials(monkeypatch):
    """Remove provider credentials from the environment for every case in the suite.

    If some code path ever starts building a real client, it fails here on a missing key
    instead of quietly billing someone and turning a deterministic run into a flaky one.
    """
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def driver():
    """A hotshot operator: light rig, two trailer types, a $2.00 floor.

    Home base and current position are different cities on purpose. Both coordinate pairs
    feed the distance calculation (the empty run to the pickup, and the empty run home), so
    a fixture that collapsed them would hide half the denominator.
    """
    return DriverProfile(
        home_base="San Antonio, TX",
        home_lat=29.4241,
        home_lon=-98.4936,
        current_location="Dallas, TX",
        current_lat=32.7767,
        current_lon=-96.7970,
        trailer_types=["Hotshot", "Gooseneck"],
        max_weight_lbs=16500,
        min_rate_per_mile=2.0,
        notes=["Capacity is not stated in the call and was inferred from the equipment."],
    )


@pytest.fixture
def make_load():
    """Factory for a board row the `driver` fixture can legally take.

    Defaults are deliberately eligible. Each case overrides exactly the field it is about,
    so the reason a row gets rejected is visible in the call rather than buried in a table.
    """
    def _make(load_id, origin="Dallas", destination="McAllen", price=1700.0,
              weight_lbs=12600.0, trailer_type="Hotshot", **overrides):
        origin_lat, origin_lon = CITIES[origin] if origin else (None, None)
        dest_lat, dest_lon = CITIES[destination] if destination else (None, None)
        fields = {
            "load_id": load_id,
            "origin": origin,
            "origin_lat": origin_lat,
            "origin_lon": origin_lon,
            "destination": destination,
            "dest_lat": dest_lat,
            "dest_lon": dest_lon,
            "price": price,
            "weight_lbs": weight_lbs,
            "trailer_type": trailer_type,
        }
        fields.update(overrides)
        return Load(**fields)

    return _make


class Payloads:
    """Builds model payloads by mutating one field of a known-good profile."""

    def __init__(self, base):
        self.base = base

    def valid(self):
        return dict(self.base)

    def having(self, **overrides):
        """The good payload with fields replaced or added."""
        return {**self.base, **overrides}

    def without(self, *keys):
        """The good payload with keys removed, for the missing-field cases."""
        return {k: v for k, v in self.base.items() if k not in keys}

    def json(self, **overrides):
        """Serialised, which is what a completion function actually returns."""
        return json.dumps(self.having(**overrides))

    def json_without(self, *keys):
        return json.dumps(self.without(*keys))


@pytest.fixture
def payloads():
    return Payloads(VALID_PAYLOAD)


class ScriptedModel:
    """Stand-in for the LLM that replays a fixed list of responses.

    Recording the prompts is the part that earns its keep. The retry prompt is composed by
    extraction.py, not by this stub, so asserting on `prompts[1]` says something about the
    code under inspection: that the corrective prompt carried the field names and the
    rejected text back to the model. Asserting on the returned payload alone would only
    show a stub returning what it was handed, which proves nothing about anything.

    Being called more often than the script allows raises rather than repeating the last
    response, so a runaway retry loop surfaces as a failure instead of a pass.
    """

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError(
                f"completion function called {len(self.prompts)} times, "
                f"but the script only allows {len(self.prompts) - 1}")
        return self.responses.pop(0)

    @property
    def call_count(self):
        return len(self.prompts)


@pytest.fixture
def scripted():
    """The ScriptedModel class itself: `scripted(bad_response, good_response)`."""
    return ScriptedModel
