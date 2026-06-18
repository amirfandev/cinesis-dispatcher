"""Data models for the Cinesis good-fit test."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DriverProfile:
    """Structured profile extracted from the raw driver call transcript (Part A)."""
    home_base: str
    home_lat: float
    home_lon: float
    current_location: str
    current_lat: float
    current_lon: float
    trailer_types: list          # equipment the driver actually runs
    max_weight_lbs: float        # the driver's weight capacity
    min_rate_per_mile: float     # stated minimum effective rate/mile
    notes: list = field(default_factory=list)  # interpretations of implied constraints


@dataclass
class Load:
    """One row from the load board (Part B). Some fields can be missing (messy data)."""
    load_id: str
    origin: str
    origin_lat: Optional[float]
    origin_lon: Optional[float]
    destination: Optional[str]
    dest_lat: Optional[float]
    dest_lon: Optional[float]
    price: Optional[float]
    weight_lbs: Optional[float]
    trailer_type: Optional[str]
