# Cinesis Good-Fit Test — AI Dispatcher (extraction + rank/match)

A two-part solution that mirrors what an AI dispatcher does: read a messy driver phone
call, extract what the driver actually wants, then pick the best loads for them from the
board.

- **Part A (extraction):** an LLM reads the raw transcript and returns a structured driver
  profile. Constraints are scattered through plain speech; implied ones are interpreted and
  noted. See `src/extraction.py`.
- **Part B (rank & match):** filter the board by the driver's real constraints, then rank
  the eligible loads by effective rate per mile. See `src/ranking.py`.

```
effective rate/mile = price / (deadhead_to_origin + loaded_miles + deadhead_home)
```

All three legs use straight-line haversine distance from the provided lat/long
(`src/geo.py`). Filter happens **before** ranking: a load is eligible only if its trailer
type is one the driver runs, its weight is within capacity, and its effective rate meets
the driver's minimum. The single highest-paying load is usually *not* eligible.

## Run it
```bash
# Deterministic ranking with a pre-extracted profile (no API key needed):
python3 -m src.main --loads data/loads.csv --profile data/profile.json

# Full pipeline including LLM extraction from the transcript (needs OPENAI_API_KEY):
pip install -r requirements.txt
export OPENAI_API_KEY=...
python3 -m src.main --loads data/loads.csv --transcript data/conversation.txt
```

## Result on the provided data
```
TOP 3 ELIGIBLE (by effective rate/mile)
  1. L03  Austin -> Corpus Christi      3.098
  2. L08  Dallas -> McAllen             2.480
  3. L02  Houston -> Laredo             2.418
```

## Key decisions
- **Profile:** home base San Antonio (driver is "based out of San Antonio," currently in
  Dallas, so Dallas is the deadhead origin); equipment Hotshot/Gooseneck ("I run a hotshot
  gooseneck trailer"); minimum $2.00/mile ("above $2 per mile"), applied to the effective
  rate.
- **Weight capacity (~16,500 lb) is interpreted, not stated.** The driver runs a hotshot
  gooseneck, a light rig far below a full truckload. The 44,000 lb figure in the call was a
  *load offered to him*, not his truck's limit. Reading 44,000 as his capacity is the trap.
- **Incomplete rows are excluded, never crashed.** L06 (missing price) and L07 (missing
  destination) are dropped and reported.
- **Robustness:** the heavy van loads fail the trailer-type filter regardless of the exact
  weight number, so the top-3 is stable under reasonable capacity interpretations.

## Layout
```
src/extraction.py   LLM extraction of the driver profile (Part A)
src/ranking.py      eligibility filter + effective-rate ranking (Part B)
src/geo.py          haversine distance
src/models.py       DriverProfile, Load
src/main.py         end-to-end runner
data/               the transcript, the load board, and the extracted profile
```
