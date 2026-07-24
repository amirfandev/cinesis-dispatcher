# load-board-matcher

Turns a driver's phone call into a validated profile, then screens a load board against
that profile before ranking what is left by effective rate per mile.

## What it does

Part A hands a raw call transcript to an LLM and gets back a driver profile: home base,
current position, equipment, weight capacity, rate floor. None of that is trusted on
arrival. It goes through a schema, and a response that fails is handed its own errors and
asked once more. Part B has no model in it at all: every board row is screened against the
driver's real constraints first, and only the survivors are sorted. That order is the whole
point, because the load at the top of the price column is usually one he cannot take. On the
sample board the best-paying load is L09, $2,600 from Dallas to Los Angeles, a 45,000 lb dry
van. The driver pulls a hotshot gooseneck. Rank before you filter and the first line of the
output is a load he has to refuse, along with every figure quoted from it.

## Quickstart

No API key needed for this route. It reads a profile extracted earlier and checked into the
repo, and everything after that is arithmetic.

```bash
git clone https://github.com/amirfandev/load-board-matcher
cd load-board-matcher
pip install -e .
python3 -m src.main --loads data/loads.csv --profile data/profile.json
```

```
Driver: San Antonio, TX home base, runs Hotshot/Gooseneck, cap 16500 lbs, min 2.000/mi, currently Dallas, TX

TOP 3 ELIGIBLE LOADS (by effective rate/mile):
  1. L03  Austin -> Corpus Christi  $1500  erpm=3.098  (legs: 182+172+130=484 mi)
  2. L08  Dallas -> McAllen  $1700  erpm=2.480  (legs: 0+462+223=685 mi)
  3. L02  Houston -> Laredo  $1600  erpm=2.418  (legs: 225+293+144=662 mi)

REJECTED / EXCLUDED:
  L01  [ineligible] erpm=0.969  -> trailer 'Van' not run by driver; weight 42000 over capacity 16500; effective rate 0.969 below minimum 2.000
  L04  [ineligible] erpm=1.419  -> trailer 'Van' not run by driver; weight 38000 over capacity 16500; effective rate 1.419 below minimum 2.000
  L05  [ineligible] erpm=2.514  -> trailer 'Flatbed' not run by driver
  L06  [excluded_incomplete] erpm=n/a  -> missing price
  L07  [excluded_incomplete] erpm=n/a  -> missing destination
  L09  [ineligible] erpm=1.066  -> trailer 'Van' not run by driver; weight 45000 over capacity 16500; effective rate 1.066 below minimum 2.000
```

Every row on the board appears somewhere in that output. A load that quietly vanishes is
indistinguishable from a load that was never posted, so rejections carry the reason and rows
the feed left half filled carry the names of the fields it skipped.

To run the extraction itself, against `data/conversation.txt`:

```bash
pip install -e ".[llm]"
export OPENAI_API_KEY=sk-...
python3 -m src.main --loads data/loads.csv --transcript data/conversation.txt
```

`OPENAI_API_KEY` is the only variable. The `openai` client is an optional extra and its
import sits inside the function that calls it, so the ranking route never loads it.
`ranking.py`, `geo.py` and `models.py` are standard library only. The CLI itself needs
pydantic, because both routes into it put the profile through the same gate.

## The validation gate

Everything downstream of extraction is arithmetic, and arithmetic has no opinion about
whether its inputs are sane. `ranking.py` divides a price by a sum of distances and compares
the result against a floor. Hand it a latitude of 999 and it will not complain; it will
return a confident, wrongly ordered shortlist. So `src/schema.py` is the point where model
output stops being a suggestion and becomes data worth computing on.

Three things happen there. The parsed JSON is validated against `ExtractedProfile`, where
every field is required and the ranges are physical rather than editorial: a latitude
outside [-90, 90] is not a debatable value, it is not a place. Each failure is classified
into a `FailureKind`: `unparseable_json`, `missing_field`, `wrong_type`, `out_of_range`,
`empty_result`. And the failures, with field names and the offending values, go back to the
model in a corrective prompt for exactly one more attempt.

A worked example. Say the first response comes back with a hallucinated longitude and a
capacity the model wrote in shorthand:

```json
{ "current_lon": 190.5, "max_weight_lbs": "16.5k", ... }
```

The gate rejects it and produces two failures:

```
out_of_range   current_lon: Input should be less than or equal to 180 (you sent: 190.5)
wrong_type     max_weight_lbs: Input should be a valid number, unable to parse string as a number (you sent: '16.5k')
```

Both lines are appended to the retry prompt along with the original task and the rejected
response, so the model is told which two fields to fix and keeps the rest. When the second
attempt validates, `extract_profile` returns the profile and keeps the failures for the log
(`extraction succeeded after 2 attempt(s)`). When it does not, the result carries every
failure from both attempts, and the CLI exits 2 with
`extraction failed after 2 attempt(s): out_of_range, wrong_type` on stderr.

You can watch the same gate work without an API key, because a profile file gets identical
treatment. Copy `data/profile.json`, break two fields, and run it:

```
error: broken.json: not a usable driver profile
  home_lat: Input should be less than or equal to 90 (you sent: 999.0)
  max_weight_lbs: Input should be a valid number, unable to parse string as a number (you sent: '16.5k')
```

A file on disk feels more trustworthy than a model response and is not. It is a model
response that somebody has since edited by hand.

Why this beats crashing on the first bad response: LLM output failures are overwhelmingly
formatting, not comprehension. The model read the call correctly and then wrote `"16,500"`
where a number belonged. Telling it so fixes it most of the time, for the price of one extra
call, and the retry is capped at one because past that you are paying to watch the same
failure again.

Why it beats accepting whatever came back: nothing downstream validates anything. A bad
extraction does not surface as an exception somebody notices. It surfaces as a plausible
list of loads in the wrong order, which nobody catches.

The gate reads punctuation and refuses to guess. `"16,500"` and `"$2.00"` are numbers
wearing punctuation, one reading each, so they pass. `"16.5k"`, `"about 16000"` and
`"44000 lbs"` each need a decision about scale or units, and a validator that starts making
those is doing the model's job while the caller believes it is doing arithmetic on a
verified value. Those are refused and fed back, because the model is a better guesser than a
regex and, unlike the regex, it has the transcript in front of it.

## How the ranking works

```
effective rate/mile = price / (deadhead to origin + loaded miles + deadhead home)
```

Three legs, and the driver is paid for one of them. The empty run from wherever the truck is
standing to the pickup, the loaded run he actually invoices, and the empty run home. He
burns diesel and hours on all three, so all three belong in the denominator.

That single change moves answers around. Take L01 off the sample board: Fort Worth to
Oklahoma City, $620 over 188 loaded miles. That is $3.30 a paid mile, well clear of his
$2.00 floor, and any tool ranking on line haul puts it in the shortlist. But he is in Dallas
and lives in San Antonio, so the trip is 31 empty miles up, 188 loaded, and 421 empty back
down. Six hundred and forty miles for $620. He would be working for $0.97 a mile.

The home leg is also why the profile keeps home base and current position as separate
fields. The same load ranks differently depending on where the truck happens to be standing
when the call comes in. L08 gets its first leg free because the driver is already in Dallas.

Eligibility is checked first: trailer type the driver runs, weight inside his capacity,
effective rate above his floor. Rate says how good a load is. Equipment says whether it is a
load at all. Trailer names are compared case-insensitively, since one side is a broker feed
and the other is whatever the extraction heard on a phone call, but that is the only
difference folded away. "Dry Van" and "Van" may well be the same equipment, and deciding
that is a vocabulary judgement the filter has no business making on the driver's behalf.

```mermaid
flowchart LR
  T["conversation.txt"] --> M["LLM"]
  M --> G{"schema gate"}
  G -->|"failures, one retry"| M
  G -->|"validated"| P["DriverProfile"]
  C["loads.csv"] --> L["Load rows"]
  P --> S["screen on trailer, weight, rate floor"]
  L --> S
  S -->|"eligible"| R["rank by effective rate/mile"]
  S -->|"rejected"| X["reason string, one per row"]
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

Eighty-nine cases, under a tenth of a second, no API key. They cover haversine against
published air distances; each `FailureKind` the schema can produce, including the ones that
are easy to get wrong, like an empty trailer list classified as missing rather than out of
range; the retry loop, which is checked by asserting that the second prompt carries the
failed field names and the rejected text back to the model; the ranker's screen order and
its reason strings; and the CLI on both routes, including a failed extraction exiting 2
instead of raising.

The suite runs offline by construction. `extract_profile` takes its completion function as
an argument, so the failure paths are driven with canned responses and no client is ever
built. An autouse fixture strips provider credentials from the environment for every case,
which turns "these run offline" from a claim in a README into something that breaks loudly
the moment somebody adds a real API call. Fixtures build their data inline rather than
reading `data/`, so editing the sample board cannot silently change what a check asserts.

`ruff check .` and `mypy src` are both clean. CI runs all three on 3.11 and 3.12.

## Limitations

Distances are straight-line haversine, not routed highway miles. Routed miles typically run
5 to 15 percent longer, so every leg here is short and every effective rate correspondingly
generous. The bias is systematic and mostly cancels between loads, which is why it rarely
reorders the top of the list, but it does not cancel on short urban lanes: those look better
than they run. Moving to real mileage means swapping one function in `src/geo.py` for a
routing call.

Coordinates are city centroids. A pickup at a warehouse on the far side of the metro is
measured from downtown, which is noise at 400 miles and materially wrong at 30.

Soft preferences are recorded, not enforced. This driver dislikes northbound traffic and
prefers South Texas lanes, and he prefaces all of it with "it just depends on the rate".
That goes in `notes` where a dispatcher can read it, not into the filter. Screening lanes
out would hide loads he would have taken.

Weight capacity is inferred rather than stated. He never says what his rig carries; the only
weight in the call, 44,000 lb, belongs to a load he was offered. The 16,500 lb figure comes
from the equipment he does name, and the reasoning is written into `notes` so it can be
disagreed with. Read 44,000 as his capacity instead and most of the heavy van freight on the
board starts looking bookable.

One retry, not an adaptive loop. Two attempts is where the return stops for the common
failure, which is a formatting mistake the model corrects as soon as it is named. The
failure a retry cannot fix is `missing_field`, and it usually means the fact was never said
on the call. No number of attempts invents it.

Nothing here has a time dimension. Pickup windows, delivery windows and hours of service are
not modelled, so the ranking answers "what pays best per mile" and not "what can he actually
run this week". Related: each load is priced as a round trip, with the deadhead home
measured from the destination every time. A driver taking a second load from where the first
one dropped never drives that leg, so the effective rate is a worst case rather than a
certainty.

## License

MIT. See [LICENSE](LICENSE).
