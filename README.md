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

[`docs/DESIGN.md`](docs/DESIGN.md) is the decision record for the rest of it: at each fork,
what was chosen, what was rejected, and the counter-argument where there is a real one.

## Quickstart

No API key needed for this route. It reads a profile prepared earlier and checked into the
repo, and everything after that is arithmetic. That file is hand-written: it is the profile
a dispatcher would build from `data/conversation.txt`, and the golden set uses it as the
expected answer for case 01. Nothing in this repository has been run against a live model.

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

## Evaluation

`evals/` holds a golden set of eight driver calls, the profile each one supports, and a
harness that runs them through `extract_profile` and scores what comes back. Each case is
built around one specific way the extraction goes wrong.

| # | Case | Failure mode it pins down | Expected |
| --- | --- | --- | --- |
| 01 | `01_south_texas_hotshot` | The only weight on the call belongs to a load he was offered, not to his truck. | profile |
| 02 | `02_dry_van_capacity_unstated` | Capacity is never spoken. The only route to it is the 53 ft van he names, and the pallet count is floor space rather than weight. | profile |
| 03 | `03_load_weights_not_capacity` | Two load weights on one call, 41,000 lb and 12,500 lb, and neither of them is his rig. | profile |
| 04 | `04_rate_quoted_per_run` | The floor is quoted per run, $1,600, and becomes a per-mile number only because he then describes the lane. | profile |
| 05 | `05_home_base_corrected` | Two home bases, the first retracted a minute later, and home base is the endpoint of the leg home. | profile |
| 06 | `06_transcription_noise` | Raw ASR: a misheard city corrected in the next line, a cut-off clause, every number spelled as words. | profile |
| 07 | `07_refused_trailer_type` | Three trailers named, two of them his. The third is refused twice. | profile |
| 08 | `08_sparse_call` | The call ends before equipment, capacity or rate come up, with a factoring fee sitting where a rate would look right. | failure (`missing_field`) |

Seven cases expect a profile. The eighth expects a refusal: `missing_field` on
`trailer_types`, `max_weight_lbs` and `min_rate_per_mile`, the three fields nothing in that
transcript supports. A set where every case is meant to succeed rewards a model that always
answers, and always answering is the expensive failure. `evals/golden/README.md` carries the
full record for each case, including what a plain extraction produces instead and what that
costs downstream.

**The transcripts are synthetic.** Every one was written for this repository to pin down a
particular misread. They are not recordings and no driver named in them exists; the names,
the lanes and the rates are invented. They are written to sound like real calls, because a
golden set made of tidy sentences measures nothing, but no figure in them is evidence about
the freight market.

The tests and the evals answer different questions. The tests check that the code does what
it says: that a longitude of 190 comes back classified `out_of_range`, that the retry prompt
carries the failed field names, that a row with no price is excluded rather than dropped. The
evals check whether the extraction is actually right on transcripts nobody wrote the code
against, which is a question no assertion about the code can reach.

```bash
make eval-dry                                # list the cases and the call budget, no key
make eval                                    # run the golden set and score it (needs a key)
make eval-baseline                           # the same run with no corrective retry
make rescore RUN=evals/results/gated.json    # score a finished run again, no key
```

Each of those wraps one `python -m evals.run` invocation, and the module takes `--case`,
`--limit`, `--model`, `--max-attempts` and `--fail-under` for anything the shortcuts do not
cover.

Scoring is deterministic. Text fields compare after folding case and whitespace, and nothing
else. Coordinates score on haversine distance against a 25 mile tolerance, wider than the
disagreement between centroid sources and narrower than the 31 miles from Dallas to Fort
Worth. Numbers get a relative band per field. Notes are scored on presence, not content,
because whether a note explains an inference well is a matter of taste and whether the
dispatcher can see a number was inferred at all is not. Every threshold and the argument for
it is in the `evals/scorer.py` docstring, including where each one is weaker than it looks.

A run stores every raw model response verbatim, next to the case that produced it, and
`--rescore` feeds those strings back through the real `extract_profile` rather than replaying
a verdict recorded yesterday. So a tolerance can be changed or a schema constraint tightened
and the whole set re-judged for nothing, which puts the gate under evaluation alongside the
model, and a number nobody believes can be checked against the text that produced it. Cases
are written to disk as they finish, so a process that dies on case nine keeps the eight it
already paid for.

### Results

| model | mode | scored | strict passes | mean field score | first response passed the gate | tokens | cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `claude-haiku-4-5-20251001` | gated | 8 | 6 | 0.750 | 5/7 | not reported | not configured |

Every response behind that row is in `evals/results/gated.json`, so
`make rescore RUN=evals/results/gated.json` recomputes it from the stored text and needs no
key. Tokens are blank because the run was not made through a provider SDK that reports usage,
and cost is blank because `MODEL_PRICING` in `evals/config.py` ships empty. Neither is
estimated.

Read the row as a measurement of one small model, not of the ceiling. Five of the seven
profile cases came back correct on the first response, including the two the set was built
around: the ASR case where the city is misheard and corrected a line later, and the case where
a home base is given and then retracted.

Both failures are the same failure. Cases 01 and 03 need a capacity nobody states, and in both
the driver names his equipment, a hotshot gooseneck in one and a 48 ft flatbed in the other,
which is enough to infer from. The model left `max_weight_lbs` out instead, and left it out
again on the retry.

That is a finding about the prompt, not about the driver calls. The prompt used to require
every key and to infer whatever went unsaid, which on a call that ends early is an instruction
to invent. It now says a key with nothing behind it should be omitted. This run says that
licence reads too broadly: "he never states his capacity" and "nothing here supports a
capacity" have collapsed into one case, and the retry sentence about repeating an omission
then holds the model to the wrong answer. Case 08, where omitting really is correct, passes on
both attempts, so the instruction works where it was aimed.

The fix is a narrower licence that separates unstated-but-implied from unsupported. It is not
applied here, because a prompt change invalidates this run, and a results table is worth more
when the change that follows it can be measured against it.

**On reproducing this.** The scoring reproduces exactly: the responses are committed and
`--rescore` re-derives every number in the row. The generation does not. Rerunning the same
prompts against the same model identifier will not return byte-identical text, and the run was
not made against a public inference endpoint. That gap is the reason the raw responses are in
the repository rather than the numbers alone.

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
that is a vocabulary judgement the filter has no business making on the driver's behalf. It
is also a gap somebody has to close somewhere else, and the Limitations section says what it
costs while it stays open.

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

186 cases, about a tenth of a second, no API key. Split by file: 87 for the eval harness,
28 for the schema, 27 for extraction, 20 for the CLI and the CSV reader, 18 for the ranker,
6 for haversine.

They cover haversine against published air distances; each `FailureKind` the schema can
produce, including the ones that are easy to get wrong, like an empty trailer list
classified as missing rather than out of range; the retry loop, which is checked by
asserting that the second prompt carries the failed field names and the rejected text back
to the model; the ranker's screen order and its reason strings; the CSV reader, including
the cells that `float()` accepts and nothing downstream survives (`nan`, `inf`, `1e400`);
and the CLI on both routes, including a failed extraction exiting 2 instead of raising.

The eval harness is the largest block and the one with nothing external checking it, since
a wrong tolerance or an inverted comparison still prints a clean table. Those cases load
the golden set and put every expectation through the production schema gate, drive each
tolerance at the exact number it documents from both sides, check the comparisons that are
not equality (coordinates by distance, trailer types by set, notes by presence), and prove
the zero-call claim for `--rescore` by injecting a completer that raises if anything reaches
for a model.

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
measured from downtown, which is noise at 400 miles and materially wrong at 30. The error
lands hardest on the shortest leg, and the shortest leg is often the deadhead rather than
the lane: a load originating in the city the truck is already parked in has a first leg of
zero, so the whole error falls on it. Ten miles of drift in the driver's own position is
enough to swap L08 and L02 on the sample board.

Trailer vocabulary is not reconciled, and that costs more than it reads. The extraction
prompt asks for board vocabulary and gives `Dry Van` as its example; `data/loads.csv` posts
the same equipment as `Van`. A driver profile saying `Dry Van` screens out every van row on
that board and the reason string blames the broker. The filter folds case and nothing else
on purpose, since deciding that two equipment names mean one trailer is a judgement it has
no business making on the driver's behalf, but the honest description of the current state
is a gap rather than a policy. Closing it means an equipment alias table owned by whoever
owns the board feed, not a `casefold()` in the ranker.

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
