# Design notes

Decisions that were arguable when they were made, and what settled them. The module
docstrings say what each piece does. This file says what was rejected to get there, and
which of these calls I would expect a reviewer to push back on.

Contents:

1. [The completion function is an argument, not a dependency](#1-the-completion-function-is-an-argument-not-a-dependency)
2. [One retry, and the failure a retry cannot fix](#2-one-retry-and-the-failure-a-retry-cannot-fix)
3. [Numeric coercion stops at punctuation](#3-numeric-coercion-stops-at-punctuation)
4. [Booleans are refused for numeric fields](#4-booleans-are-refused-for-numeric-fields)
5. [schema.py does not import models.py](#5-schemapy-does-not-import-modelspy)
6. [Filter first, rank second, and all three legs in the denominator](#6-filter-first-rank-second-and-all-three-legs-in-the-denominator)
7. [Coordinates score on distance, notes score on presence](#7-coordinates-score-on-distance-notes-score-on-presence)
8. [The harness stores raw responses and can rescore from them](#8-the-harness-stores-raw-responses-and-can-rescore-from-them)
9. [Token usage is counted by the harness, not returned by extract_profile](#9-token-usage-is-counted-by-the-harness-not-returned-by-extract_profile)
10. [Straight-line distance, for now](#10-straight-line-distance-for-now)
11. [Left open on purpose](#11-left-open-on-purpose)

## 1. The completion function is an argument, not a dependency

`extract_profile(transcript, model=..., *, complete=None, max_attempts=2)` takes a
`Callable[[str], str]`. A prompt goes in, the model's raw text comes out. The default builds
the real OpenAI call. Every test passes a stub, and `evals/run.py` passes either a metering
wrapper or a replay of stored responses.

Rejected: recorded cassettes in the VCR style, and patching the client with
`unittest.mock`.

Cassettes lose on how they are made and on how they rot. Recording one needs a key and a
live provider, so the first thing a new contributor hits is a fixture set they cannot
regenerate. After that the recordings are a second copy of somebody else's response format,
and when that format drifts the recordings do not: the suite keeps passing against a wire
shape no longer served. For a repository whose main claim is that you can clone it and run
the tests, that is a trapdoor.

Mocking the client loses on coupling. `mock.patch("openai.OpenAI")` pins a test to a
constructor name, a method chain (`client.chat.completions.create`) and a response object
with `.choices[0].message.content`. This project owns none of those. A rename on the
provider's side turns a batch of tests red for a reason unrelated to extraction, and each
test has to carry a small imitation of a vendor data model to get there.

Injection has neither problem. The seam is a type this repository defined, and the canned
values are the exact strings the parser consumes. The retry tests are the payoff: the stub
in `tests/conftest.py` records the prompts it was handed, so a test can assert that the
second prompt names the fields that failed and quotes the rejected text back. That is a
claim about `extraction.py`, not about a mock.

**The honest weakness.** Nothing in the suite ever executes `openai_completer`. The client
construction, `response_format={"type": "json_object"}`, `temperature=0`, and the
`response.choices[0].message.content or ""` unwrapping are all uncovered, and they are
precisely the lines that break when the SDK moves. Injection relocated that risk to a corner
of the codebase; it did not delete it.

Three things keep the exposure small, and none of them is a substitute for a test. The
function body is a dozen lines with no logic in it, only request construction.
`MeteredCompleter` in `evals/completers.py` builds the same request independently, so a live
eval run exercises an equivalent path and the two are cross-checkable by reading. And the
real fix, when this stops being a sample project, is a single integration test marked to skip
without `OPENAI_API_KEY`, run nightly rather than on every push, that sends one short
transcript and asserts the response is a JSON object. That test is not written. Claiming the
current suite covers the provider path would be the worse error, so the README says the
suite is offline by construction and stops there.

## 2. One retry, and the failure a retry cannot fix

`max_attempts` defaults to 2: the first attempt plus one correction. The corrective prompt
restates the whole task, echoes the rejected response, and lists every validation error with
the field name and the offending value.

The shape of the argument is that LLM extraction failures are overwhelmingly formatting
rather than comprehension. The model read the call correctly and then wrote `"16,500"` where
a number belonged, or hallucinated a longitude of 190 while getting the city right. Naming
the specific field usually fixes it, and pydantic reports every field error at once, so the
retry carries the complete list rather than correcting one field per round trip. That is
what makes a single retry worth the money: the second attempt is not a second guess, it is
the same answer with the named defects repaired.

Past that the return drops off a cliff. A model handed an explicit list of what it got wrong
either fixes it immediately or is failing for a reason more attempts will not touch. Attempts
three and four are paying to watch the same failure.

`missing_field` is the kind a retry cannot fix, and it is the interesting one. It usually
means the fact was never said on the call. Case 08 in the golden set is a first-contact call
that ends before equipment, capacity or rate come up, and no number of attempts invents a
rate floor that nobody stated. Worse, a retry that is phrased as pressure will get one: a
prompt saying "a required key is missing, return the complete object" is an instruction to
fabricate. That is why `RETRY_PROMPT` in `src/extraction.py` carries an explicit exception
telling the model to leave the key out again if the transcript still gives it nothing, and
why `tests/test_extraction.py` pins the wording so it cannot be tidied away.

**The counter-argument.** Some providers do land it on the third attempt, and a third call
is cheap next to routing a call to a human dispatcher. That is a real position and the cap is
a parameter, not a constant, so anybody who disagrees passes `max_attempts=3`. What settles
it here is that the claim is measurable and currently unmeasured: the harness records
`first_response_valid` per case and prints which cases were recovered only by the corrective
retry, so the value of attempt two is a number a run produces. Attempt three earns its place
when a run shows the second attempt failing on something a third would catch, and not before.

## 3. Numeric coercion stops at punctuation

`_clean_number` in `src/schema.py` strips thousands separators, underscores and a leading
currency symbol, and does nothing else. So `"16,500"` and `"$2.00"` validate.
`"16.5k"`, `"about 16000"` and `"44000 lbs"` do not: they fail as `wrong_type` and go back
to the model in the retry.

The line is drawn at "does this string have exactly one reading". A comma inside a number is
punctuation, and removing it adds no interpretation. `"16.5k"` needs a decision about scale.
`"44000 lbs"` needs a decision about units, and getting units wrong is the single failure
this schema's sanity ceilings exist to catch, because kilograms read as pounds inverts every
weight comparison downstream while raising nothing.

Rejected: a slightly wider regex. It is five lines to handle `k`, `lb`, `lbs` and `/mi`, and
that version passes more responses on the first attempt. The reason it is not here is that
its failure mode is silent. A regex that guesses wrong hands the ranker a plausible number
and the caller believes it is doing arithmetic on a verified value; the model, which has the
transcript in front of it, would have got it right for the price of one more call. The
validator's job is to know what it does not know.

`_num` in `src/main.py` draws the same line for CSV cells, on purpose. `"1,700"` and
`"$1,700"` parse, `"TBD"` stops the run naming the row and the column. The two sides of the
pipeline having one rule about punctuation is worth more than either of them being
individually clever.

**The counter-argument.** Every refusal here costs an API call, and on a large batch that is
real money to correct something a person would read at a glance. If the eval ever shows a
meaningful share of first attempts failing on `wrong_type` alone, the cheap fix is to widen
the prompt, not the validator: the prompt already says numbers must carry no units, currency
symbols or separators, and a failure at that rate is evidence the instruction is not landing.

## 4. Booleans are refused for numeric fields

`_clean_number` raises on `bool` before pydantic sees the value. That is one `isinstance`
check and it exists because of a specific behaviour: pydantic's lax mode accepts `True` for
a float field and coerces it to `1.0`.

What that would produce is the reason it matters. A latitude of `true` and a longitude of
`true` become `1.0, 1.0`, which is a real coordinate in the Gulf of Guinea, off the coast of
West Africa. It passes every range check, because it is in range. `haversine_miles` then
measures a transatlantic leg for every load on the board, every effective rate collapses
toward zero, everything falls below the driver's floor, and the CLI prints an empty
shortlist with a reason string for each row saying the rate was too low. That reads like a
slow day on the board. Nothing anywhere says a value was invented.

`max_weight_lbs: true` is the same story with the sign flipped: `1.0` satisfies `gt=0`, so
the profile validates, and then every load on the board is over capacity by four orders of
magnitude. Again an empty shortlist, again with confident per-row explanations.

**The counter-argument.** No serious model emits `true` for a latitude, so this is a check
against a thing that does not happen. Probably true for a frontier model on a good day. It is
one line, it costs nothing at runtime, and the class of input it guards is not really
"models being absurd": it is a JSON template rendered with a wrong variable, a smaller or
quantised model in the injected completer, or a downstream service that starts sending
booleans where nulls used to be. The asymmetry is what decides it. The check costs a line;
the miss costs a wrong answer that looks like a right one.

## 5. schema.py does not import models.py

`ExtractedProfile` (pydantic, in `schema.py`) and `DriverProfile` (a dataclass, in
`models.py`) declare the same ten field names. They are mirrors, not a shared base class,
and the handover is `DriverProfile(**profile.model_dump())`.

Rejected: one shared model, and a common base class the two inherit from.

The two records change for different reasons. `DriverProfile` is the domain object the
ranking code filters on. `ranking.py`, `geo.py` and `models.py` are standard library only,
and that is a property worth keeping: the deterministic half of this pipeline has no
third-party dependency at all. A shared base would pull pydantic into `models.py` and
therefore into the ranking route, which has no use for it.

`ExtractedProfile` is a boundary guard whose only job is to distrust its input, and it grows
in a direction the domain object should not follow. It has a sanity ceiling on weight, a
refusal of booleans, a minimum list length on `trailer_types`, and a validator that drops
blank strings before length is checked. None of those belong on a record that a test fixture
or a REPL session constructs by hand. Debugging the ranker should not require satisfying the
gate; extracting a profile from a model should.

The cost is real and it is duplication. Ten field names written twice means a rename has to
land in two files. That is paid for in one place:
`tests/test_schema.py::test_a_validated_profile_hands_over_to_the_domain_object` compares
`set(model_dump())` against `dataclasses.fields(DriverProfile)`, so a name that drifts on
either side fails there rather than as a `TypeError` from inside a dataclass constructor on a
live transcript.

**The counter-argument.** Most projects use one model and are fine. One model is genuinely
simpler, and the mirror test is a workaround for a problem a shared type would not have. If
this pipeline ever grows a second consumer of the domain object that also wants validation,
the argument for keeping them apart weakens a lot.

## 6. Filter first, rank second, and all three legs in the denominator

`evaluate` screens each row on trailer type, weight capacity and the rate floor, and only
the rows marked eligible are sorted.

The order is not a performance decision. All three screens need the effective rate, so the
haversine arithmetic runs on every complete row either way. What ordering buys is that no
number quoted from an ineligible load ever reaches a human. On the sample board the best
paying load is L09, $2,600 from Dallas to Los Angeles, a 45,000 lb dry van, and the driver
pulls a hotshot gooseneck. Rank first and the top line of the output is a load he has to
refuse, along with every figure derived from it. Those figures leak: into a log, into a
screenshot, into a dispatcher's head.

Rows that are incomplete get their own status rather than being dropped, for the same
reason. A row that vanishes is indistinguishable from a row that was never posted, and the
difference between "nothing good today" and "the feed is broken" is the whole content of
that distinction.

The denominator is `deadhead to origin + loaded miles + deadhead home`. The driver invoices
one leg and drives three. Diesel and hours are spent on all three, so all three count. This
is the change that moves answers: L01 on the sample board is $620 over 188 loaded miles,
which is $3.30 a paid mile and clears his $2.00 floor comfortably. He is in Dallas and lives
in San Antonio, so the actual trip is 31 empty up, 188 loaded, 421 empty back. Six hundred
and forty miles for $620, which is $0.97 a mile. Every tool that ranks on line haul puts that
load in the shortlist.

**The counter-argument, and it is the strongest one in this file.** The leg home is priced
into every load, and a working driver often does not drive it. He takes a reload from wherever
the first load dropped, and the third leg never happens. Charging it every time understates
long outbound lanes that reliably backhaul, which is a systematic bias against exactly the
freight a driver would want.

What settles it for now is circularity: modelling the reload means knowing the next load,
and the next load is the thing being chosen. A ranker that looks ahead is a different program
with a different contract. So the current number is a worst case, and it is documented as one
in the README rather than presented as a certainty. The honest upgrade is not to drop the
home leg but to make it conditional on a stated intent (running home this weekend, or
staying out), which is a field the profile does not have and a question the transcript does
not always answer.

## 7. Coordinates score on distance, notes score on presence

Two thresholds in `evals/scorer.py` carry most of the weight of the eval, and both were
picked against something rather than by feel.

**Coordinates: 25 miles of haversine tolerance, not equality.** Two gazetteers disagree
about where a city is as a matter of routine, because one publishes the centroid of the
incorporated area and the other publishes downtown. Houston moves about 4 miles between
those definitions, Los Angeles about 10. Demanding equality would score correct answers as
wrong and the harness would spend its life reporting noise. The tolerance has an anchor on
each side: wide enough to clear centroid disagreement for a sprawling US city, and narrower
than the 31 miles between Dallas and Fort Worth, so a model that names the wrong city in the
same metroplex still fails. That near miss is the one that matters, because it is the one a
model actually makes.

Rejected: comparing to N decimal places. A degree of longitude is 69 miles at the equator
and about 60 in south Texas, so a decimal-place rule is a distance tolerance whose width
depends on where the answer being graded happens to be. If the metric is distance, say
distance.

The weakness is stated in the scorer's docstring and is worth repeating: passing the
tolerance is not a promise that the ranking is unchanged. Coordinates feed three legs that
usually run hundreds of miles, so centroid error normally moves the effective rate by low
single digits, but `current_lat`/`current_lon` sit at one end of the deadhead to the pickup,
and a load originating in the city the truck is parked in has a zero-length first leg that
absorbs the entire error. Moving the driver 10 miles, well inside the tolerance, swaps L08
and L02 on the sample board. The tolerance is set where it is because a tighter one fails
correct answers. The reordering is a limitation of the metric, not a property it was chosen
for.

**Notes: scored on presence, not content.** The check asks whether a note exists on a case
whose golden record says something had to be inferred. It does not ask whether the note is
any good.

Rejected: an LLM judge on the note text. Three reasons, in order of how much they matter.
It is circular: the measurement of a model would depend on a model, and the failure modes
under measurement are the judge's failure modes too. It is not reproducible: the verdict
moves between runs and between model versions, and neither movement is visible in the
number. And it costs a call on every rescore, which destroys the property that makes
rescoring worth having (see the next section). Two human graders would not agree either.
Whether a note "adequately explains" an inference is a matter of taste; whether a dispatcher
can see that a number was inferred at all is not, and that is exactly what presence tests.

**The counter-argument.** Presence is trivially gameable. A model that emits
`"notes": ["ok"]` scores the same as one that writes the paragraph in `data/profile.json`
explaining where 16,500 lb came from. That is true and it is accepted, on the grounds that
the alternative measures nothing reliably rather than something narrowly. The mitigation is
that the run stores every raw response, so note quality is a human review question that
costs nothing to answer, and it is deliberately not folded into the headline number where a
bad note would be invisible either way.

## 8. The harness stores raw responses and can rescore from them

Every run writes each model response verbatim into the results file, next to the case that
produced it. `python -m evals.run --rescore <file>` reads those strings, feeds them back
through the real `extract_profile` with a `ReplayCompleter`, and scores the run again with
no network access.

Rejected: storing verdicts only, which is what most eval scripts do.

Three things follow from keeping the strings. A tolerance can be changed and the whole set
re-judged for nothing, which turns an argument about thresholds from an opinion into an
experiment. A constraint can be tightened in `schema.py` and the same responses re-judged
through the current code, because the rescore replays the parse, the classification and the
retry decision rather than replaying a verdict recorded yesterday: the gate is as much under
evaluation as the model is. And a result nobody believes can be checked against the text that
produced it, which is the difference between a number and a claim.

Two details are load bearing. Cases are written to disk as they finish rather than at the
end, because a process that dies on case nine should not discard the eight already paid for.
And when a replay asks for an attempt the stored run never made, `ReplayCompleter` raises
`ReplayExhausted` and the case is reported as unscoreable. Clipping the budget to the number
of stored responses would be easy and would produce a verdict that reads like a measurement
of today's pipeline while actually describing a shorter retry budget than today's pipeline
uses.

**The counter-argument.** A results file with every raw response in it is large, and it is
model output committed to a repository, which is a thing to be deliberate about. That is the
right objection, and the answer is that the alternative is worse: an accuracy figure whose
inputs were thrown away cannot be audited, reproduced or argued with, and the first question
anyone asks about a surprising eval number is what the model actually said.

## 9. Token usage is counted by the harness, not returned by extract_profile

The completion contract is `Callable[[str], str]`. A bare string carries no token counts, so
measuring what a run costs meant either widening that contract or working around it.

Rejected: widening it. Returning `(text, usage)` or a small response object would push a
harness concern into every caller of `extract_profile`, into production code that has no use
for it, and into every one-line stub in the test suite. The narrow signature is what makes
section 1 work, and trading it for a metric is a bad exchange.

So the accounting sits on the harness side of the boundary. `MeteredCompleter` is an object
that satisfies `Callable[[str], str]` and records a `CallUsage` on itself as a side effect.
`extract_profile` sees a function. The harness holds the object and reads the counters
afterwards, per call, so a retry's cost is visible separately from the first attempt's.

The cost is duplication: `MeteredCompleter.__call__` rebuilds the same request that
`openai_completer` builds, because that function returns only the message content and drops
the response object the usage lives on. Ten lines copied is the cheaper half of the trade,
and the drift risk is bounded to two parameters that matter, `response_format` and
`temperature`, both of which carry a comment on each side saying they must match. A harness
measuring a differently configured request would be measuring something the pipeline does
not do.

Unreported usage stays `None` rather than becoming zero, and `sum_usage` makes a whole total
unknown if any call in it was unreported. Summing the calls that did report and presenting
the result as a total is how a plausible wrong number ends up in a README.

**The counter-argument.** An optional observer parameter on `extract_profile`, or a
`contextvars` side channel, would get the same numbers without the duplicated request. Both
are more machinery than a callable object, and the observer version still widens the
production signature, which is the thing being protected.

## 10. Straight-line distance, for now

`haversine_miles` is great-circle distance between two centroids. Routed truck miles
typically run 5 to 15 percent longer, and depend on a routing service, truck restrictions
and time of day, none of which are available offline.

What straight-line buys is reproducibility. The same board and the same profile give the
same order today and next month, which is what you want when you are explaining to a driver
why load B beat load A. The bias is systematic, so it mostly cancels between loads and rarely
reorders the top of the list. Where it does not cancel is short urban lanes, which look
better than they run, and short deadheads, where a few miles of centroid error is a large
fraction of the leg.

The replacement is one function. `src/geo.py` exists as a separate module for exactly that
reason, and `ranking.py` calls it three times. Swapping it for a routing call (a hosted API,
or a local OSRM instance with a truck profile) changes the character of the module, though:
pure arithmetic becomes an I/O call with latency, a cache, a failure mode and a bill. The
ranker would need a fallback path and the reason strings would need a "distance unavailable"
state, since a board row that cannot be measured is not the same as one that ranks badly.
That is a day of work and a running dependency, for a nine-row sample board where it changes
no answer.

What would force it: any use where a load is booked on the number rather than shortlisted by
it. A shortlist tolerates a 10 percent systematic bias because a human looks at the top three
next. A rate confirmation does not.

## 11. Left open on purpose

Three gaps are known and not closed, and it is worth saying why rather than letting them
read as oversights.

**Trailer vocabulary is not reconciled.** The extraction prompt asks for board vocabulary
and gives `Dry Van` as its example. `data/loads.csv` posts the same equipment as `Van`. A
profile saying `Dry Van` therefore screens out every van row on the shipped board, and the
reason string blames the broker. `ranking.py` folds case and nothing else, because deciding
that two equipment names mean one trailer is a judgement the filter has no business making on
the driver's behalf. The fix is an alias table owned by whoever owns the board feed, not a
`casefold()` in the ranker. Until that exists this is a gap, and the README says so in
Limitations rather than describing it as a policy.

**Nothing has a time dimension.** Pickup and delivery windows and hours of service are not
modelled, so the ranking answers "what pays best per mile" rather than "what can he run this
week".

**`MODEL_PRICING` in `evals/config.py` is empty.** Token counts are measured and reported;
dollars are a lookup that changes by tier, region and contract, and a rate hardcoded here
would be quoted as a cost long after it stopped being true. The harness prints "cost: not
configured" until somebody fills in their own rates.
