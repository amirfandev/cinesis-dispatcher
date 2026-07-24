# Golden set

Eight driver calls and, for each one, the profile a careful human dispatcher would extract
from it. This is the reference the extraction step gets measured against.

**These transcripts are synthetic.** Every one of them was written for this repository to
pin down a specific way that extraction goes wrong. They are not recordings, not
transcriptions of real calls, and no driver named in them exists. The names, the companies,
the lanes and the rates are all invented. They are written to sound like the real thing,
because a golden set made of tidy sentences measures nothing, but nobody should cite a
number out of these files as evidence about the freight market.

## Layout

```
evals/golden/
  README.md
  cases/
    01_south_texas_hotshot.json
    02_dry_van_capacity_unstated.json
    02_dry_van_capacity_unstated.txt
    03_load_weights_not_capacity.json
    03_load_weights_not_capacity.txt
    ...
    08_sparse_call.json
    08_sparse_call.txt
```

One JSON file per case, holding the expectation and the metadata. The transcript sits beside
it as a `.txt`. Every case names its own transcript in `transcript_path`, so nothing has to
be inferred from a filename. Case 01 is the transcript already checked into `data/`, reused
as-is rather than copied, which is why it points outside this directory and has no sibling
`.txt`.

`evals/cases.py` loads all of it. Paths there resolve against the case file's own directory,
then the golden directory, then the repository root, so the repo-root form used here works
from anywhere.

## Case file format

| Key | Present | Meaning |
| --- | --- | --- |
| `case_id` | always | Matches the filename stem. Results are keyed by it. |
| `description` | always | One line, for a results table. |
| `failure_mode` | always | What this case is testing. |
| `naive_error` | always | What a plain extraction gets wrong here, and what it costs downstream. |
| `transcript_path` | always | Path to the call text. |
| `expect` | always | `"profile"` or `"failure"`. Stated outright rather than left implied by which other keys are present. |
| `expected_profile` | cases 02 to 07 | The profile the transcript supports, inline, in the shape `ExtractedProfile` validates. |
| `profile_ref` | case 01 | Path to the expected profile instead of an inline copy, so the shipped `data/profile.json` stays the single source of truth for that case. |
| `inferred_fields` | cases 01 to 07 | Fields whose value had to be worked out rather than read off. Each one has a note in the profile explaining how. |
| `failure` | case 08 | `kinds`, the `FailureKind` values that are a correct diagnosis, and `fields`, the fields the transcript cannot support. |
| `why` | case 08 | The argument for failing rather than guessing. |
| `determinable_fields` | case 08 | What a human could still read off a call that is expected to fail. Informational, and no scorer has to look at it. |

Seven cases expect a profile. Case 08 expects the extraction to fail, and to fail in a
particular way: `missing_field`, on the three fields the call never covers. That case is in
here because a golden set where every case is meant to succeed rewards a model that always
answers, and always answering is the failure mode that costs the most money. There is
nothing in that transcript from which to derive a rate floor. A profile that carries one is
worse than no profile, because it will be believed.

That case is only satisfiable because the extraction prompt licenses the omission. A prompt
telling the model that every key is required and to infer whatever the driver leaves unsaid
has instructed it to fabricate here, and the corrective retry then instructs it again. Both
prompts in `src/extraction.py` carry an explicit carve-out for a field the call gives
nothing to work from, and `tests/test_extraction.py` pins both so the carve-out cannot be
edited away without a test going red.

## Conventions

**Coordinates are city centroids**, the same simplification the ranker makes, and they are
real. Every `home_lat` / `home_lon` and `current_lat` / `current_lon` in here can be checked
against a gazetteer. Nothing is placed by feel.

**Trailer names follow the extraction prompt**, which asks for the way a load board posts
them and gives `["Reefer", "Dry Van"]` as its example. So a dry van is `"Dry Van"` here,
never `"Van"` or `"53 dry van"`. The ranker compares equipment case-insensitively and folds
away nothing else, and these are compared the same way: case-insensitive, exact otherwise.

The prompt is the contract, so it is what the golden set follows, but it is worth saying
plainly that the one load board in this repository disagrees with it. `data/loads.csv` posts
that equipment as `Van`, so a profile answering `"Dry Van"` screens out every van row on it.
Cases 02, 06 and 07 are graded against a string the shipped board does not use. That is a
real gap in the pipeline rather than an artefact of the scoring, it is recorded in the
README's limitations, and it is not something the scorer should fold away: folding would
mark a model correct for an answer that empties a board.

**Rates are the floor on the effective rate per mile**, across the deadhead to the pickup,
the loaded miles and the deadhead home. Most drivers quote a per-mile number without saying
which miles they mean; that number goes in as stated, with a note recording the reading.
Case 02 is the one driver who defines it himself and happens to define it the same way the
pipeline does. Case 04 never gives a per-mile number at all, and the note carries the
arithmetic that turns what he did say into one.

**Notes are the audit trail**, in the convention `data/profile.json` already uses: a
sentence or two per inference, quoting the words it rests on. Every field named in
`inferred_fields` has one. The notes also hold the constraints the schema has no field for,
such as lane preferences, a tarp surcharge and a refusal to run permitted freight. Those are
recorded and not enforced, because a filter that acts on a preference the driver prefaces
with "for the right money" hides loads he would have taken.

Notes are prose. They are the part of the expected output a human reads and the part a
string comparison should not touch.

## The eight cases

| # | Case | Targets | Expected |
| --- | --- | --- | --- |
| 01 | `01_south_texas_hotshot` | A load's weight sitting where the truck's capacity belongs. Capacity implied by a hotshot gooseneck. | profile |
| 02 | `02_dry_van_capacity_unstated` | Capacity never spoken at all. Only the 53 ft dry van implies it. A pallet count that is floor space, not weight. | profile |
| 03 | `03_load_weights_not_capacity` | Two load weights on one call, 41,000 lb and 12,500 lb, neither of them his rig. | profile |
| 04 | `04_rate_quoted_per_run` | A floor quoted per run ("sixteen hundred a run"), convertible only because he then describes the lane. | profile |
| 05 | `05_home_base_corrected` | Two home bases, the second retracting the first, with the correction dated and explicit. | profile |
| 06 | `06_transcription_noise` | Raw ASR: a misheard city corrected in the next line, a cut-off clause, numbers spelled as words. | profile |
| 07 | `07_refused_trailer_type` | Three trailer types named, two of them his. The third is refused twice. | profile |
| 08 | `08_sparse_call` | A call that ends before equipment, capacity or rate come up. | failure (`missing_field`) |

Each case has one primary target, and most carry a smaller second trap alongside it, because
real calls do not arrive with one problem each. Case 06 also has a past load price that looks
like a rate floor. Case 07 also has a city that is only where he used to work. Case 08 has a
three percent factoring fee sitting exactly where a model hunting for a number would like to
find a rate. The expected profile handles all of them, and the notes say how.

## Adding a case

Write the transcript first and do not write it to match an answer you already have. A case
earns its place by being a way extraction fails that no case here covers yet, so the useful
question is what the model got wrong last week, not what would be easy to score.

Then the JSON: `case_id` matching the stem, `transcript_path`, `expect`, the expectation,
and `inferred_fields` for anything the transcript does not state outright. Every inferred
field needs a note that quotes the words it rests on. `evals/cases.py` puts the expected
profile through the same schema gate the model's output goes through, so a golden profile
that could not have been a valid answer fails at load time rather than halfway through a
paid run.

## Results

None recorded. Nothing in this directory has been run against a live model, so there are no
accuracy, cost or latency figures to report here yet. When a run happens the numbers belong
next to the scorer that produced them, with the model name and the date attached.
