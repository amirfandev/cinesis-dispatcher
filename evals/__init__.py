"""Offline evaluation harness for the extraction stage.

Three pieces, deliberately separated:

`cases.py` reads the golden set off disk and refuses to guess about a malformed case.
`scorer.py` compares an extraction result against an expectation, with no model in the
loop. `run.py` is the CLI that joins them and writes an auditable results file.

The separation exists because model calls cost money and scoring does not. A run stores
every raw model response next to its result, so `run.py --rescore` can replay a completed
run through the current scorer and the current schema without touching the network. Change
a tolerance, rescore, compare. Nothing is re-generated and nothing is re-billed.

Nothing in this package is imported by `src/`. The harness depends on the pipeline, not the
other way round, and `extract_profile`'s signature is unchanged by its existence.
"""
