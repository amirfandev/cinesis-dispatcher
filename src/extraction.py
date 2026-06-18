"""Part A: LLM-based extraction of a structured DriverProfile from a raw, messy
phone-call transcript.

The driver never states constraints as neat fields; they are scattered through plain
speech. This module asks an LLM to read the transcript and return strict JSON. Where a
constraint is implied rather than stated, the model captures its interpretation and adds
a note (per the test instructions).

Running this live requires an LLM API key (e.g. OPENAI_API_KEY). The deterministic
ranking in ranking.py does not need it; main.py can take a pre-extracted profile via
--profile so the repo is fully runnable without a key.
"""
import json

EXTRACTION_PROMPT = """You are the extraction layer of an AI freight dispatcher.
Read the raw phone-call transcript between a dispatcher and a truck driver and extract a
structured driver profile. The driver speaks naturally and scatters constraints through
the conversation; some are implied rather than stated.

Return STRICT JSON with exactly these keys:
- home_base (string, "City, ST")
- home_lat (number)  and  home_lon (number)   -> centroid of the home city
- current_location (string)  current_lat (number)  current_lon (number)
- trailer_types (array of strings, the equipment the driver runs, e.g. ["reefer","dry van"])
- max_weight_lbs (number, the driver's weight capacity)
- min_rate_per_mile (number, the driver's stated minimum acceptable effective rate/mile)
- notes (array of strings; for any IMPLIED constraint, state your interpretation here)

Use well-known city-centroid coordinates for home_lat/lon and current_lat/lon. If a value
is genuinely not derivable, use null and explain in notes. Output JSON only.

TRANSCRIPT:
{transcript}
"""


def extract_profile(transcript, model="gpt-4o"):
    """Call an LLM to turn the transcript into a profile dict. Requires openai + API key."""
    from openai import OpenAI
    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": EXTRACTION_PROMPT.format(transcript=transcript)}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return json.loads(resp.choices[0].message.content)
