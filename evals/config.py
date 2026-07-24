"""Prices the harness is allowed to multiply by, and nothing else.

This file is empty of numbers on purpose.

Token counts are measured: the provider returns them and the harness records what it was
told. Dollar figures are not measured, they are a lookup, and the rate changes without
warning and differs by tier, region and contract. A price hardcoded here would be a guess
that gets quoted as a cost in a results table months after it stopped being true, which is
worse than reporting nothing at all.

So `MODEL_PRICING` starts empty and the harness prints "cost: not configured" until
somebody fills it in from their own provider bill or pricing page. Token counts are still
reported in full, and they are the part that does not go stale: multiply them by whatever
you are actually paying.

To enable cost reporting, add an entry keyed by the exact model identifier passed to
`--model`:

    MODEL_PRICING = {
        "your-model-id": ModelPricing(
            prompt_usd_per_million=<from your provider>,
            completion_usd_per_million=<from your provider>,
        ),
    }
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelPricing:
    """Dollars per million tokens, split by direction.

    Per million rather than per token because that is the unit providers publish in, and a
    unit conversion in a config file is an invitation to lose three orders of magnitude.
    """

    prompt_usd_per_million: float
    completion_usd_per_million: float


# Deliberately empty. See the module docstring. Fill this in with your own rates.
MODEL_PRICING: Dict[str, ModelPricing] = {}


def estimate_cost_usd(
    model: str, prompt_tokens: Optional[int], completion_tokens: Optional[int]
) -> Optional[float]:
    """Dollar cost of a token count, or None when it cannot be stated honestly.

    None comes back in three cases: no rate configured for this model, no usage reported by
    the provider, or a partial count. Every one of those is a reason to print "not
    configured" rather than a number, and returning 0.0 for any of them would put a false
    figure in a results file with nothing to mark it as false.
    """
    pricing = MODEL_PRICING.get(model)
    if pricing is None or prompt_tokens is None or completion_tokens is None:
        return None
    return (prompt_tokens * pricing.prompt_usd_per_million
            + completion_tokens * pricing.completion_usd_per_million) / 1_000_000
