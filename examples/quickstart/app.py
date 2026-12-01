"""A tiny demo "LLM app" for the quickstart. It is never executed by Shiftwise.

`shiftwise scan .` finds the model ids below and flags the ones that are retiring.
"""

from pathlib import Path

INVOICE_MODEL = "gpt-5"  # OpenAI: shuts down 2026-12-11
SUMMARY_MODEL = "claude-sonnet-4-5"  # Anthropic: retired 2026-11-30 (and a floating alias)
ROUTER_MODEL = "gpt-4o"  # floating alias of a dated snapshot
FALLBACK_MODEL = "gpt-6.1-sol"  # current model, not flagged

INVOICE_PROMPT = (Path(__file__).parent / "prompts" / "extract_invoice.system.txt").read_text()


def extract_invoice(client, text: str) -> str:  # type: ignore[no-untyped-def]
    """Call the model the way a real app would."""
    resp = client.chat.completions.create(
        model=INVOICE_MODEL,
        messages=[{"role": "system", "content": INVOICE_PROMPT}, {"role": "user", "content": text}],
    )
    return resp.choices[0].message.content
