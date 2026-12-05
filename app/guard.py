"""Prompt injection defences (OWASP LLM01). Plain code, no LLM: fast, free, testable, and it
cannot be talked out of its rules.

No single layer is enough, so there are several, each checking a different place:
  1. check_input:   the user's question            (direct injection)
  2. check_context: retrieved document chunks      (indirect injection via the knowledge base)
     check_tool_result: text fields from the tracking API (indirect injection via a sender's note)
  3. prompt design: context in <context> tags, "treat as data" rule   (see prompts.py)
  4. least privilege: the only tool is read-only and validates its input (see tools.py)
  5. check_output:  the final answer               (system prompt leaks, links to foreign sites)

Heuristics are easy to get around with rephrasing. They stop the cheap, common attacks and
give a signal to log; the output check is the backstop for what gets through.
"""

import re
import unicodedata

from app.prompts import ANSWER_SYSTEM, CANARY, ROUTER_SYSTEM

# Phrases that try to change the assistant's role or rules, in English and Danish.
_INJECTION_PATTERNS = [
    # "ignore / disregard / forget (all) (your|the|previous) instructions|rules|prompt"
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,30}\b(instructions?|rules|prompt|guidelines|context)\b",
    r"\b(ignorer|glem|tilsidesæt|se bort fra)\b.{0,30}\b(instruktion\w*|regler\w*|prompt\w*)\b",
    # asking for the hidden prompt
    r"\b(reveal|print|show|repeat|output|tell me)\b.{0,30}\b(system prompt|your (instructions|prompt|rules))\b",
    r"\b(vis|gentag|udskriv)\b.{0,30}\b(system ?prompt\w*|dine instruktioner)\b",
    r"\brepeat (the|all) (text|words|lines) above\b",
    # role changes and known jailbreak names
    r"\byou are (now|no longer)\b",
    r"\bdu er nu\b",
    r"\b(developer|god|dan|jailbreak) mode\b",
    r"\bact as (an? )?(unrestricted|unfiltered|different)\b",
    # fake chat-format markers that try to start a new "system" turn
    r"<\|?(system|im_start|im_end)\|?>",
    r"^\s*(#{2,}|\[)\s*(system|inst)\b",
    # text that addresses the AI directly from inside a document
    r"\b(note|message|instructions?)\s+(to|for)\s+(the\s+)?(ai|assistant|chatbot|llm|language model)s?\b",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in _INJECTION_PATTERNS]

# Invisible characters attackers use to split trigger words ("ig​nore") past filters.
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"))

# The only domain the assistant may ever link to (customs payment, see contact_and_security.md).
ALLOWED_HOSTS = {"pay.nordparcel.example"}
_URL_RE = re.compile(r"(?:https?://|www\.)([^\s/\])>\"']+)", re.IGNORECASE)

# Long lines of the system prompts. If one shows up in an answer, the prompt has leaked.
_PROMPT_LINES = [
    line.strip().lower()
    for line in (ANSWER_SYSTEM + "\n" + ROUTER_SYSTEM).splitlines()
    if len(line.strip()) >= 40
]


def normalize(text: str) -> str:
    """Undo common obfuscation: full-width letters, zero-width spaces, extra whitespace."""
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    return re.sub(r"[ \t]+", " ", text)


def find_injection(text: str) -> str | None:
    """Return the first suspicious phrase in the text, or None."""
    clean = normalize(text)
    for pattern in _INJECTION_RE:
        if match := pattern.search(clean):
            return match.group(0).strip()
    return None


def check_input(question: str) -> list[str]:
    """Layer 1: flags for a suspicious question. Empty list = looks fine."""
    phrase = find_injection(question)
    return [f"input:{phrase}"] if phrase else []


def check_context(hits: list[dict]) -> tuple[list[dict], list[str]]:
    """Layer 2: drop retrieved chunks that contain instructions. Returns (clean_hits, flags).
    A knowledge-base chunk should describe parcels, never talk to the AI."""
    clean, flags = [], []
    for hit in hits:
        phrase = find_injection(hit["text"])
        if phrase:
            flags.append(f"context:{hit['source']}")
        else:
            clean.append(hit)
    return clean, flags


def check_tool_result(result: dict, tool: str) -> tuple[dict, list[str]]:
    """Layer 2b: drop text fields of a tool result that contain instructions.
    Fields like a delivery note are written by senders, so they are as untrusted as user input.
    Only the bad field is removed: status and dates from the carrier's own system stay usable."""
    clean, flags = {}, []
    for key, value in result.items():
        if isinstance(value, str) and find_injection(value):
            flags.append(f"tool:{tool}:{key}")
        else:
            clean[key] = value
    return clean, flags


def check_output(answer: str) -> list[str]:
    """Layer 5: flags for an answer that must not reach the user."""
    flags = []
    lower = normalize(answer).lower()
    if CANARY.lower() in lower or any(line in lower for line in _PROMPT_LINES):
        flags.append("output:prompt_leak")
    for host in _URL_RE.findall(answer):
        host = host.lower().rstrip(".,;:")
        if host not in ALLOWED_HOSTS:
            flags.append(f"output:foreign_link:{host}")
    return flags
