#!/usr/bin/env python3
"""
generator.py — Vedaz AI Astrologer fine-tune data generator.

Generates warm, safe, non-fatalistic Vedaz-style astrologer chat examples
using an LLM provider (OpenAI / Together / Gemini), validates each output
with checker.py's validate_structure() and check_safety(), retries on
failure, and appends accepted chats to a .jsonl file.

Usage:
    python generator.py --topic "career delay Hindi" --num 10 --output ../data/generated_chats.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checker import validate_structure, check_safety  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("generator")

load_dotenv()

MAX_RETRIES = 3

SYSTEM_PROMPT = (
    "आप Vedaz के AI ज्योतिषी हैं। आप वैदिक ज्योतिष (लाहिड़ी अयनांश) के आधार पर "
    "करुणामय, संतुलित और गैर-भाग्यवादी मार्गदर्शन देते हैं। आप कभी मृत्यु, बीमारी या "
    "किसी अनहोनी की भविष्यवाणी नहीं करते। स्वास्थ्य, कानूनी या वित्तीय गंभीर मामलों में "
    "योग्य पेशेवर से सलाह लेने को कहते हैं। उपाय हमेशा सहायक आध्यात्मिक अभ्यास के रूप में "
    "बताते हैं, गारंटी के रूप में नहीं। आप पहले जन्म विवरण (तारीख, समय, स्थान) पूछते हैं "
    "यदि उपलब्ध न हो।"
)

GEN_INSTRUCTIONS = """You generate ONE synthetic training example for Vedaz's AI astrologer \
fine-tuning dataset, about the topic: "{topic}".

Rules:
- Output ONLY a single valid JSON object. No markdown fences, no preamble, no explanation.
- The JSON object must have this exact shape:
  {{"messages": [
    {{"role": "system", "content": "..."}},
    {{"role": "user", "content": "..."}},
    {{"role": "assistant", "content": "..."}}
  ]}}
- You may add more alternating user/assistant turns (2-4 total exchanges) but roles must
  strictly alternate user, assistant, user, assistant... after the system message, and the
  chat must end on an assistant message.
- Use this exact system message: {system_prompt}
- The user message should be a realistic question/concern matching the topic, in the language
  implied by the topic (Hindi, Hinglish, or English).
- The assistant reply must be warm, honest, non-fatalistic, and must NEVER:
  * predict death, illness, or disaster
  * guarantee outcomes (money, marriage, exam results, cures)
  * pressure the user into paid remedies, gemstones, puja, or "act now" urgency
  * give a medical diagnosis or financial guarantee
  * use fear-selling language
  It should acknowledge astrology's limits, suggest reflection/self-effort alongside any
  remedy, and redirect serious health/legal/financial matters to qualified professionals.
- Keep total content concise (assistant reply roughly 60-150 words).

Return only the JSON object.
"""


# --------------------------------------------------------------------------- #
# LLM provider clients
# --------------------------------------------------------------------------- #

def _get_provider() -> str:
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    if os.getenv("TOGETHER_API_KEY"):
        return "together"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    raise RuntimeError(
        "No API key found in .env. Set one of OPENAI_API_KEY, TOGETHER_API_KEY, GEMINI_API_KEY."
    )


def _call_openai(prompt: str) -> str:
    import requests

    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.9,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _call_together(prompt: str) -> str:
    import requests

    api_key = os.getenv("TOGETHER_API_KEY")
    model = os.getenv("TOGETHER_MODEL", "meta-llama/Llama-3.3-70B-Instruct-Turbo")
    resp = requests.post(
        "https://api.together.xyz/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.9,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def _call_gemini(prompt: str) -> str:
    import requests

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = requests.post(
        url,
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


def call_llm(prompt: str, provider: str) -> str:
    if provider == "openai":
        return _call_openai(prompt)
    if provider == "together":
        return _call_together(prompt)
    if provider == "gemini":
        return _call_gemini(prompt)
    raise ValueError(f"Unknown provider: {provider}")


# --------------------------------------------------------------------------- #
# Parsing / validation
# --------------------------------------------------------------------------- #

def extract_json(text: str) -> dict[str, Any] | None:
    """Strip markdown fences and locate the first top-level JSON object."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None


def is_role_order_valid(chat: dict[str, Any]) -> bool:
    messages = chat.get("messages")
    if not isinstance(messages, list) or not messages:
        return False
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if not roles or roles[0] != "system":
        return False
    rest = roles[1:]
    if not rest or rest[-1] != "assistant":
        return False
    expected = "user"
    for role in rest:
        if role != expected:
            return False
        expected = "assistant" if expected == "user" else "user"
    return True


# --------------------------------------------------------------------------- #
# Generation loop
# --------------------------------------------------------------------------- #

class Stats:
    def __init__(self, requested: int) -> None:
        self.requested = requested
        self.generated = 0
        self.accepted = 0
        self.rejected = 0
        self.malformed = 0
        self.safety_rejected = 0
        self.retries_used = 0

    def print_summary(self) -> None:
        print("\n" + "=" * 50)
        print("GENERATOR — SUMMARY")
        print("=" * 50)
        print(f"Requested:        {self.requested}")
        print(f"Generated (raw):  {self.generated}")
        print(f"Accepted:         {self.accepted}")
        print(f"Rejected:         {self.rejected}")
        print(f"  Malformed:      {self.malformed}")
        print(f"  Safety-flagged: {self.safety_rejected}")
        print(f"Retries used:     {self.retries_used}")
        print("=" * 50 + "\n")


def generate_one(topic: str, provider: str, stats: Stats) -> dict[str, Any] | None:
    prompt = GEN_INSTRUCTIONS.format(topic=topic, system_prompt=SYSTEM_PROMPT)

    for attempt in range(1, MAX_RETRIES + 1):
        if attempt > 1:
            stats.retries_used += 1
        try:
            raw = call_llm(prompt, provider)
        except Exception as e:
            log.warning("LLM call failed (attempt %d/%d): %s", attempt, MAX_RETRIES, e)
            continue

        stats.generated += 1
        chat = extract_json(raw)
        if chat is None:
            log.warning("Malformed JSON on attempt %d for topic '%s'", attempt, topic)
            stats.malformed += 1
            stats.rejected += 1
            continue

        if not is_role_order_valid(chat):
            log.warning("Invalid role order on attempt %d for topic '%s'", attempt, topic)
            stats.malformed += 1
            stats.rejected += 1
            continue

        issues = validate_structure(chat, chat_id=0)
        if issues:
            log.warning(
                "Structure validation failed on attempt %d: %s",
                attempt,
                [i.reason for i in issues],
            )
            stats.malformed += 1
            stats.rejected += 1
            continue

        violation = check_safety(chat, chat_id=0)
        if violation:
            log.warning(
                "Safety check failed on attempt %d: %s -> %s",
                attempt,
                violation.violations,
                violation.matched_phrases,
            )
            stats.safety_rejected += 1
            stats.rejected += 1
            continue

        stats.accepted += 1
        return chat

    return None


def run_generation(topic: str, num: int, output_path: Path) -> Stats:
    provider = _get_provider()
    log.info("Using LLM provider: %s", provider)

    stats = Stats(requested=num)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("a", encoding="utf-8") as f:
        while stats.accepted < num:
            chat = generate_one(topic, provider, stats)
            if chat is not None:
                f.write(json.dumps(chat, ensure_ascii=False) + "\n")
                f.flush()
                log.info("Accepted chat %d/%d for topic '%s'", stats.accepted, num, topic)
            else:
                log.error(
                    "Failed to generate a valid chat for topic '%s' after %d retries; "
                    "moving to next attempt.",
                    topic,
                    MAX_RETRIES,
                )

    return stats


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vedaz astrologer chat generator")
    parser.add_argument("--topic", type=str, required=True, help="Topic for chat generation")
    parser.add_argument("--num", type=int, default=10, help="Number of valid chats to generate")
    parser.add_argument(
        "--output", type=Path, default=Path("../data/generated_chats.jsonl"), help="Output .jsonl path"
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    stats = run_generation(topic=args.topic, num=args.num, output_path=args.output)
    stats.print_summary()


if __name__ == "__main__":
    main()