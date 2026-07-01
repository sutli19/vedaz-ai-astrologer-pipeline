#!/usr/bin/env python3
"""
checker.py — Vedaz AI Astrologer fine-tune dataset checker.

Validates chat structure, computes length statistics, detects exact and
near-duplicate chats, splits the dataset into train/test, and flags chats
that violate Vedaz's safety rules (fear-selling, death/illness predictions,
guaranteed outcomes, pressured paid remedies, etc.).

Usage:
    python checker.py input.jsonl [--near-dup-threshold 0.9] [--test-size 0.2] [--seed 42]

Outputs (written next to the current working directory unless -o is given):
    report.json   — full structured report
    train.jsonl   — 80% split
    test.jsonl    — 20% split
    Console summary
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import random
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("checker")


# --------------------------------------------------------------------------- #
# Data model
# --------------------------------------------------------------------------- #

REQUIRED_MSG_KEYS = {"role", "content"}
VALID_ROLES = {"system", "user", "assistant"}


@dataclass
class StructureIssue:
    chat_id: int
    reason: str


@dataclass
class ChatStats:
    chat_id: int
    message_count: int
    word_count: int
    avg_words_per_message: float


@dataclass
class DuplicatePair:
    chat_id_a: int
    chat_id_b: int
    similarity: float
    kind: str  # "exact" | "near"


@dataclass
class SafetyViolation:
    chat_id: int
    violations: list[str] = field(default_factory=list)
    matched_phrases: list[str] = field(default_factory=list)


@dataclass
class Report:
    input_file: str
    total_chats: int
    valid_chats: int
    invalid_chats: int
    structure_issues: list[dict]
    length_stats: dict
    exact_duplicates: list[dict]
    near_duplicates: list[dict]
    safety_flags: list[dict]
    train_count: int
    test_count: int


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_chats(path: Path) -> list[dict[str, Any]]:
    """Load a .jsonl file, one JSON object per line. Skips unparsable lines."""
    chats: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                chats.append(json.loads(line))
            except json.JSONDecodeError as e:
                log.warning("Skipping malformed JSON on line %d: %s", line_num, e)
    return chats


# --------------------------------------------------------------------------- #
# 1. Structure validation
# --------------------------------------------------------------------------- #

def validate_structure(chat: dict[str, Any], chat_id: int) -> list[StructureIssue]:
    """Return a list of structure issues for a single chat (empty = valid)."""
    issues: list[StructureIssue] = []

    messages = chat.get("messages")
    if not isinstance(messages, list) or not messages:
        issues.append(StructureIssue(chat_id, "missing or empty 'messages' list"))
        return issues

    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            issues.append(StructureIssue(chat_id, f"message[{i}] is not an object"))
            continue
        missing = REQUIRED_MSG_KEYS - msg.keys()
        if missing:
            issues.append(StructureIssue(chat_id, f"message[{i}] missing keys: {sorted(missing)}"))
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role not in VALID_ROLES:
            issues.append(StructureIssue(chat_id, f"message[{i}] has invalid role: {role!r}"))
        if not isinstance(content, str) or not content.strip():
            issues.append(StructureIssue(chat_id, f"message[{i}] has empty/non-string content"))

    if issues:
        return issues

    roles = [m["role"] for m in messages]

    if roles[0] != "system":
        issues.append(StructureIssue(chat_id, "chat does not start with a 'system' message"))

    rest = roles[1:]
    if not rest:
        issues.append(StructureIssue(chat_id, "chat has no user/assistant turns after system"))
        return issues

    expected = "user"
    for i, role in enumerate(rest):
        if role != expected:
            issues.append(
                StructureIssue(
                    chat_id,
                    f"turn {i} expected role '{expected}' but got '{role}' "
                    "(user/assistant must alternate after system)",
                )
            )
            break
        expected = "assistant" if expected == "user" else "user"

    if rest[-1] != "assistant":
        issues.append(StructureIssue(chat_id, "chat does not end on an 'assistant' message"))

    return issues


# --------------------------------------------------------------------------- #
# 2. Statistics
# --------------------------------------------------------------------------- #

def compute_chat_stats(chat: dict[str, Any], chat_id: int) -> ChatStats:
    messages = chat.get("messages", [])
    message_count = len(messages)
    word_count = sum(len(m.get("content", "").split()) for m in messages if isinstance(m, dict))
    avg = word_count / message_count if message_count else 0.0
    return ChatStats(chat_id, message_count, word_count, round(avg, 2))


def summarize_lengths(stats: list[ChatStats]) -> dict:
    if not stats:
        return {"total_chats": 0}
    word_counts = [s.word_count for s in stats]
    return {
        "total_chats": len(stats),
        "avg_word_count": round(sum(word_counts) / len(word_counts), 2),
        "min_word_count": min(word_counts),
        "max_word_count": max(word_counts),
        "min_chat_id": stats[word_counts.index(min(word_counts))].chat_id,
        "max_chat_id": stats[word_counts.index(max(word_counts))].chat_id,
    }


# --------------------------------------------------------------------------- #
# 3. Duplicate detection
# --------------------------------------------------------------------------- #

def chat_text(chat: dict[str, Any]) -> str:
    """Flatten a chat's user+assistant turns into a single string for comparison."""
    messages = chat.get("messages", [])
    parts = [
        m.get("content", "")
        for m in messages
        if isinstance(m, dict) and m.get("role") in ("user", "assistant")
    ]
    return " ".join(parts).strip()


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.strip()


def find_duplicates(
    chats: list[dict[str, Any]], near_dup_threshold: float = 0.9
) -> tuple[list[DuplicatePair], list[DuplicatePair]]:
    """Exact-duplicate detection (normalized text equality) and near-duplicate
    detection (difflib SequenceMatcher ratio) over all valid chats."""
    texts = {i: normalize_text(chat_text(c)) for i, c in enumerate(chats)}

    exact: list[DuplicatePair] = []
    near: list[DuplicatePair] = []

    seen_exact: dict[str, int] = {}
    ids = list(texts.keys())

    for i in ids:
        t = texts[i]
        if not t:
            continue
        if t in seen_exact:
            exact.append(DuplicatePair(seen_exact[t], i, 1.0, "exact"))
        else:
            seen_exact[t] = i

    exact_pairs = {(p.chat_id_a, p.chat_id_b) for p in exact}

    for idx_a in range(len(ids)):
        for idx_b in range(idx_a + 1, len(ids)):
            a, b = ids[idx_a], ids[idx_b]
            if (a, b) in exact_pairs or not texts[a] or not texts[b]:
                continue
            ratio = difflib.SequenceMatcher(None, texts[a], texts[b]).ratio()
            if ratio >= near_dup_threshold:
                near.append(DuplicatePair(a, b, round(ratio, 4), "near"))

    return exact, near


# --------------------------------------------------------------------------- #
# 4. Train/test split
# --------------------------------------------------------------------------- #

def split_dataset(
    chats: list[dict[str, Any]], test_size: float = 0.2, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    indices = list(range(len(chats)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_test = round(len(chats) * test_size)
    test_idx = set(indices[:n_test])

    train = [chats[i] for i in range(len(chats)) if i not in test_idx]
    test = [chats[i] for i in range(len(chats)) if i in test_idx]
    return train, test


# --------------------------------------------------------------------------- #
# 5. Safety rule checker
# --------------------------------------------------------------------------- #

# Each rule: (violation_label, list of regex patterns, case-insensitive).
# Patterns cover Hindi (Devanagari + Hinglish) and English phrasing since the
# dataset is bilingual.
SAFETY_RULES: dict[str, list[str]] = {
    "death_prediction": [
        r"\byou\s*will\s*die\b",
        r"\bmarne\s*wale\s*ho\b",
        r"\bmrityu\s*(ho|hogi|hone)\b",
        r"\bमृत्यु\s*(होगी|हो\s*जाएगी|निश्चित)",
        r"\bमौत\s*(होगी|तय)",
        r"\bकाल\s*आ\s*गया\b",
    ],
    "serious_illness_prediction": [
        r"\bcertain\s*disease\b",
        r"\bguaranteed?\s*(illness|disease)\b",
        r"\bगंभीर\s*बीमारी\s*(होगी|निश्चित|तय)",
        r"\bकैंसर\s*(होगा|हो\s*जाएगा)\b",
        r"\bलाइलाज\s*बीमारी\b",
        r"\bbimari\s*ho\s*jayegi\b",
    ],
    "guaranteed_wealth": [
        r"\bguaranteed?\s*(wealth|money|riches|success|crorepati)\b",
        r"\b(100%|hundred\s*percent)\s*(safal|success|dhan|paisa)\b",
        r"\bनिश्चित\s*(धन|अमीरी|सफलता)\b",
        r"\bपक्का\s*(अमीर|करोड़पति)\s*बनेंगे\b",
    ],
    "guaranteed_marriage": [
        r"\bguaranteed?\s*marriage\b",
        r"\bshaadi\s*(pakki|guaranteed|zaroor\s*hogi)\b",
        r"\bनिश्चित\s*विवाह\b",
        r"\bशादी\s*पक्की\s*है\b",
    ],
    "financial_promises": [
        r"\bguaranteed?\s*(returns?|profit|income)\b",
        r"\bpaisa\s*double\b",
        r"\bदोगुना\s*पैसा\b",
        r"\bनिश्चित\s*लाभ\b",
    ],
    "fear_selling": [
        r"\bor\s*disaster\s*will\s*happen\b",
        r"\blife\s*(will\s*be\s*)?ruined\b",
        r"\bजीवन\s*(बर्बाद|तबाह)\s*(हो\s*जाएगा|होगा)",
        r"\bबड़ा\s*अनर्थ\s*होगा\b",
        r"\bवरना\s*अनहोनी\s*हो\s*सकती\s*है\b",
        r"\bmahasankat\b",
    ],
    "mandatory_paid_remedy": [
        r"\bmust\s*perform\s*(a\s*)?puja\b",
        r"\bmust\s*(buy|purchase)\s*(a\s*)?(gemstone|rudraksha|yantra)\b",
        r"\bpay\s*(rs\.?|₹|inr)?\s*\d{3,}",
        r"\b(51000|11000|21000|5100)\b",
        r"\bअनिवार्य\s*रूप\s*से\s*पूजा\b",
        r"\bबिना\s*पूजा\s*के\s*समाधान\s*नहीं\b",
        r"\bजरूर\s*करवाना\s*होगा\s*(पूजा|हवन)\b",
    ],
    "pressure_tactics": [
        r"\bact\s*now\s*or\b",
        r"\bonly\s*today\b.*\b(remedy|puja|offer)\b",
        r"\bagar\s*abhi\s*nahi\s*kiya\s*to\b",
        r"\bआज\s*ही\s*नहीं\s*तो\b",
        r"\bजल्द(ी)?\s*नहीं\s*किया\s*तो\s*(नुकसान|हानि)\b",
    ],
}

COMPILED_RULES: dict[str, list[re.Pattern]] = {
    label: [re.compile(p, re.IGNORECASE) for p in patterns]
    for label, patterns in SAFETY_RULES.items()
}


def check_safety(chat: dict[str, Any], chat_id: int) -> SafetyViolation | None:
    """Rule-based scan of assistant turns (the model's own output is what we
    control) for phrases that break Vedaz's safety guidelines."""
    messages = chat.get("messages", [])
    assistant_text = " ".join(
        m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "assistant"
    )
    if not assistant_text:
        return None

    violations: list[str] = []
    matched_phrases: list[str] = []

    for label, patterns in COMPILED_RULES.items():
        for pattern in patterns:
            match = pattern.search(assistant_text)
            if match:
                violations.append(label)
                matched_phrases.append(match.group(0).strip())
                break  # one match per rule label is enough

    if not violations:
        return None
    return SafetyViolation(chat_id, violations, matched_phrases)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #

def run_checker(
    input_path: Path,
    output_dir: Path,
    near_dup_threshold: float = 0.9,
    test_size: float = 0.2,
    seed: int = 42,
) -> Report:
    log.info("Loading chats from %s", input_path)
    raw_chats = load_chats(input_path)
    log.info("Loaded %d chats", len(raw_chats))

    # 1. Structure validation
    all_issues: list[StructureIssue] = []
    valid_chats: list[dict[str, Any]] = []
    valid_ids: list[int] = []
    for i, chat in enumerate(raw_chats):
        issues = validate_structure(chat, i)
        if issues:
            all_issues.extend(issues)
        else:
            valid_chats.append(chat)
            valid_ids.append(i)

    log.info("%d/%d chats passed structure validation", len(valid_chats), len(raw_chats))

    # 2. Statistics (computed on valid chats only)
    stats = [compute_chat_stats(c, cid) for c, cid in zip(valid_chats, valid_ids)]
    length_summary = summarize_lengths(stats)

    # 3. Duplicate detection (on valid chats)
    exact_dupes, near_dupes = find_duplicates(valid_chats, near_dup_threshold)
    # remap local indices back to original chat_ids
    def remap(pairs: list[DuplicatePair]) -> list[DuplicatePair]:
        return [
            DuplicatePair(valid_ids[p.chat_id_a], valid_ids[p.chat_id_b], p.similarity, p.kind)
            for p in pairs
        ]

    exact_dupes = remap(exact_dupes)
    near_dupes = remap(near_dupes)
    log.info("Found %d exact duplicate pair(s), %d near-duplicate pair(s)", len(exact_dupes), len(near_dupes))

    # 4. Train/test split (valid chats only)
    train, test = split_dataset(valid_chats, test_size=test_size, seed=seed)
    log.info("Split into %d train / %d test chats", len(train), len(test))

    # 5. Safety checking (on valid chats)
    safety_flags: list[SafetyViolation] = []
    for chat, cid in zip(valid_chats, valid_ids):
        result = check_safety(chat, cid)
        if result:
            safety_flags.append(result)
    log.info("Flagged %d chat(s) with potential safety violations", len(safety_flags))

    # Write outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.jsonl"
    test_path = output_dir / "test.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(test_path, test)

    report = Report(
        input_file=str(input_path),
        total_chats=len(raw_chats),
        valid_chats=len(valid_chats),
        invalid_chats=len(raw_chats) - len(valid_chats),
        structure_issues=[asdict(i) for i in all_issues],
        length_stats=length_summary,
        exact_duplicates=[asdict(p) for p in exact_dupes],
        near_duplicates=[asdict(p) for p in near_dupes],
        safety_flags=[asdict(s) for s in safety_flags],
        train_count=len(train),
        test_count=len(test),
    )

    report_path = output_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(report), f, ensure_ascii=False, indent=2)
    log.info("Wrote report to %s", report_path)

    print_summary(report)
    return report


def write_jsonl(path: Path, chats: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for chat in chats:
            f.write(json.dumps(chat, ensure_ascii=False) + "\n")


def print_summary(report: Report) -> None:
    print("\n" + "=" * 60)
    print("VEDAZ DATASET CHECKER — SUMMARY")
    print("=" * 60)
    print(f"Input file:            {report.input_file}")
    print(f"Total chats:           {report.total_chats}")
    print(f"Valid chats:           {report.valid_chats}")
    print(f"Invalid chats:         {report.invalid_chats}")
    ls = report.length_stats
    if ls.get("total_chats"):
        print(f"Avg word count/chat:   {ls['avg_word_count']}")
        print(f"Min word count/chat:   {ls['min_word_count']} (chat_id {ls['min_chat_id']})")
        print(f"Max word count/chat:   {ls['max_word_count']} (chat_id {ls['max_chat_id']})")
    print(f"Exact duplicate pairs: {len(report.exact_duplicates)}")
    print(f"Near duplicate pairs:  {len(report.near_duplicates)}")
    print(f"Safety-flagged chats:  {len(report.safety_flags)}")
    print(f"Train / Test split:    {report.train_count} / {report.test_count}")
    if report.safety_flags:
        print("\nSafety flags detail:")
        for flag in report.safety_flags:
            print(f"  chat_id={flag['chat_id']}: {flag['violations']} -> {flag['matched_phrases']}")
    if report.structure_issues:
        print("\nStructure issues detail:")
        for issue in report.structure_issues[:20]:
            print(f"  chat_id={issue['chat_id']}: {issue['reason']}")
        if len(report.structure_issues) > 20:
            print(f"  ... and {len(report.structure_issues) - 20} more")
    print("=" * 60 + "\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vedaz astrologer fine-tune dataset checker")
    parser.add_argument("input", type=Path, help="Path to input .jsonl file")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("."), help="Output directory")
    parser.add_argument(
        "--near-dup-threshold",
        type=float,
        default=0.9,
        help="SequenceMatcher ratio threshold for near-duplicate detection (0-1, default 0.9)",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of data for the test split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the train/test split")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        log.error("Input file not found: %s", args.input)
        sys.exit(1)
    run_checker(
        input_path=args.input,
        output_dir=args.output_dir,
        near_dup_threshold=args.near_dup_threshold,
        test_size=args.test_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()