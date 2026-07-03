"""
prepare_data.py
---------------
Reads Chat_Data_for_assessment_of_applicants.json and
2_five_training_conversations.jsonl, validates each example,
and merges everything into train.jsonl.

Supports:
  - JSONL (one JSON object per line)
  - A JSON array  ([ {...}, {...} ])
  - A file that is a mix of single-line JSONL objects followed by
    multi-line JSON objects separated by commas / alone on a line.
"""

import json
import sys
import re
import io
from pathlib import Path

# Fix Windows console Unicode encoding
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# ── File paths ────────────────────────────────────────────────────────────────
SRC_JSON  = Path("Chat Data for assessment of applicants.json")
SRC_JSONL = Path("2_five_training_conversations.jsonl")
OUT_FILE  = Path("train.jsonl")

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_mixed_file(filepath: Path) -> list[dict]:
    """
    Robustly load a file that may contain:
      • A JSON array
      • Plain JSONL (one object per line)
      • A mix of single-line and multi-line JSON objects
        (the format in Chat_Data…json lines 1-5 are JSONL, then the
         rest is a series of bare objects that need wrapping)
    """
    raw = filepath.read_text(encoding="utf-8")

    # ── Try 1: plain JSON array ────────────────────────────────────────────
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            data = json.loads(stripped)
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

    # ── Try 2: line-by-line JSONL ──────────────────────────────────────────
    records = []
    lines   = raw.splitlines()
    failed  = []
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            failed.append((i, line))

    if records and not failed:
        return records

    # ── Try 3: treat whole file as a sequence of top-level JSON objects ────
    # Wrap in array brackets and try to parse.  Many such files just need
    # commas normalised and outer brackets added.
    attempt = "[" + stripped.rstrip(",").rstrip() + "]"
    # Remove trailing commas before ] or }
    attempt = re.sub(r",\s*([\]}])", r"\1", attempt)
    try:
        data = json.loads(attempt)
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
    except json.JSONDecodeError:
        pass

    # ── Try 4: streaming decoder – collect whatever parsed successfully ─────
    print(f"  [WARN] Falling back to streaming decoder for {filepath.name}")
    decoder = json.JSONDecoder()
    pos     = 0
    records = []
    raw_clean = raw.strip()
    while pos < len(raw_clean):
        # skip whitespace and commas between objects
        while pos < len(raw_clean) and raw_clean[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(raw_clean):
            break
        try:
            obj, end_pos = decoder.raw_decode(raw_clean, pos)
            if isinstance(obj, dict):
                records.append(obj)
            elif isinstance(obj, list):
                records.extend([x for x in obj if isinstance(x, dict)])
            pos = end_pos
        except json.JSONDecodeError as e:
            print(f"    Skipping unparseable token at pos {pos}: {e}")
            pos += 1   # skip one char and retry

    return records


def validate(record: dict, source: str) -> bool:
    """
    Return True only if record has a 'messages' list with
    at least one 'user' turn and one 'assistant' turn.
    """
    msgs = record.get("messages")
    if not isinstance(msgs, list) or len(msgs) == 0:
        print(f"    SKIP ({source}): missing or empty 'messages' list")
        return False
    roles = {m.get("role") for m in msgs if isinstance(m, dict)}
    if "user" not in roles:
        print(f"    SKIP ({source}): no 'user' turn found")
        return False
    if "assistant" not in roles:
        print(f"    SKIP ({source}): no 'assistant' turn found")
        return False
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    all_records = []

    for filepath in [SRC_JSON, SRC_JSONL]:
        if not filepath.exists():
            print(f"ERROR: {filepath} not found – aborting.")
            sys.exit(1)

        print(f"\nLoading {filepath.name} …")
        raw_records = load_mixed_file(filepath)
        print(f"  Parsed {len(raw_records)} raw objects")

        valid = []
        for rec in raw_records:
            if validate(rec, filepath.name):
                # Keep only the 'messages' key for training (drop id/tags etc.)
                clean = {"messages": rec["messages"]}
                valid.append(clean)

        print(f"  [OK] {len(valid)} valid examples kept")
        all_records.extend(valid)

    # De-duplicate on serialised messages content
    seen   = set()
    unique = []
    for rec in all_records:
        key = json.dumps(rec["messages"], ensure_ascii=False, sort_keys=True)
        if key not in seen:
            seen.add(key)
            unique.append(rec)

    dupes = len(all_records) - len(unique)
    if dupes:
        print(f"  [WARN] Removed {dupes} duplicate example(s)")

    # Write output
    with OUT_FILE.open("w", encoding="utf-8") as f:
        for rec in unique:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n{'='*55}")
    print(f"  Total examples written to {OUT_FILE}: {len(unique)}")
    print(f"    ↳ From Chat_Data…json       : original dataset")
    print(f"    ↳ From 2_five_training…jsonl: 5 new conversations")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
