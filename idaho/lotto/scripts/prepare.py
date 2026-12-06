"""Validate UTF-8 chat JSONL and split without crossing source groups."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random


def messages_from(row):
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        raise ValueError("expected an object with a messages array")
    messages = []
    for entry in row["messages"]:
        if not isinstance(entry, dict):
            raise ValueError("each message must be an object")
        role, content = entry.get("role"), entry.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError("role must be system, user, or assistant")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content must be a nonempty string")
        messages.append(dict(role=role, content=content.strip()))
    roles = [item["role"] for item in messages]
    if roles[:1] == ["system"]:
        roles = roles[1:]
    if not roles or len(roles) % 2 or roles != ["user", "assistant"] * (len(roles) // 2):
        raise ValueError("expected optional system then alternating user/assistant pairs")
    return messages


def load_groups(path):
    groups, seen = defaultdict(list), {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                messages = messages_from(row)
                key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
                source = row.get("group")
                if source is not None and (not isinstance(source, str) or not source.strip()):
                    raise ValueError("group must be a nonempty string")
                group = ("source", source.strip()) if source is not None else ("record", key)
                if key in seen:
                    if seen[key] != group:
                        raise ValueError("duplicate conversation across different groups")
                    continue
                seen[key] = group
                groups[group].append({"messages": messages})
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if len(seen) < 10 or len(groups) < 3:
        raise ValueError("need at least 10 unique conversations across at least 3 groups")
    return groups


def prepare(source, output, seed):
    groups = load_groups(source)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = max(1, len(keys) // 10)
    splits = {"train": keys[2*n:], "valid": keys[:n], "test": keys[n:2*n]}
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    for split, members in splits.items():
        rows = [row for key in members for row in groups[key]]
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[split] = {"rows": len(rows), "groups": len(members)}
    manifest = {"seed": seed, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "splits": counts}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new directory")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.source, args.out, args.seed), indent=2))
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
