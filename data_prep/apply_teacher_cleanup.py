"""Build the revised training targets from pilot v1 and a hash-bound decisions file."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from students.data import read_csv, read_jsonl, sha256, write_csv, write_json


BASE = Path("data/sft/pilot-v1")
DECISIONS = Path("data/sft/teacher-cleanup/decisions.csv")


def build(source, ledger, output):
    training_path = source / "sft_train.jsonl"
    training = {row["id"]: row for row in read_jsonl(training_path)}
    references = {row["id"]: row for row in read_jsonl(source / "eval_teacher.jsonl")}
    raw = {row["id"]: row for row in read_jsonl(source / "teacher_outputs.jsonl")}
    queue = {row["id"]: row for row in read_csv(source / "review_queue.csv")}
    dispositions = {row["id"]: row for row in read_csv(source / "rejected_dispositions.csv")}
    spot_ids = {row["id"] for row in read_csv(source / "spot_check.csv")}
    decisions = {row["id"]: row for row in read_csv(ledger)}
    targets = training | references
    for rid, decision in decisions.items():
        action = decision["action"]
        replacement = decision["replacement"]
        if (action not in {"correct", "exclude", "review"} or
                not decision["reason"].strip() or not decision["evidence"].strip() or
                (action == "correct") != bool(replacement.strip())):
            raise ValueError(f"Invalid cleanup decision for {rid}")
        target = targets.get(rid)
        if target is None:
            raise ValueError(f"Cleanup target is absent from pilot v1: {rid}")
        answer = target["messages"][-1]["content"]
        if hashlib.sha256(answer.encode()).hexdigest() != decision["answer_sha256"]:
            raise ValueError(f"Cleanup decision refers to a different answer: {rid}")
        if action != "review" and (rid not in training or rid in spot_ids):
            raise ValueError(f"Only training rows outside the earlier native spot check can be modified: {rid}")
        if action == "correct" and (replacement != replacement.strip() or replacement == answer):
            raise ValueError(f"Expected a new, complete replacement answer: {rid}")

    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        revised = Path(scratch) / "pilot"
        revised.mkdir()
        for name in ("eval_teacher.jsonl", "pilot_eval.jsonl", "rejected.jsonl", "spot_check.csv",
                     "teacher_outputs.jsonl", "math_answers.csv", "removed.csv"):
            shutil.copyfile(source / name, revised / name)

        with training_path.open("rb") as original, (revised / training_path.name).open("wb") as out:
            for line in original:
                if not line.strip():
                    out.write(line)
                    continue
                row = json.loads(line)
                rid = row["id"]
                change = decisions.get(rid)
                if change is None or change["action"] == "review":
                    out.write(line)
                    continue

                action = change["action"]
                reason = change["reason"]
                replacement = change["replacement"]
                note = f"Teacher cleanup: {reason} Evidence: {change['evidence']}"
                entry = queue.setdefault(rid, {
                    "id": rid, "split": "train", "category": row["category"],
                    "reason": "teacher_answer_cleanup", "prompt": row["messages"][0]["content"],
                    "response": raw[rid]["response"], "math_expected": "", "notes": "",
                })
                entry.update(decision_keep_yes_no="yes" if replacement else "no", fixed_response=replacement,
                             notes=" ".join(filter(None, (entry["notes"], note))))
                if action == "exclude" or rid in dispositions:
                    previous = dispositions.get(rid, {}).get("notes", "")
                    dispositions[rid] = {
                        "id": rid, "disposition": "excluded" if action == "exclude" else "corrected",
                        "notes": " ".join(filter(None, (previous, note))),
                    }
                if replacement:
                    row["messages"][-1]["content"] = replacement
                    out.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))

        write_csv(revised / "review_queue.csv", queue.values(), list(next(iter(queue.values()))))
        write_csv(revised / "rejected_dispositions.csv", dispositions.values(), ["id", "disposition", "notes"])
        write_json(revised / "preparation.json", {
            "source": str(source), "source_training_sha256": sha256(training_path),
            "source_preparation_sha256": sha256(source / "preparation.json"),
            "decisions_sha256": sha256(ledger), "actions": dict(Counter(r["action"] for r in decisions.values())),
        })
        revised.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE)
    parser.add_argument("--decisions", type=Path, default=DECISIONS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.decisions, args.out)


if __name__ == "__main__":
    main()
