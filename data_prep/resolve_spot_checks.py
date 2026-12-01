"""Create a new SFT version excluding answers rejected in native-speaker review.

Run from the repository root: python3 -m data_prep.resolve_spot_checks --out ...
The source dataset and the human spot-check sheet are never overwritten.
"""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

from students.data import audit, read_csv, write_csv, write_json


INPUTS = {
    "train": "sft_train.jsonl", "references": "eval_teacher.jsonl",
    "prompts": "pilot_eval.jsonl", "review": "review_queue.csv",
    "rejected": "rejected.jsonl", "teacher": "teacher_outputs.jsonl",
    "math": "math_answers.csv", "dispositions": "rejected_dispositions.csv",
    "spot_check": "spot_check.csv",
}


def dataset_args(directory):
    return argparse.Namespace(**{key: Path(directory) / name for key, name in INPUTS.items()})


def prepare(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError("Dataset version already exists; choose a new path, never overwrite")
    args = dataset_args(source)
    report, train, _ = audit(args)
    spot = read_csv(args.spot_check)
    if any(not r.get("reviewer", "").strip() or r.get("accepted_yes_no", "").strip().lower() not in {"yes", "no"} for r in spot):
        raise ValueError("Resolve incomplete native-speaker review before preparing exclusions")
    exclusions = {r["id"]: r for r in spot if r["accepted_yes_no"].strip().lower() == "no"}
    if not exclusions:
        raise ValueError("No rejected spot checks to resolve")
    expected_errors = {f"Incomplete/unresolved training spot check: {rid}" for rid in exclusions}
    if set(report["errors"]) != expected_errors:
        raise ValueError(f"Resolve other audit errors before preparing exclusions: {report['errors']}")
    accepted = {r["id"]: r for r in train}
    if not set(exclusions) <= set(accepted):
        raise ValueError("Every rejected spot check must refer to an accepted training answer")
    review = read_csv(args.review)
    triage = read_csv(args.dispositions)
    with args.review.open(encoding="utf-8-sig", newline="") as handle:
        review_fields = csv.DictReader(handle).fieldnames
    with args.dispositions.open(encoding="utf-8-sig", newline="") as handle:
        triage_fields = csv.DictReader(handle).fieldnames
    for field in ("id", "split", "category", "reason", "prompt", "response", "decision_keep_yes_no", "fixed_response", "notes"):
        if field not in review_fields:
            review_fields.append(field)
    review_map = {r["id"]: r for r in review}
    triage_map = {r["id"]: r for r in triage}
    removed = []
    for rid in sorted(exclusions):
        row, rejection = accepted[rid], exclusions[rid]
        reason = f"Excluded after native-speaker spot check: {rejection['reviewer']} marked this answer no."
        if rejection.get("notes", "").strip():
            reason += " " + rejection["notes"].strip()
        entry = review_map.get(rid)
        if entry is None:
            entry = {field: "" for field in review_fields}
            review.append(entry)
        entry.update(id=rid, split="train", category=row["category"], reason="native_spot_check_no",
                     prompt=row["messages"][0]["content"], response=row["messages"][-1]["content"],
                     decision_keep_yes_no="no", fixed_response="", notes=reason)
        disposition = triage_map.get(rid)
        if disposition is None:
            disposition = {field: "" for field in triage_fields}
            triage.append(disposition)
        disposition.update(id=rid, disposition="excluded", notes=reason)
        removed.append({"id": rid, "category": row["category"], "answer_sha256": rejection["answer_sha256"],
                        "reviewer": rejection["reviewer"], "reason": reason})
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        version = Path(scratch) / "version"
        version.mkdir()
        for key, name in INPUTS.items():
            if key not in {"train", "review", "dispositions"}:
                shutil.copyfile(source / name, version / name)
        # Preserve the exact bytes and ordering of every retained conversation.
        with args.train.open("rb") as original, (version / INPUTS["train"]).open("xb") as output:
            for line in original:
                if line.strip() and json.loads(line)["id"] in exclusions:
                    continue
                output.write(line)
        write_csv(version / INPUTS["review"], review, review_fields)
        write_csv(version / INPUTS["dispositions"], triage, triage_fields)
        write_csv(version / "removed.csv", removed, list(removed[0]))
        write_json(version / "preparation.json", {
            "command": "python3 -m data_prep.resolve_spot_checks",
            "source": str(source), "source_files": report["files"],
            "source_counts": report["counts"], "excluded_ids": sorted(exclusions),
            "reason": "Native-speaker no decisions; no replacement answers or approvals added.",
        })
        updated, _, _ = audit(dataset_args(version))
        if not updated["ready"]:
            raise ValueError(f"Prepared version failed audit: {updated['errors']}")
        # Refuse a concurrent source edit, including a spreadsheet save during preparation.
        final_source_report, _, _ = audit(args)
        if final_source_report["files"] != report["files"]:
            raise ValueError("Source dataset changed during preparation; retry from stable inputs")
        version.rename(destination)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/sft")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = prepare(args.source, args.out)
    print(json.dumps({"dataset": args.out, "ready": report["ready"], "counts": report["counts"],
                      "spot_check_decisions": report["spot_check_decisions"],
                      "excluded_spot_check_ids": report["excluded_spot_check_ids"]}, indent=2))


if __name__ == "__main__":
    main()
