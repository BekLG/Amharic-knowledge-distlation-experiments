# Reviewed pilot v1

Yared completed all 100 native-speaker spot checks: 95 accepted, 5 rejected.
The five rejected training conversations were excluded without changing any
retained conversation, evaluation prompt or reference. Their IDs, reviewed answer
hashes, reviewer and exclusion reasons are in [removed.csv](removed.csv).
The original review sheet is copied byte for byte, including every `no` decision.

This version contains 4,947 training conversations, 299 held-out teacher
references and all 300 evaluation prompts. There are 15 total exclusions,
including the 10 earlier exclusions. All queue decisions and dispositions are
complete. [preparation.json](preparation.json) records the original input hashes.

The audit accepts a native-review `no` only when the answer is absent from the
accepted data and has a matching training teacher ID, an explicit queue `no`, a
documented excluded disposition and the reviewed answer hash. At least 100
completed spot checks remain required; excluded answers are never relabelled as
approved.

## Rebuild and verify

The repository includes the [pilot build script](../../../data_prep/resolve_spot_checks.py),
the [freeze command](../../../students/data.py), and the [original frozen snapshot](../../../outputs/bakeoff/frozen-v1).
Run from the repository root with Python 3.11 or newer. Rebuild the reviewed pilot
and frozen snapshot in a temporary directory and compare them with the checked-in files.

```bash
scratch=$(mktemp -d)
python3 -m data_prep.resolve_spot_checks --source data/sft --out "$scratch/pilot-v1"
diff -r -x README.md data/sft/pilot-v1 "$scratch/pilot-v1"
python3 -m students.data freeze --dataset data/sft/pilot-v1 --out "$scratch/frozen-v1"
diff -r outputs/bakeoff/frozen-v1 "$scratch/frozen-v1"
```

The freeze command uses the repository-relative pilot path because the manifest
records its input paths. Both comparisons should produce no output. To audit and
verify the checked-in snapshot directly:

```bash
python3 -m students.data audit --dataset outputs/bakeoff/frozen-v1
python3 -c "from students.data import load_frozen; load_frozen('outputs/bakeoff/frozen-v1'); print('Frozen hashes and split verified')"
```

The [seed-42 category-stratified split](../../../outputs/bakeoff/frozen-v1/split.json)
has 4,452 training IDs and 495 validation IDs. The [manifest](../../../outputs/bakeoff/frozen-v1/manifest.json)
records SHA-256 hashes for nine data and review inputs, the removal ledger,
the preparation record and the split.

The first Llama run completed preflight, smoke/resume, training and automated
evaluation using this snapshot. Blind human review and deployment remain pending;
see the [experiment log](../../../experiments/LOG.md).
