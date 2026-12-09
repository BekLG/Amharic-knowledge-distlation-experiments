# Teacher answer cleanup for pilot v2

Keep Ethiopian history in the training mix. Of the 28 training answers tagged
`ethiopia_culture/history` in pilot v1, this pass corrected 10 and excluded
two. The remaining 26 include three noted for follow-up. This count covers
the tagged subset. History questions also appear under other categories.

| Observed issue | Pilot v2 decision |
| --- | --- |
| The 1966 Ethiopian-calendar revolution was answered as the Chinese Cultural Revolution. | Explain the Ethiopian revolution and label both calendars when dating Haile Selassie's deposition. |
| The first Djibouti railway was described as the modern railway. | Date construction of the original line to 1897–1917 and explain its connection to the port. |
| Karamara was described as an 1896 war against France. | Place Karamara in the 1977–78 Ogaden War between Ethiopia and Somalia. |
| The Maqdala answer gave the wrong year and sequence, while the Lalibela answer called the king Libanos. | Replace both with short accounts, identifying religious tradition explicitly where relevant. |
| Two answers used unsupported artist examples or a garbled description of Harar's trade routes. | Exclude the two targets from training. |

Across all categories, the [decision ledger](decisions.csv) records 20
corrections, 119 exclusions and six follow-up flags. Exclusions include 101
answers with unrequested script in Amharic prose and 18 answers with material
content or instruction-following problems. The targeted corrections also fix
two responses that wrongly inferred a crisis from a request for confidence
advice and two that reversed the source meaning in a summary or translation.

The downloaded error spreadsheet contained 181 findings for 180 unique
training IDs. All excerpts matched the corresponding pilot-v1 answer after
whitespace normalization. The spreadsheet combines targeted manual review
with automated screening. Its category counts cannot estimate error rates,
and the cleanup does not certify the remaining answers. An independent
foreign-script scan covered all 4,947 training answers. Legitimate Greek
mathematical notation was kept. The ledger contains the full prior-answer
hash for each decision, the reason, the evidence and any replacement text.
Corrections are assistant-authored and have not received native-speaker review.

The six follow-up flags cover four previously accepted native spot checks
(Aksum trade, Ezana, stay-at-home work advice and a corrupted rainbow color),
the historical explanation of Negash Mosque, and a held-out answer about
Ethiopian press history. The held-out press-history reference should receive
source review before interpreting that answer as factual ground truth.

## Rebuild and use the snapshot

Run the following from the repository root.

```bash
python3 -m data_prep.apply_teacher_cleanup --out outputs/bakeoff/pilot-v2
python3 -m students.data freeze --dataset outputs/bakeoff/pilot-v2 \
  --out outputs/bakeoff/frozen-v2
python3 -m students.data audit --dataset outputs/bakeoff/frozen-v2
```

Pilot v2 has 4,828 training conversations across all 17 categories, with
4,345 training IDs and 483 validation IDs after the seeded split. The
300 evaluation prompts, 299 reference answers, original teacher outputs and
native spot-check sheet match pilot v1 byte for byte. The frozen-v2 manifest
SHA-256 is
`cef48c49725a2e1540866f844e295eafdd922dd61fdff01abd3c13e42ac75a52`.

For Gemma training on v2, follow the [Gemma run guide](../../../docs/RUN_gemma_v2.md)
and [notebook](../../../students/kaggle_gemma_v2.ipynb). The earlier Kaggle notebook that
reuses the v1 Llama smoke report and its evaluation sidecars is tied to the
v1 manifest and split. For a comparison of model choices with the training data
held fixed, train both students on the same snapshot.
