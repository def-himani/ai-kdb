# Findings report: ingest of LIBERO-Plus (Submission 2)

Paper: *LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models*, arXiv 2510.13626.
Ingested once, with `kdb ingest kdb/papers/2510.13626.pdf --final`, on the Submission 1 kDB.

| | Submission 1 | Submission 2 |
|---|---|---|
| git | tag `submission-1` (7df0407) | this commit |
| lake snapshot / export | 201 / `def-himani-201` | 208 / `def-himani-208` |
| papers, models, datasets | 30, 88, 77 | 31, 89, 78 |
| trained_on, results, contested | 45, 163, 4 | 45, 167, 4 |
| `okf-validate`, `okf-ground` | 0 errors, 0 warnings | 0 errors, 0 warnings |

Sources: `logs/final.log`, `logs/diff.log` (`okf-diff --snapshots 201 208`), `logs/diffgit.log`
(`okf-diff --git submission-1 HEAD`), `logs/peek.log`.

## Rows that changed (`okf-diff --snapshots 201 208`: 10 changes, all from logged actions)

| Change | Row | Why |
|---|---|---|
| added | `papers/2510.13626` | the paper itself |
| added | `kdb.media` 661de08e… | the PDF registered (`RegisterMedia`) |
| added | `kdb.media` abab0aba… | the annotated copy with this ingest's highlights |
| added | `models/openvla-oft-mixed-fine-tuned` | the paper's own method: OpenVLA-OFT fine-tuned on the LIBERO-Plus mixed perturbation data. A new row, not merged with OpenVLA-OFT, because it is a differently trained model |
| added | `datasets/libero-plus-training-dataset` | the generalized training data the paper builds from its perturbations |
| added | `results/2510.13626/table-2/overall/success-rate` | OpenVLA-OFT (mixed fine-tuned), LIBERO-Plus, overall: **79.6%** (p.8) |
| added | `results/2510.13626/table-2/camera-viewpoint/success-rate` | same model, camera-viewpoint perturbation: **92.8%** (p.8) |
| added | `results/2510.13626/table-2/sensor-noise/success-rate` | same model, sensor-noise perturbation: **89.3%** (p.8) |
| added | `results/2510.13626/table-2/object-layout/success-rate` | same model, object-layout perturbation: **77.6%** (p.8) |
| changed | `trained_on/nora/open-x-embodiment` | an existing row that this ingest re-wrote when it extracted NORA's training on Open X-Embodiment again (NORA is one of the models LIBERO-Plus evaluates). `okf-diff` reports the row as changed without listing fields; the write is a patch, so no other row is touched |

No other row moved: no model, dataset, result or contested row of the 30 earlier papers changed.

## Pages that changed (`okf-diff --git submission-1 HEAD`)

Only `kdb/annotated/2510.13626.pdf` changed: it gained the highlights of every quote and table value
cited above. The original `kdb/papers/2510.13626.pdf` is unchanged. The other 115 pages are unchanged:
the ingest proposed no new ontology term, because the paper's seven perturbation categories (camera viewpoint,
robot initial state, language instruction, light conditions, background texture, sensor noise, object layout)
are already terms of the seed `robotics` ontology.

## Claims the new paper contradicts or supersedes

LIBERO-Plus re-evaluates models whose LIBERO scores earlier papers report (for example, fine-tuned OpenVLA at
76.5% average in 2406.09246). Its central finding supersedes the reading of those scores as robustness: under
controlled perturbations in seven dimensions, models show "extreme sensitivity" to camera viewpoints and robot
initial states, "with performance dropping from 95% to below 30% under modest perturbations" (abstract, p.1), and they
largely ignore the language instruction (Findings 6 to 8, pp.5–6).

These are **not recorded as contested rows**, and that is correct under the kDB's rules: a `contested` row is
written only when two papers report different numbers under the *same* conditions (model, benchmark, suite,
task, robot, perturbation, metric family). LIBERO-Plus results carry a perturbation term and the LIBERO-Plus
benchmark, so they do not share conditions with any earlier LIBERO row. The 4 contested rows in the kDB are
unchanged from Submission 1. They are disagreements between earlier papers on LIBERO (for example,
fine-tuned OpenVLA's average success rate: 76.5% in 2406.09246 against 70.6% in 2412.10345).

## Known limits of this ingest

- **Coverage.** The agent captured the paper's own method (Table 2, stated in the text of p.8), but not the
  per-model robustness tables that compare OpenVLA, OpenVLA-OFT, π0, NORA, UniVLA and WorldVLA under each
  perturbation. Many of the pages with those numbers are figures (bar charts), which the agent is instructed not
  to read numbers from. A question such as "how does OpenVLA do on LIBERO-Plus under camera perturbations" is
  therefore answered with the mixed fine-tuned OpenVLA-OFT only, or refused.
- **Page 18** of the paper was skipped after the model exceeded its per-chunk request limit.

## How Submission 1 was corrected before this ingest

Before running this ingest, a read-only check (`scripts/check_rows.py`) tested whether each result's table
value is printed on the same line as its model. It found **12 misaligned cells** that grounding cannot catch,
because every value was on its cited page:

- 2406.09246, Table 12 (LIBERO-Object): Diffusion Policy and OpenVLA had each other's values (88.4 / 92.5).
- 2412.14058, Extended Table 2 (CALVIN): HULC had RT-1's row and RT-1 had Voltron's row, 5 values each.

The reader was changed so that a table value must sit on its row label's line (a general rule, in
`kdbagent/rows.py`). Submission 1 was then rebuilt from the papers (`run.sh reset`, `all`, `terms`, `again`).
All 12 rows were dropped, and the 4 contested rows they had produced disappeared with them. The rebuilt
Submission 1 (tag `submission-1`, export `def-himani-201`) holds no row citing 2510.13626. LIBERO-Plus was
then ingested once, as described above.
