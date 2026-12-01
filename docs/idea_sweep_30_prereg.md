# Thirty candidate implementation and experiment queue — 2026-11-15

The user authorized implementation and experiments for all thirty candidates,
with prioritization. Branch: codex/idea-sweep-30, base 06dfdfd6. No method is
assumed to be an A+B combination. Each numbered hypothesis retains its proposal
identity in scripts/idea_sweep/catalog.py. Existing frozen experiments remain
inputs; their sources and predictions are not edited.

Priority 0: 1,2,8,29. Priority 1: 4,6,9,10,13,16,17,19,25.
Priority 2: 7,11,12,15,18,20,21,22,24,30.
Priority 3: 3,5,14,23,26,27,28.

Every direction receives an actual screening experiment appropriate to its
mechanism. CPU correctness tests are not scientific evidence. Offline
answer-dependent teachers/oracles are never deployment results. If a required
annotation, identity gate, cost bound or mechanism check fails, preserve a
specific pending/HOLD/STOP status instead of substituting an unrelated proxy
or claiming the full method was trained. Model implementation and experiment
completion are independent fields in the thirty-row status ledger.

## Data

Original DocVQA/TextVQA/InfoVQA TRAIN images and human QA only. Input-only seeded
sampling, all human answer aliases/votes retained. Per dataset: dev2, fit48,
val12, discovery24, confirmation48 independent images/parents. Sources are
pinned released shards, not complete-corpus uniform samples. Exclude recorded
student fit/val/test/dev, old thirteen-set inputs and the latest regional
diagnostic by source bytes, RGB and available dHash; DocVQA additionally uses
the existing conservative source-parent exclusion union. Do not assert absence
from base-model pretraining or all possible duplicates. Confirmation is held
aside from optimization, teacher extraction, model selection and discovery.

For OCR structures use released OCR word/line coordinates as SILVER labels,
never call them human evidence annotations. Readability based on projected OCR
character height is only a silver surrogate and must be labeled accordingly.
Unverified arbitrary edits cannot stand in for irrelevant-field interventions.
Synthetic MCQs constructed from TRAIN QA are reported separately from native
MCQ benchmarks; no generated distractor is called a human verified negative.

## Native execution and controls

Qwen3-VL-8B-Instruct, validated native SDPA path, all three DeepStack streams,
stock text decoder and full-sequence spatial positions. Actual source/retained
token counts, indices and native audits are stored for every generation.
Greedy generation, normal EOS, max128; truncations stay in all denominators.
Exact K256 primary comparison. Rectangles use exact integer factors. Any
underfilled/other-budget comparison gets its own actual-budget label.

Input variants run the encoder on their real input grid. One-resize bicubic
versus legacy bicubic isolates resampling; Lanczos is a separate arm. Monotone
sampling requires uniform-strength-zero with the same interpolation as control.
Learned resizer requires its own differentiable bilinear identity control.
Existing bag seed11/23/37 all report; no picking a seed on test outcomes.
Training variants share fit inputs, optimizer updates, loss-matched newly
trained bag controls and validation-only checkpoint selection unless the idea
explicitly studies sample acquisition. The initial active-sampling diagnostic
matches label count, retains random coverage and reports the actual teacher
seconds of each roster. It does not establish a fixed-teacher-time benefit.
Distinct-budget teachers are needed to substantiate
non-nested ranking, otherwise label the run a nested-teacher control.

## Stages and decisions

1. CPU tests plus data/source/checkpoint freeze.
2. GPU native stock identity, explicit-image pixel/grid identity, all-stream
   alignment, input gradients, no trainable base weights and KV/decode gates.
3. Priority-0 fresh end-to-end timing and discovery QA. Timing uses dev images,
   cap1/cap16, two warmups and three paired blocks, with no oracle search hidden.
4. Teacher/method-specific mechanism screens, matched training controls and
   all three seeds. Generate discovery QA and count repair/break, including
   full-model failures. Invalid labels cause HOLD, not fabricated supervision.
5. Promote a trained candidate only if discovery equal-dataset gain is >=2pp
   over its matched control, no dataset loses >2pp, and timing is Pareto-useful.
   For engineering variants equal-quality lower latency is also eligible;
   discovery is exploratory, not a significance or equivalence claim.
6. Promoted candidates run the pre-frozen confirmation panel. Report per-dataset
   native metrics and parent-paired bootstrap CIs, all seeds and repair/break.
   Multiple discovery comparisons do not become thirty independent confirmed
   discoveries. Small confirmation panels resolve large effects only; no claim
   of 1pp superiority follows automatically.

TTFT/fixed16 include input read/decode, transforms, preprocessing, true encoder,
selector and fresh native generation, exclude model load. Current timings also
include input-image SHA verification inside preparation; P0 is frozen and is
not retroactively described as excluding this verification.
QA may cache image-only features; timing may not, except the explicit multi-Q
cache experiment, where both R-res and student get the same cache opportunity.
No query-dependent KV is shared between questions. Batch scheduling requires
measured batching costs, not token-count FLOPs masquerading as time.

The first learned-student sweep uses 900 updates, batch4, seeds11/23/37 and
validation-only checkpoint selection. The heavier native input-adapter/resizer
pilot uses 300 updates, batch1 and all three seeds; matched controls receive the
same update budget and eligible inputs. A pixel-size OCR surrogate is silver
supervision. Generated numeric rivals and TRAIN-QA distractors remain silver.
These pilots do not establish human readability or semantic negative validity.

The durable queue's explicit exploratory cost rule requires both measured
TTFT/fixed16 to be at most 105% of its control for the >=2pp quality gate.
The engineering gate requires nonnegative equal-dataset gain, no dataset below
-2pp, TTFT at most85% and fixed16 at most100%. All prerequisite controls must
pass. Each promotion plan is frozen before opening confirmation predictions.

## Per-idea mechanism prerequisites

1/2 actual sampling/padding differences; 3 natural QA after character-sensitive
resizer training; 4 layout-versus-reading tradeoff; 5 independent readability
surrogate and random-mask KD; 6 label-preserving coordinate changes; 7 compare
detail-loss features against edge/density controls; 8 actual encoder size;
9 legal alias disagreement and QA; 10 credible negatives and reverse damage;
11 actual visual-sensitive answer losses; 12 matched random reliability control;
13 uncertainty at teacher boundary; 14 validated unrelated edits; 15 extra text
runtime; 16 option permutation and separate synthetic/native MCQ reporting;
17 verified equivalent prompt changes; 18 budget-specific selection headroom;
19 same teacher budget mixture controls; 20 matched acquisition cost; 21 true
OCR units versus random/neighbour controls; 22 OCR field supports versus extra
coverage; 23 input-derived connector paths and relevant failure prevalence;
24 yes/no false-positive decomposition; 25 independent crop/halo encoding
versus full-encoded masks, charge any global view; 26 real batch wall time;
27 strong teacher keep executed at shallow depth before learning; 28 all-token
attention retained and measured FFN bound; 29 fresh question prep/KV with shared
V/DS only; 30 repair/break labels, independent fit/val and full upgrade cost.
