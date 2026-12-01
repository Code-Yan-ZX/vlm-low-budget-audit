# RealWorldQA paired scene audit

This is a post-hoc CPU analysis of the completed fixed HAWK run. All 765 questions have matched Full, HAWK20, and Rres20 raw outputs. The existing native metric scores were reused, and every one of the 2,295 prediction strings was checked against SQLite. No inference, retraining, or score changes were performed.

## Almost equal totals conceal substantial substitutions

| Outcome | Questions |
| --- | ---: |
| Both HAWK and Rres correct | 433 |
| Rres correct, HAWK incorrect | 63 |
| HAWK correct, Rres incorrect | 66 |
| Neither correct | 203 |

Full is correct on 527/765 (68.89%), HAWK 499/765 (65.23%), and Rres 496/765 (64.84%). Rres minus HAWK is −0.392 percentage points; a 5,000-resample paired parent-image bootstrap gives [−3.268, +2.601] pp. There are 762 parent images, including three pairs of repeated-parent questions. The interval is exploratory and does not establish equivalence or noninferiority.

The 63 Rres-only successes include 40 cases where Full is correct and 23 where Full is incorrect. The 66 HAWK-only successes include 47 where Full is correct and 19 where Full is incorrect. Therefore Full is a useful third method, not a ground-truth oracle: the differences cannot all be described as recovering or losing Full's information. Native MCQ extraction is unresolved on Full16/HAWK17/Rres17 questions; each discordant direction includes four unresolved answers from its losing method. Equal aggregate scores are not explained by a single answer-format failure.

## Transparent question strata

Categories use question text only, with the regex priority and exact rules stored in `analyze_scene.py` and `summary.json`. They are lexical heuristics, not validated semantic labels; categories and intervals are post-hoc and unadjusted for multiplicity.

| Primary lexical category | n | HAWK correct | Rres correct | Rres-only / HAWK-only | Rres−HAWK pp [paired 95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| Counting | 225 | 134 | 121 | 19 / 32 | −5.78 [−12.00, +0.44] |
| Spatial/direction | 308 | 211 | 217 | 25 / 19 | +1.95 [−2.27, +6.17] |
| State/action/presence | 69 | 45 | 45 | 4 / 4 | 0.00 [−7.35, +7.35] |
| Text/symbol | 17 | 13 | 12 | 2 / 3 | −5.88 [−29.41, +17.65] |
| Color | 16 | 13 | 12 | 0 / 1 | −6.25 [−18.75, 0.00] |
| Other | 130 | 83 | 89 | 13 / 7 | +4.62 [−2.31, +11.54] |

This is compatible with some coarse spatial cues surviving downsampling and some counting/local cues being more fragile. It does not establish that downsampling improves spatial reasoning, or that HAWK's selector removed the relevant objects. The intervals are broad and the lexical groups contain diverse visual tasks.

## Geometry provides controls, not a causal explanation

Full's native visual token count is 1,287–2,750; HAWK keeps 258–550 and Rres encodes 234–528. Rres therefore uses 17.97–19.75% of Full's visual tokens and fewer tokens than HAWK on every question (89.66–98.71% of HAWK K after native grid rounding). However, the mean Rres/Full token ratio is almost identical for Rres-only versus HAWK-only questions: 0.193202 versus 0.193228. Their median original pixel area, native N, and aspect ratio are also identical. The winning direction is not explained by a gross difference in the requested compression amount.

Portrait questions favor Rres by 7/174 (+4.02 pp); landscape questions favor HAWK by 10/590 (Rres−HAWK −1.69 pp). The 121 questions with native N above 2,048 favor Rres by eight (+6.61 pp). These groups strongly mix content, source, original aspect ratio, and native N: 529/765 images have exactly the same 1,448×938 source dimensions. These associations are not independent tests of geometry or scale. Detailed counts and intervals are retained in `summary.json`.

## Balanced source-image inspection

Two examples were selected by a fixed hash in each Rres-only/HAWK-only × Full correct/incorrect stratum. All eight original source images were viewed. This intentionally balanced sample is not an estimate of error prevalence, and the observations are AI inspection, not a human judge.

- HAWK-only examples 185 (a small speed-limit45 sign), 457 (a yellow truck in the right driveway), and 250 (a small person's hoodie) are consistent with sensitivity to localized detail. In 185 Full also abstains, so high resolution is insufficient by itself.
- Rres-only examples 608 (a blank speed-radar display) and 686 (the rear of the central vehicle) contain relatively coarse cues consistent with their native answers. Example719 counts three nearby cars under Rres/Full while HAWK answers one, so counting has counterexamples in both directions.
- Example298's physical-versus-projected size wording and example758's motion inference from a single frame are ambiguous for qualitative attribution. Their native scores are unchanged.

Exact source paths and raw answers are in `selected_examples.json`; qualified observation notes are in `visual_audit.json`. Actual Rres pixels were not viewed, and QA records retain only a hash of the HAWK keep indices, not the complete retained locations. Neither selected-object coverage nor attention mechanisms can be recovered from these examples.

## A bounded next diagnostic

First use existing outputs and CPU image processing: hash-select a balanced subset of the 129 discordant questions, blind method identities, annotate the question-relevant target/region, and compare its legibility in the original image and the exact stored-grid Rres resize. Keep object counting, spatial relations, and reading/attributes separate; record ambiguous labels or motion/distance inference explicitly. This can test whether Rres failures actually coincide with loss of a visually necessary cue, without spending additional GPU time. It should use both winning directions and agreement controls, not just favorable examples.

That audit would still not prove HAWK coverage loss or resolution causality. A later targeted replay to collect keep indices would require separate authorization and a bounded design. The present evidence supports heterogeneous trade-offs and a useful strong resolution baseline; it does not identify a validated new mechanism or method.
