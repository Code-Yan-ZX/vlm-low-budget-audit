# ChartQA: what the complete results support

CPU-only exploratory analysis, 2026-11-20. Original source, SQLite, targets and scores are unchanged. Full/HAWK/R-res native scores are 86.76/77.16/83.16%; all2500 questions and1509 RGB parents are present. Source scores were independently recomputed from all original responses in the earlier `core_ablation/quality_audit.json`, with zero differences.

Question families are deterministic lexical cues, specified in `heuristic_spec.json` before examining their subgroup accuracy. They are post-result heuristics, not preregistered or human-verified semantic labels. In particular, “total” can describe an explicit chart label rather than arithmetic. All CIs below are paired parent-cluster percentile bootstrap intervals, retaining original question weighting, unadjusted for the many exploratory comparisons.

## Stronger descriptive evidence

| Stratum | Questions | Full / HAWK / R-res % | R-res−HAWK pp | 95% CI |
| --- | ---: | --- | ---: | --- |
| Human, color word in question | 232 | 76.72 / 49.57 / 72.41 | +22.84 | [15.58,30.30] |
| Human, no color word | 1018 | 78.78 / 66.60 / 74.95 | +8.35 | [5.71,11.00] |
| Human, arithmetic cue | 455 | 75.16 / 58.24 / 68.13 | +9.89 | [5.54,14.44] |
| Human, no arithmetic cue | 795 | 80.25 / 66.42 / 78.11 | +11.70 | [8.66,14.78] |
| Human, R-res actually keeps fewer tokens than HAWK | 1054 | 78.56 / 63.47 / 74.38 | +10.91 | [8.06,13.76] |

The human color-cue advantage exceeds the no-color advantage by14.50pp [6.95,22.21]. Among156 human parents containing one color-cue and one non-color-cue question, the within-parent difference is+12.18pp [1.92,23.08]. This survives excluding conservative numerical-format discrepancy candidates:155 parents,+12.90pp [2.58,23.23]. Color words are therefore a more specific lead than simply calling the task “reasoning,” although they can also identify question templates, chart sources, or relation complexity. This does not prove missing color/legend tokens, an attention failure, or a causal binding mechanism.

By contrast,409 human parents contain arithmetic-cue and non-arithmetic-cue questions. Their within-parent difference in R-res benefit is−3.67pp [−9.78,2.44]. The arithmetic explanation is not supported by this comparison. Human numeric answers benefit by+12.19pp and text/unit answers by+9.97pp; the gain is not confined to arithmetic or numeric output.

The family-level human results also resist a single-operation story: lookup/unclassified433 questions,+13.16pp [9.05,17.44]; sum/average261,+12.64 [7.06,18.39]; extreme/rank251,+9.56 [4.78,14.68]; difference143,+6.99 [−2.10,16.08]. Ratio51,+3.92 [−5.77,13.73], structural count35,+14.29 [−2.70,31.43], and threshold count36,+11.11 [−8.33,28.57] have insufficient support for narrower claims. Most augmented subgroups have small uncertain differences.

## Geometry and misleading interpretations

- All ChartQA native inputs are between1287 and1856 visual tokens;2483/2500 are at most1400. This dataset does not test a high-N tail. Every original chart is upscaled by the native recipe: median linear scale1.507, range1.001–4.116. R-res median linear scale relative to the original is0.659, range0.425–1.933. These are resize factors, not text legibility measurements.
- R-res keeps fewer actual tokens than HAWK on2304 questions and more on196; median ratio0.9574, range0.8961–1.1283. Within human, the gain persists in the fewer-token group. The more-versus-fewer-group difference is+0.82pp [−5.58,7.69], so more tokens do not explain the observed human advantage. This still does not create a strict same-K experiment.
- A tempting reverse association is the augmented source-size≥0.75MP group:98 questions, R-res−HAWK−8.16pp [−15.53,−2.02], versus+1.74pp for smaller sources. However,7 of its9 HAWK-correct/R-res-wrong responses are conservative numerical-format candidates, such as `102 650` versus gold `102650`, or an explicit percent sign. Excluding flagged questions leaves91 questions,1 repair/2 harms,−1.10pp [−5.32,2.27]. The apparent high-pixel visual failure is not robust to this diagnostic and cannot be advertised as an OCR mechanism.
- Across all arms,32 zero-score responses on26 distinct questions equal the numeric target after conservative thousands-grouping or explicit-percent formatting. All native scores remain unchanged. Removing these26 questions leaves R-res−HAWK+5.90pp [4.46,7.35], human+10.67pp [8.08,13.24], augmented+1.13pp [−0.16,2.43]. Formatting does not explain the overall human advantage, but matters greatly for some subgroup stories.
- Source aspect, question length and answer magnitude yield exploratory patterns with sparse tails and/or broad overlapping intervals; none establishes a new robust scene-level mechanism. Actual chart type, text sizes, series counts and semantic operation labels were not exhaustively annotated.
- Accepted ordinary QA does not save HAWK keep-index masks (`keep_indices` is gate-only). We cannot retrospectively show that a particular answer label or legend token was removed.

## Discordances

The Full/HAWK/R-res correctness triples are111:1817,101:208,100:68,001:43,010:25,110:76,011:11,000:252. Thus R-res repairs251 HAWK failures but harms101 HAWK successes;208 of the251 repairs match a correct Full answer, while43 occur when Full is also scored wrong. Native correctness does not establish visual correctness: some of these43 contain formatting, color naming or annotation ambiguities.

The eight examples in `visual_review.md` were selected deterministically by SHA(id) within outcome strata and actually viewed at their original file paths. They balance both directions, but are outcome-selected and not representative or blind human judgments. Two clear HAWK→R-res recoveries involve series/color association or finding the correct series extreme; two clear reverse cases involve a tiny gray segment and a near-threshold value. An independent Full-only example shows both compression paths failing a dense max-minus-min lookup. Three further examples expose color naming, wording/target ambiguity, and numeric-format penalties.

## Narrow next question, not a validated new method

The defensible hypothesis is that preserving an entire coarse chart can retain series/legend/value relationships that this HAWK scoring/selection recipe sometimes loses. The current generic facility selector already worsened ChartQA, so “add diversity” is not an adequate improvement claim.

A narrow future test could compare a binding-aware coverage constraint against ordinary HAWK, uniform spatial selection and complete R-res at matched actual token and end-to-end cost, on independently labelled color/legend relations. It must separately identify the series, read its values and apply the operation, with reverse cases and numeric-format ambiguities retained. This is a hypothesis and overlaps existing coverage/ROI/zoom approaches; novelty and efficiency are unestablished. No implementation, training, GPU run or queue was started for this analysis.

All numerical strata, including negative/sparse ones, remain in `stratified_results.json`; contrasts and conservative format flags in `followup_statistics.json`; exclusion sensitivity in `format_sensitivity.json`; all2500 source features, original responses and scores in `question_features.jsonl`.
