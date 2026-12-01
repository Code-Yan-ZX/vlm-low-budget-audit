# TextVQA：Rres掉分机制的CPU事后分析

全量5000题/3166父图；不运行GPU，不训练gate。以下输入规则均为事后探索，答案属性仅用于解释。

## 题目词模式（重叠分组）

|规则|题数|Full|HAWK|Rres|targeted|Rres−HAWK pp|Rres掉分题数|
|---|---:|---:|---:|---:|---:|---:|---:|
|brand_business|694|89.51|87.90|80.75|79.61|-7.15|87|
|numeric_count_time|1141|81.81|79.81|73.28|73.72|-6.53|144|
|literal_text|807|85.75|82.53|71.64|72.11|-10.89|141|
|proper_name_location|756|87.65|85.62|79.40|79.56|-6.22|100|
|color|47|91.06|81.28|74.68|78.30|-6.60|8|
|spatial|765|84.17|81.15|70.94|70.37|-10.21|140|
|literal_or_spatial|1314|84.61|81.48|72.06|71.70|-9.42|220|
|literal_and_spatial|258|86.86|83.76|67.40|68.99|-16.36|61|
|no_regex_match|1674|85.31|83.36|80.41|79.11|-2.95|161|

literal/spatial规则富集损伤，但不是可靠预测器。literal OR spatial的AUROC约0.551；问题长度约0.559；原图面积、缩图比例和K不足接近随机。全部AUC及相对Full的复核见JSON。

## 原图与有效缩放

|域|题数|原图短/长边median|native/原图线性倍率median|Rres/原图线性倍率median|实际缩小题数|
|---|---:|---:|---:|---:|---:|
|TextVQA_VAL|5000|766/1024|1.151|0.494|5000|
|ChartQA_TEST|2500|557/800|1.507|0.659|2304|
|RealWorldQA|765|938/1448|1.010|0.446|765|

Text全部真实缩原图，但Text内部0.4–0.5与0.5–0.6倍率的质量差相近。Chart也有2304题下采样，只是幅度较小；不能声称Chart基本都是原图放大。Real缩放更强却与HAWK近似，也反驳仅凭缩图倍率解释域差异。

## 答案长度：只用于事后解释

|原始人类多数答案字符数|题数|Full|HAWK|Rres|Rres−HAWK pp|
|---|---:|---:|---:|---:|---:|
|1-3|1221|88.90|86.82|81.55|-5.27|
|4-6|1415|84.38|82.67|76.34|-6.33|
|7-10|1104|86.69|84.86|78.49|-6.38|
|11+|1260|81.76|78.83|73.06|-5.76|

绝对准确率随长答案降低，Full/HAWK也同样受影响；相对HAWK的净损伤不随长度单调增加，不能归为单纯长串输出问题。

## 确定性分层实例（原图已核）

|分层|ID|题目|Full / HAWK / Rres / targeted|
|---|---|---|---|
|loss_literal_spatial|TextVQA_VAL_34841|what is written on her right arm?|russia / russia / Russ1A1 / russ1a1|
|loss_without_regex|TextVQA_VAL_38322|what team does he play for?|oklahoma / oklahoma / tulsa / tulsa|
|qk_repairs_loss|TextVQA_VAL_37834|which energy company is sponsoring this event?|constellation energy / constellation energy / CONSOLIDATION ENERGY / constellation energy|
|rres_beats_hawk|TextVQA_VAL_39527|what is their website?|www.ofog.org / kickoff / www.ofog.org / www.ofog.org|

人工原图核对与每层eligible数量、hash选例规则在JSON；例子不是机制频率估计。

- All categories, bins, examples and AUCs are post-hoc exploratory analysis of exposed benchmarks; no independent test or validated routing policy.
- Question regexes overlap, miss implicit OCR intent, and can match irrelevant wording; names are labels for word patterns rather than semantic ground truth.
- Loss means any decrease in the native fractional ten-vote score, not necessarily a semantic error; aliases and annotator disagreement remain possible.
- Image geometry is an observable preprocessing feature, not text font size, question-relevant ROI size, or evidence visibility; effective scale alone cannot identify the mechanism.
- Native/low-resolution grids are taken from the exact frozen inputs/results; the same geometry can be calculated before the model from image dimensions and the fixed smart_resize recipe.
- Answer shape/length/vote counts require ground truth and are analysis-only, never deployable input features.
- Descriptive univariate AUCs do not establish prospective generalization; multiple questions share parents; subgroup gap CIs resample parents jointly and are not multiplicity adjusted.
- Targeted is a different run session; the independent pair audit verified historical Rres output IDs identical on all8265 questions, and this audit checks all5000 TextVQA baseline scores equal.
- Four example originals were inspected unblinded after deterministic within-stratum selection; no low-resolution visual perturbation or font-size measurement was performed.
