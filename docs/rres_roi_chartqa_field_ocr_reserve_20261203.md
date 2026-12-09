# ChartQA human TRAIN CPU reserve screen

This separate screen measures the supply of natural chart pairs for the two-field intervention at the same optical eligibility used on InfographicVQA. Each chart needs two original human questions, distinct same-format numeric answers printed on the source raster, an exclusive printed question label for each value, and two uncontaminated label–value rectangles on the native 28 px grid. The crossed arm retains its 96-token native budget. The shared 8+8 arm requires simultaneous disjoint crops. No VLM requests, outcome review, or training occurred.

The archived shard supplied 9,433 rows, including 7,398 original human rows. Of 1,728 charts with two distinct same-format numeric answers in original questions, 143 matched inventoried TRAIN names. The fixed pilot of 144 charts then removed nine historical physical matches and one within-pilot match. Eight of the remaining 134 charts had both exact numeric strings uniquely recognized, including five line charts, two horizontal bars, and one vertical bar. None of these eight passed even one printed question label with its native value closure. The frozen pilot yielded zero crossed and zero shared 8+8 pairs, so it generated no blind-review packet. This reports eligibility for one shard under the declared OCR screen. Frozen report（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_chartqa_field_ocr_reserve_20261203/report.json`） Freeze（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_chartqa_field_ocr_reserve_20261203/freeze.json`）

The archived source is author release `af8b6f5c08c95085271561c2a3f9d15f2b5a9031`, cached TRAIN shard `train-00000-of-00003.parquet`, SHA-256 `3cca5735d17267ba006b298f78743ef33156c18db9deeadc9c0982ad1ea74bb7`. The metadata screen excludes generated questions and hash-ranks the first 144 eligible chart IDs after exclusions against inventoried TRAIN names. The physical screen checks encoded bytes, RGB hashes, and dHash against the inherited project inventory and within the pilot. This search establishes scope only for the inventoried project exposures. [Author release](https://huggingface.co/datasets/ahmed-masry/ChartQA/tree/af8b6f5c08c95085271561c2a3f9d15f2b5a9031)

The cached parquet has image, question, and answer columns. The pinned RapidOCR DB detector and PP-OCRv4 reader produce provisional word boxes on CPU, with mean CTC confidence at least 0.90 and minimum at least 0.70. Inherited uniqueness, label exclusivity, and 28 px geometry requirements also apply. Admission would additionally require independent blind review of the direct printed referent and full words intersecting the intervention.

The authors' separate ZIP has 18,317 TRAIN annotation JSON entries covering 10,158 vertical bars, 5,423 horizontal bars, 2,195 lines, and 541 pies, including all 134 physically clear pilot charts. The archive includes axis and some pie text boxes plus geometric boxes for marks. The author documentation flags extraction noise and missing SVGs. A table value paired with a bar, line, or wedge box provides no verification that a printed number is present. The original ZIP central directory and the contiguous TRAIN annotation block were fetched as two exact HTTP 206 ranges from the pinned release. A sparse reconstruction verified all 18,317 member CRCs and JSON parses. [Author annotation specification](https://github.com/vis-nlp/ChartQA#full-version-with-the-annotations-folder)

| Archive block | Inclusive byte range | SHA-256 of response bytes |
| --- | --- | --- |
| Central directory and trailer | 867292265–875370871 | `35706b88c7eb6277332e75338e8d6e99b47ae7707b0a6cbada18f632db5f94f9` |
| TRAIN annotation members | 61403022–74423149 | `4b9370c48b7e3cbd84564073564cebf406afa3688836faf4d847a2def4a44388` |

The CPU command starts from the repository root with the existing ONNX Runtime environment.

```bash
PYTHONPATH="$PWD/Qwen_vl" CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 \
  /home/dell/miniconda3/envs/qwen3vl_clean/bin/python -B -u \
  -m scripts.rres_roi_readout.chartqa_field_ocr_reserve
```
