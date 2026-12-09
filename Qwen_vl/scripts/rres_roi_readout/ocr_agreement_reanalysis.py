"""Check fixed recognition agreement against prior QA changes, by corpus."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from scripts.rres_repair.common import read, save, sha, verify_freeze
from scripts.rres_roi_readout.estvqa_receiver_qa_report import binomial_interval
from scripts.rres_roi_readout.stvqa_receiver_ocr_witness import CHARACTER_MIN, MEAN_MIN


ROOT = Path(__file__).resolve().parents[2] / "outputs/rres_roi_readout"
OUTPUT = ROOT / "cpu_ocr_agreement_reanalysis_20261202.json"
PANELS = {
    "TextVQA": ("cpu_textvqa_receiver_ocr_transfer_20261202", "operational_confirm_20261202", "rows",
                "consensus", "context_sourcecrop", "context_lowcrop", 160),
    "ST-VQA": ("cpu_stvqa_receiver_ocr_witness_20261202", "stvqa_receiver_confirm_20261202", "rows",
               "anls", "src_112", "low_112", 64),
    "EST-VQA": ("cpu_estvqa_receiver_ocr_pregate_20261202", "estvqa_receiver_qa_20261202", "requests",
                "text_correctness", "context_sourcecrop", "context_lowcrop", 16),
}


def confident(view):
    return (any(mark.isalnum() for mark in view["normalized_text"])
            and view["mean_ctc_confidence"] is not None and view["mean_ctc_confidence"] >= MEAN_MIN
            and view["min_ctc_confidence"] >= CHARACTER_MIN)


def stats(rows):
    gains = sum(row["delta"] > 1e-9 for row in rows)
    losses = sum(row["delta"] < -1e-9 for row in rows)
    return {"parents": len(rows), "gains": gains, "losses": losses, "ties": len(rows) - gains - losses,
            "mean_delta_pp": 100 * sum(row["delta"] for row in rows) / len(rows) if rows else None,
            "gain_rate_exact95": binomial_interval(gains, len(rows)) if rows else None,
            "bands": dict(Counter(row["band"] for row in rows))}


def run(output):
    if output.exists():
        raise FileExistsError(f"Preserving {output}")
    result = {}
    for name, (ocr_name, qa_name, key, metric, source, low, n) in PANELS.items():
        ocr, qa = ROOT / ocr_name, ROOT / qa_name
        qa_path, ocr_path = qa / "analysis/report.json", ocr / "predictions.json"
        qa_rows = {row["id"]: row for row in read(qa_path)["quality"]["rows"]}
        witnesses = read(ocr_path)[key]
        if set(qa_rows) != {row["id"] for row in witnesses} or len(qa_rows) != len(witnesses) or len(witnesses) != n:
            raise ValueError(f"Previously evaluated {name} crop and QA identities differ")
        rows = []
        for witness in witnesses:
            item = qa_rows[witness["id"]]
            if (item["parent"], item["height_band"]) != (witness["parent"], witness["height_band"]):
                raise ValueError(f"Crop and output parent or height band differ at {item['id']}")
            original, degraded = (witness["views"][arm] for arm in ("src_112", "low_112"))
            agreement = original["normalized_text"] == degraded["normalized_text"]
            rows.append({"id": item["id"], "band": item["height_band"],
                         "both_high_agree": agreement and confident(original) and confident(degraded),
                         "source_high_agree": agreement and confident(original),
                         "delta": item[metric][source] - item[metric][low]})
        small = [row for row in rows if row["band"] in ("h00_06", "h06_09", "h09_12", "6–9", "9–12")]
        result[name] = {"metric": metric, "ocr_freeze_sha256": verify_freeze(ocr), "qa_freeze_sha256": verify_freeze(qa),
                        "qa_report_sha256": sha(qa_path), "forecasts_sha256": sha(ocr_path),
                        "panels": {size: {"all": stats(subset), **{group: stats([row for row in subset if row[group]])
                                                                 for group in ("both_high_agree", "source_high_agree")}}
                                   for size, subset in (("all", rows), ("small", small))}, "rows": rows}
    save(output, {"scope": "Retrospective diagnostic on three previously scored known-field panels, no new QA",
                  "implementation_sha256": sha(Path(__file__)), "legacy_thresholds": [MEAN_MIN, CHARACTER_MIN],
                  "normalized_agreement": "identical nonempty NFKC/casefold/whitespace normalized strings", "corpora": result})
    for name, info in result.items():
        print(name, info["panels"]["small"], flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output.resolve())
