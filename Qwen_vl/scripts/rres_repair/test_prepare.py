"""CPU tests for TRAIN provenance, exact identity guards and target isolation."""
from collections import Counter
import hashlib
import importlib.util
import io
import json
from pathlib import Path

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


SPEC = importlib.util.spec_from_file_location("rres_repair_prepare_under_test", Path(__file__).with_name("prepare.py"))
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def png(index, compress_level=6):
    image = Image.new("RGB", (12, 9), (index, 43, 101))
    image.putpixel((index % 12, index % 9), (100, index, 200))
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def public_item(uid, dataset, raw, path):
    meta = prepare.image_metadata(raw)
    meta.pop("suffix")
    path.write_bytes(raw)
    return dict(meta, id=uid, dataset=dataset, parent="pixel_" + meta["pixel_sha256"],
                image_path=str(path), question="What is shown?", prompt="What is shown?")


@pytest.fixture
def inputs(tmp_path):
    text_rows = [dict(image_id=f"text{i}", question_id=i, question=f"Question {i}?",
                      answers=[f"answer{i}"] * 9 + ["other"], image=dict(bytes=png(i), path=f"text{i}.png"),
                      set_name="train") for i in range(1, 10)]
    chart_rows = [dict(imgname=f"chart{i}.png", query=f"Chart question {i}?", label=str(i),
                       type="human", image=png(30 + i)) for i in range(1, 10)]
    chart_rows.append(dict(imgname="machine.png", query="Generated question?", label="99", type="augmented", image=png(99)))
    text = tmp_path / "text/train-00000-of-00020.parquet"
    chart = tmp_path / "chart/train-00000-of-00003.parquet"
    text.parent.mkdir()
    chart.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(text_rows), text)
    pq.write_table(pa.Table.from_pylist(chart_rows), chart)
    full = tmp_path / "full"
    data = full / "data"
    data.mkdir(parents=True)
    # An exact evaluation RGB collision encoded differently must still block.
    evaluation = public_item("TextVQA_VAL_1", "TextVQA_VAL", png(1, compress_level=0), data / "eval.png")
    raw_manifest = (json.dumps(dict(schema=1, items=[evaluation]), indent=1) + "\n\n").encode()
    (data / "manifest.json").write_bytes(raw_manifest)
    (data / "timing_manifest.json").write_text(json.dumps(dict(schema=1, items=[evaluation])))
    (data / "targets_private.json").write_text(json.dumps(dict(schema=1, targets={evaluation["id"]: dict(answers=["private-eval-gold"])})))
    reserved = tmp_path / "reserved.json"
    meta = prepare.image_metadata(png(31))
    reserved.write_text(json.dumps(dict(confirmation_identity_only=[dict(dataset="ChartQA_TRAIN", item_id="reserved1",
                        parent_id="ChartQA_TRAIN:image:chart1", image_sha256=meta["image_sha256"], pixel_sha256=meta["pixel_sha256"])],
                        targets={"reserved1": "reserved-gold-must-not-be-copied"})))
    history = tmp_path / "history"
    history.mkdir()
    # These identities must be excluded while enough fresh TRAIN parents exist.
    history_rows = [dict(dataset="TextVQA_TRAIN", item_id="history_text2", parent_id="TextVQA_TRAIN:image:text2"),
                    dict(dataset="ChartQA_TRAIN", item_id="history_chart2", parent_id="ChartQA_TRAIN:image:chart2")]
    (history / "manifest.json").write_text(json.dumps(dict(items=history_rows)))
    return dict(run_dir=tmp_path / "run", source_paths={"TextVQA_TRAIN": [text], "ChartQA_TRAIN": [chart]},
                history_root=history, full_run=full, reserved_manifest=reserved, seed=20261119,
                fit_per_dataset=2, val_per_dataset=1, calibration_per_dataset=1, strict_eval=False)


def test_actual_prepare_preserves_eval_bytes_and_official_train(inputs):
    result = prepare.build(**inputs)
    assert result["counts"] == {"fit": 4, "val": 2, "calibration": 2}
    data = inputs["run_dir"] / "data"
    for name in ("manifest.json", "timing_manifest.json", "targets_private.json"):
        assert (data / name).read_bytes() == (inputs["full_run"] / "data" / name).read_bytes()
    manifest = json.loads((data / "train_manifest.json").read_text())
    private = json.loads((data / "train_targets_private.json").read_text())["targets"]
    fit, val, calibration = (manifest["splits"][k] for k in ("fit", "val", "calibration"))
    assert Counter(row["dataset"] for row in fit) == {"TextVQA_TRAIN": 2, "ChartQA_TRAIN": 2}
    assert not {row["parent"] for row in fit} & {row["parent"] for row in val}
    assert {row["id"] for row in calibration} <= {row["id"] for row in fit}
    for row in fit + val:
        assert row["original_split"] == "train"
        assert not row["historical_exposure_detected"]
        assert row["source_image_id"] not in {"text1", "text2", "chart1", "chart2", "machine"}
        assert not {"answers", "training_answer", "label"} & row.keys()
        target = private[row["id"]]
        if row["dataset"] == "TextVQA_TRAIN":
            assert len(target["answers"]) == 10
            assert target["training_answer"].startswith("answer")
        payload = pq.ParquetFile(row["source_parquet"]).read(columns=["image"]).to_pylist()[row["source_row"]]["image"]
        original = payload["bytes"] if isinstance(payload, dict) else payload
        assert Path(row["image_path"]).read_bytes() == original
    public_text = (data / "train_manifest.json").read_text()
    assert "private-eval-gold" not in public_text
    assert "reserved-gold" not in public_text
    protocol = json.loads((data / "protocol.json").read_text())
    assert protocol["arms"] == list(prepare.ARMS)
    assert protocol["training"]["updates"] == 12


def test_hash_choice_and_completed_prepare_are_deterministic(inputs):
    prepare.build(**inputs)
    first = (inputs["run_dir"] / "data/train_manifest.json").read_bytes()
    # A later history artifact must not silently reselect an already frozen run.
    (inputs["history_root"] / "later_manifest.json").write_text('{"parent_id":"later"}')
    prepare.build(**inputs)
    assert (inputs["run_dir"] / "data/train_manifest.json").read_bytes() == first
    candidates, _ = prepare.source_candidates(inputs["source_paths"]["TextVQA_TRAIN"], "TextVQA_TRAIN", 20261119)
    again, _ = prepare.source_candidates(inputs["source_paths"]["TextVQA_TRAIN"], "TextVQA_TRAIN", 20261119)
    assert candidates == again


def test_public_image_mutation_is_detected(inputs):
    prepare.build(**inputs)
    manifest = json.loads((inputs["run_dir"] / "data/train_manifest.json").read_text())
    Path(manifest["splits"]["fit"][0]["image_path"]).write_bytes(png(201))
    with pytest.raises(ValueError, match="TRAIN image changed"):
        prepare.verify(inputs["run_dir"])


def test_non_train_sources_and_synthetic_questions_cannot_be_substituted(inputs):
    chart = inputs["source_paths"]["ChartQA_TRAIN"][0]
    candidates, audit = prepare.source_candidates([chart], "ChartQA_TRAIN", 20261119)
    assert len(candidates) == 9
    assert audit["files"][0]["excluded_augmented"] == 1
    invalid = chart.with_name("val-00000-of-00001.parquet")
    invalid.write_bytes(chart.read_bytes())
    with pytest.raises(ValueError, match="TRAIN parquet"):
        prepare.source_candidates([invalid], "ChartQA_TRAIN", 20261119)
    text = inputs["source_paths"]["TextVQA_TRAIN"][0]
    rows = pq.read_table(text).to_pylist()
    rows[0]["set_name"] = "val"
    pq.write_table(pa.Table.from_pylist(rows), text)
    with pytest.raises(ValueError, match="Non-TRAIN"):
        prepare.source_candidates([text], "TextVQA_TRAIN", 20261119)


def test_hf_snapshot_train_symlink_retains_split_filename(inputs, tmp_path):
    source = inputs["source_paths"]["TextVQA_TRAIN"][0]
    blob = tmp_path / "extensionless_hf_blob"
    blob.write_bytes(source.read_bytes())
    linked = tmp_path / "snapshot/train-00000-of-00020.parquet"
    linked.parent.mkdir()
    linked.symlink_to(blob)
    candidates, _ = prepare.source_candidates([linked], "TextVQA_TRAIN", 20261119)
    assert len(candidates) == 9
    assert candidates[0]["source_parquet"] == str(linked)


def test_resampled_encoding_does_not_evade_pixel_exclusion():
    a, b = png(18, 0), png(18, 9)
    assert hashlib.sha256(a).hexdigest() != hashlib.sha256(b).hexdigest()
    first, second = prepare.image_metadata(a), prepare.image_metadata(b)
    assert first["pixel_sha256"] == second["pixel_sha256"]
    registry = prepare.Registry()
    registry.add(first, "evaluation#parent")
    assert registry.matches(second)["reasons"] == ["rgb_raster"]


def test_insufficient_fresh_validation_fails_instead_of_borrowing_eval(inputs):
    rows = []
    for dataset, prefix in (("TextVQA_TRAIN", "text"), ("ChartQA_TRAIN", "chart")):
        rows.extend(dict(dataset=dataset, parent_id=f"{dataset}:image:{prefix}{i}") for i in range(1, 10))
    (inputs["history_root"] / "manifest.json").write_text(json.dumps(dict(items=rows)))
    with pytest.raises(ValueError, match="Insufficient disjoint TRAIN"):
        prepare.build(**inputs)
    assert not (inputs["run_dir"] / "data/lineage.json").exists()


def test_only_fit_can_reuse_recorded_historical_train_parents(inputs):
    rows = []
    for dataset, prefix in (("TextVQA_TRAIN", "text"), ("ChartQA_TRAIN", "chart")):
        rows.extend(dict(dataset=dataset, parent_id=f"{dataset}:image:{prefix}{i}") for i in range(2, 9))
    (inputs["history_root"] / "manifest.json").write_text(json.dumps(dict(items=rows)))
    prepare.build(**inputs)
    manifest = json.loads((inputs["run_dir"] / "data/train_manifest.json").read_text())
    assert all(row["historical_exposure_detected"] for row in manifest["splits"]["fit"])
    assert not any(row["historical_exposure_detected"] for row in manifest["splits"]["val"])
    assert all(row["historical_exposure"]["reference_count"] > 0 for row in manifest["splits"]["fit"])


def test_immutable_writes_never_overwrite(tmp_path):
    path = tmp_path / "artifact.json"
    prepare.save(path, {"a": 1})
    prepare.save(path, {"a": 1})
    with pytest.raises(FileExistsError, match="Preserving"):
        prepare.save(path, {"a": 2})
