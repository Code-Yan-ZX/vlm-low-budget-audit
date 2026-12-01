"""Small original-schema parquet tests; no model, network, or GPU required."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from unittest.mock import patch

from scripts.context_substitution import data
from scripts.student_transfer.data import pixel_sha256, dhash64


def raster(seed):
    pixels = np.random.default_rng(seed).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return image, buffer.getvalue()


@pytest.fixture
def sources(tmp_path):
    doc_rows, text_rows, info_rows = [], [], []
    for index in range(5):
        _, content = raster(index)
        doc_rows.append(dict(question_id=index, question=f"Doc question {index}", answers=[f"doc_{index}", f"DOC_{index}"],
            data_split="train", image={"bytes": content, "path": f"doc_{index}.png"},
            other_metadata=dict(image=f"doc_{index}.png", ucsf_document_id=f"parent_doc_{index}",
                                ucsf_document_page_no="1", doc_id=f"document_{index}")))
        _, content = raster(index+20)
        text_rows.append(dict(image_id=f"text_{index}", question_id=100+index, question=f"Text question {index}",
            answers=["yes"]*7+["YES"]*3, set_name="train", image={"bytes": content, "path": f"text_{index}.png"},
            image_width=96, image_height=64))
        _, content = raster(index+40)
        info_rows.append(dict(questionId=200+index, question=f"Info question {index}", answers=[f"info_{index}"],
            data_split="train", image={"bytes": content, "path": f"info_{index}.png"}, image_url=f"https://example.invalid/{index}"))
    doc_path, text_path, info_path = [tmp_path/name for name in
        ("train-00000-of-00036.parquet", "train-00002-of-00020.parquet", "train-00002-of-00024.parquet")]
    for path, rows in ((doc_path, doc_rows), (text_path, text_rows), (info_path, info_rows)):
        pq.write_table(pa.Table.from_pylist(rows), path)
    history_path = tmp_path/"old_manifest.json"
    image, content = raster(0)
    old_image = tmp_path/"old.png"
    old_image.write_bytes(content)
    old = dict(parent_id="parent_doc_0", item_id="old_question", dataset="DocVQA_TRAIN",
               image_path=str(old_image), image_sha256=hashlib.sha256(content).hexdigest(),
               pixel_sha256=pixel_sha256(image), dhash64=f"{dhash64(image):016x}", image_size=list(image.size))
    history_path.write_text(json.dumps(dict(datasets={"DocVQA_TRAIN": {"fit": [old]}})))
    return dict(doc=doc_path, text=text_path, info=info_path, history=history_path)


def prepare_small(tmp_path, sources):
    return data.prepare(tmp_path/"new_run", sizes={"dev": 1, "screen": 1, "confirm": 1},
        exclusion_paths=[sources["history"]], doc_shards=[sources["doc"]],
        source_paths={"TextVQA_TRAIN": [sources["text"]], "InfoVQA_TRAIN": [sources["info"]]})


def test_all_historical_dataset_roles_are_retained():
    value = {"datasets": {"D": {role: [dict(parent_id=role, image_sha256="a"*64)]
                                   for role in ("dev", "fit", "val", "screen", "confirm")}}}
    rows = list(data.history_rows(value))
    assert {row["parent_id"] for row in rows} == {"dev", "fit", "val", "screen", "confirm"}


def test_registry_rejects_parent_bytes_rgb_and_perceptual_matches():
    registry = data.Registry()
    registry.parents.add("parent")
    registry.bytes.add("a"*64)
    registry.pixels.add("b"*64)
    registry.add_reference("prior", "D", "0000000000000000", [96, 64])
    base = dict(dhash64="ffffffffffffffff", image_size=[96, 64])
    assert registry.rejection(base, "parent")[0] == "historical_or_selected_parent"
    assert "bytes" in registry.rejection(dict(base, source_image_sha256="a"*64), "new")[0]
    assert "RGB" in registry.rejection(dict(base, source_pixel_sha256="b"*64), "new")[0]
    reason, matches = registry.rejection(dict(base, dhash64="0000000000000001"), "new")
    assert reason.startswith("dhash_") and matches[0]["dhash_hamming"] == 1
    assert registry.rejection(dict(base, dhash64="0000000000000001", image_size=[32, 64]), "new")[0] is None


def test_identical_rgb_with_different_png_metadata_is_rejected(tmp_path):
    registry = data.Registry()
    image, original = raster(123)
    registry.pixels.add(pixel_sha256(image))
    modified = io.BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("different", "metadata")
    image.save(modified, format="PNG", pnginfo=metadata)
    assert hashlib.sha256(original).digest() != hashlib.sha256(modified.getvalue()).digest()
    result, rejected = data._claim(modified.getvalue(), ".png", tmp_path, "candidate", "new_parent", "D", registry)
    assert result is None and "RGB" in rejected["reason"]


def test_history_decodes_original_and_edited_images_without_dropping_confirm(tmp_path):
    rows = []
    for index in (50, 51):
        image, content = raster(index)
        path = tmp_path/f"{index}.png"
        path.write_bytes(content)
        rows.append(dict(parent_id=f"parent_{index}", dataset="D", source_image=str(path),
                         source_sha256=hashlib.sha256(content).hexdigest()))
    manifest = tmp_path/"history_manifest.json"
    manifest.write_text(json.dumps(dict(datasets={"D": {"confirm": rows}},
        exclusions=dict(parent_ids=["conservative_parent"], prior_image_sha256=["c"*64], prior_pixel_sha256=["d"*64]))))
    registry, sources, audit = data.load_history([manifest])
    assert "conservative_parent" in registry.parents
    assert "parent_50" in registry.parents and "parent_51" in registry.parents
    assert "c"*64 in registry.bytes and "d"*64 in registry.pixels
    assert len(registry.refs) == 2
    assert audit["additional_historical_images_decoded"] == 2
    assert len(sources) == 3


def test_history_registry_checkpoint_avoids_redecoding_and_detects_source_change(tmp_path):
    image, content = raster(73)
    path = tmp_path/"historical.png"
    path.write_bytes(content)
    manifest = tmp_path/"old_manifest.json"
    manifest.write_text(json.dumps(dict(records=[dict(parent_id="old_parent", source_image=str(path),
        source_sha256=hashlib.sha256(content).hexdigest())])))
    cached = tmp_path/"registry.json"
    first, sources, audit = data.load_history([manifest], cache_path=cached)
    with patch.object(data.Image, "open", side_effect=AssertionError("cached history must not decode again")):
        second, sources2, audit2 = data.load_history([manifest], cache_path=cached)
    assert first.bytes == second.bytes and first.pixels == second.pixels
    assert first.parents == second.parents and first.refs == second.refs
    assert sources == sources2 and audit == audit2
    manifest.write_text(manifest.read_text()+" ")
    with pytest.raises(ValueError, match="source manifests changed"):
        data.load_history([manifest], cache_path=cached)


def test_prepare_original_parquets_preserves_votes_and_reserves_confirmation(tmp_path, sources):
    manifest = prepare_small(tmp_path, sources)
    assert manifest["complete"]
    assert manifest["selection_uses_model_outputs"] is False
    assert manifest["selection_uses_answer_values"] is False
    assert manifest["confirmation_execution"] == "reserved_frozen_not_run"
    assert set(manifest["datasets"]) == set(data.DATASETS)
    parents = set()
    for name, roles in manifest["datasets"].items():
        assert {role: len(rows) for role, rows in roles.items()} == {"dev": 1, "screen": 1, "confirm": 1}
        for role, rows in roles.items():
            row = rows[0]
            assert row["role"] == role and row["dataset"] == name
            assert row["parent_id"] != "parent_doc_0"
            assert row["parent_id"] not in parents
            parents.add(row["parent_id"])
            if name == "TextVQA_TRAIN":
                assert row["answers"] == ["yes"]*7+["YES"]*3
    assert len(parents) == 9
    assert data.verify(manifest) == manifest
    assert prepare_small(tmp_path, sources) == manifest


def test_changed_frozen_image_and_source_are_detected(tmp_path, sources):
    manifest = prepare_small(tmp_path, sources)
    row = manifest["datasets"]["DocVQA_TRAIN"]["screen"][0]
    path = Path(row["image_path"])
    original = path.read_bytes()
    path.write_bytes(original+b"modified")
    with pytest.raises(ValueError, match="input bytes"):
        data.verify(manifest)
    path.write_bytes(original)
    with sources["text"].open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="source changed"):
        data.verify(manifest)


def test_selection_is_independent_of_answer_content(tmp_path, sources):
    first = prepare_small(tmp_path/"first", sources)
    table = pq.read_table(sources["text"]).to_pylist()
    for row in table:
        row["answers"] = ["changed_answer"]*10
    pq.write_table(pa.Table.from_pylist(table), sources["text"])
    second = prepare_small(tmp_path/"second", sources)
    for dataset in data.DATASETS:
        for role in ("dev", "screen", "confirm"):
            assert first["datasets"][dataset][role][0]["question_id"] == second["datasets"][dataset][role][0]["question_id"]


def test_domain_specific_sizes_are_explicit_and_verified(tmp_path, sources):
    sizes = {"DocVQA_TRAIN": {"dev": 1, "screen": 1, "confirm": 1},
             "TextVQA_TRAIN": {"dev": 1, "screen": 2, "confirm": 1},
             "InfoVQA_TRAIN": {"dev": 1, "screen": 1, "confirm": 2}}
    manifest = data.prepare(tmp_path/"unequal", sizes={"dev": 1, "screen": 1, "confirm": 1},
        sizes_by_dataset=sizes, exclusion_paths=[sources["history"]], doc_shards=[sources["doc"]],
        source_paths={"TextVQA_TRAIN": [sources["text"]], "InfoVQA_TRAIN": [sources["info"]]})
    assert manifest["sizes_by_dataset"] == sizes
    assert {name: {role: len(rows) for role, rows in splits.items()} for name, splits in manifest["datasets"].items()} == sizes
    assert data.verify(manifest) == manifest


def test_invalid_size_or_nontrain_annotation_fails(tmp_path, sources):
    with pytest.raises(ValueError):
        data.split_rows([{}], {"dev": 1, "screen": 1, "confirm": 1})
    rows = pq.read_table(sources["info"]).to_pylist()
    rows[0]["data_split"] = "val"
    pq.write_table(pa.Table.from_pylist(rows), sources["info"])
    with pytest.raises(ValueError, match="Non-TRAIN"):
        prepare_small(tmp_path, sources)
