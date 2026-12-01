"""CPU tests of source OCR provenance, exact geometry and guarded real edits."""
import copy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
import pytest

from . import annotations as a


def box(x0, y0, x1, y1):
    return [x0, y0, x1, y0, x1, y1, x0, y1]


@pytest.fixture
def source(tmp_path):
    words = [[("Total", (16, 16, 48, 32)), ("123", (64, 16, 80, 32))],
             [("Code", (16, 160, 48, 176)), ("456", (64, 160, 80, 176))],
             [("BIGWIDE", (16, 80, 176, 96))]]
    lines = []
    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(a._font_path(), 9)
    for group in words:
        records = []
        for text, coords in group:
            records.append(dict(text=text, confidence=None, bounding_box=box(*coords)))
            draw.text((coords[0], coords[1]), text, font=font, fill="black")
        x0, y0 = group[0][1][:2]
        x1, y1 = group[-1][1][2:]
        lines.append(dict(text=" ".join(g[0] for g in group), bounding_box=box(x0, y0, x1, y1), words=records))
    payload = dict(unit="pixel", width=256, height=256, lines=lines)
    path = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([dict(ocr_results=payload, image=b"never-read", answers=["secret"])]), path)
    image_path = tmp_path / "source.png"
    image.save(image_path)
    item = dict(dataset="DocVQA_TRAIN", source_parquet=str(path), source_row=0,
                image_path=str(image_path), item_id="fixture", role="fit", original_split="train",
                question="What is the total?", answers=["123"])
    a.clear_ocr_cache()
    return item, payload


def test_parquet_reads_ocr_only_and_caches_column(source):
    item, payload = source
    original = pq.read_table
    with patch.object(pq, "read_table", wraps=original) as read:
        one, reason = a.read_source_ocr(item)
        two, _ = a.read_source_ocr(item)
        assert one == two == payload and reason is None
        assert read.call_count == 1
        assert read.call_args.kwargs["columns"] == ["ocr_results"]


def test_geometry_uses_supplied_affine_and_positive_area_intersection():
    polygon = [[0, 0], [8, 0], [8, 8], [0, 8]]
    affine = [[4, 0, 32], [0, 4, 64], [0, 0, 1]]
    transformed = a.transform_polygon(polygon, affine)
    assert a.polygon_token_indices(transformed) == [2 * 32 + 1]
    # Bounding-box-only inclusion would incorrectly include corner cells.
    diamond = [[32, 0], [64, 32], [32, 64], [0, 32]]
    assert a.polygon_token_indices(diamond) == [0, 1, 32, 33]
    assert a.polygon_token_indices([[32, 0], [64, 0], [64, 32], [32, 32]]) == [1]
    with pytest.raises(ValueError, match="invertible"):
        a.transform_polygon(polygon, [[0, 0, 0], [0, 0, 0], [0, 0, 1]])


def test_structures_preserve_whole_words_and_never_access_answers(source):
    item, _ = source
    class PublicOCRItem(dict):
        def get(self, key, default=None):
            assert key not in {"answers", "question"}
            return super().get(key, default)
        def __getitem__(self, key):
            assert key not in {"answers", "question"}
            return super().__getitem__(key)
    metadata = a.build_structure_metadata(PublicOCRItem(item),
                    dict(source_to_output=[[4, 0, 0], [0, 4, 0], [0, 0, 1]]), include_connectors=False)
    assert metadata["available"] and not metadata["answer_dependent"]
    assert len(metadata["words"]) == 5 and len(metadata["lines"]) == 3
    by_text = {w["text"]: w for w in metadata["words"]}
    assert len(by_text["123"]["token_indices"]) == 4
    assert by_text["123"]["token_indices"] in metadata["atomic_groups"]
    assert len(by_text["BIGWIDE"]["token_indices"]) == 40
    assert by_text["BIGWIDE"]["token_indices"] in metadata["atomic_groups_oversize"]
    assert all(2 <= len(g) <= 4 for g in metadata["atomic_groups"])
    assert any(b["value_text"] == "123" and b["support_text"] == "Total" for b in metadata["field_bundles"])
    assert len(metadata["readability_mask"]) == 1024


def test_no_ocr_and_dimension_mismatch_are_explicit(source):
    item, payload = source
    matrix = np.diag([4., 4., 1.])
    non_doc = a.build_structure_metadata(dict(item, dataset="InfoVQA_TRAIN"), matrix, include_connectors=False)
    assert not non_doc["available"] and not non_doc["words"]
    assert non_doc["reason"] == "dataset_has_no_connected_source_OCR"
    changed = copy.deepcopy(payload)
    changed["width"] = 512
    with patch.object(a, "read_source_ocr", return_value=(changed, None)):
        mismatch = a.build_structure_metadata(item, matrix, include_connectors=False)
    assert not mismatch["available"]
    assert "no_guessed_rescale" in mismatch["reason"]


def test_readability_is_exact_provided_projection_and_fit_only(source):
    item, _ = source
    metadata = a.build_structure_metadata(item, np.diag([4., 4., 1.]),
                    readability_affine=np.diag([0.5, 0.5, 1.]), include_connectors=False)
    value = next(w for w in metadata["words"] if w["text"] == "123")
    assert value["projected_ocr_height_512"] == 8
    assert not value["readability_silver"]
    localized = a.training_answer_readability(item, metadata)
    assert localized["available"] and localized["answer_dependent"]
    assert localized["any_matched_occurrence_passes_silver"] is False
    assert not localized["human_legibility_verified"]
    for role in ("val", "screen", "confirm", "dev"):
        with pytest.raises(ValueError, match="fit TRAIN"):
            a.training_answer_readability(dict(item, role=role), metadata)
    diagnostic = a.training_answer_readability(dict(item, role="val"), metadata, allow_validation=True)
    assert diagnostic["scope"] == "validation_diagnostic_only"
    assert not diagnostic["training_eligible"] and not diagnostic["checkpoint_selection_eligible"]
    for role in ("screen", "confirm", "dev"):
        with pytest.raises(ValueError, match="fit TRAIN"):
            a.training_answer_readability(dict(item, role=role), metadata, allow_validation=True)


def test_real_field_edit_protects_answer_question_and_requires_validation(source):
    item, _ = source
    metadata = a.build_structure_metadata(item, np.diag([4., 4., 1.]), include_connectors=False)
    candidate, reason = a.propose_field_edit(item, metadata)
    assert reason is None and candidate is not None
    assert candidate.metadata["original_text"] == "456"
    assert candidate.metadata["replacement_text"] != "456"
    assert candidate.metadata["candidate_requires_full_qa_validation"]
    assert not candidate.metadata["training_eligible"]
    assert not candidate.metadata["irrelevance_verified"]
    assert len(candidate.token_edit_mask) == 1024
    assert not set(candidate.metadata["edited_token_indices"]).intersection(candidate.metadata["protected_token_indices"])
    mask = np.asarray(candidate.edit_mask).astype(bool)
    original, edited, raw = map(np.asarray, (candidate.original_image, candidate.edited_image, candidate.source_image))
    assert np.array_equal(raw[~mask], original[~mask])
    assert np.array_equal(raw[~mask], edited[~mask])
    assert not np.array_equal(original[mask], edited[mask])
    with pytest.raises(ValueError, match="fit TRAIN"):
        a.propose_field_edit(dict(item, role="confirm"), metadata)
    validation, error = a.propose_field_edit(dict(item, role="val"), metadata, allow_validation=True)
    assert error is None and validation.metadata["scope"] == "validation_diagnostic_only"
    assert not validation.metadata["training_eligible"]
    assert validation.metadata["checkpoint_selection_requires_full_qa_validation"]
    with pytest.raises(ValueError, match="fit TRAIN"):
        a.propose_field_edit(dict(item, role="confirm"), metadata, allow_validation=True)
    absent, why = a.propose_field_edit(dict(item, answers=["not anywhere"]), metadata)
    assert absent is None and why == "cannot_protect_unlocalized_answer"


def test_connector_paths_are_extracted_from_actual_source_lines():
    pytest.importorskip("cv2")
    blank = Image.new("RGB", (256, 256), "white")
    none = a.extract_connector_paths(blank, np.diag([4., 4., 1.]), min_length_px=40)
    assert none["available"] and none["paths"] == []
    image = blank.copy()
    ImageDraw.Draw(image).line((20, 128, 230, 128), fill="black", width=3)
    found = a.extract_connector_paths(image, np.diag([4., 4., 1.]), min_length_px=40)
    assert found["paths"]
    assert not found["semantic_connector_validated"]
    for record in found["records"]:
        assert len(record["token_indices"]) >= 20
        assert all(set(endpoint).issubset(record["token_indices"]) for endpoint in record["endpoint_token_indices"])
