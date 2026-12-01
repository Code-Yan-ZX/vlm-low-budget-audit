"""CPU regression contracts for source integrity and split-aware orchestration."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from torch import nn

from scripts.idea_sweep import augment_cache as aug, input_queue as inputs, routing, screen
from scripts.idea_sweep.storage import Store
from scripts.paired_pruning.artifacts import sha256


def _panel(run, fit_count=1, val_count=1):
    cache = run / "cache"
    cache.mkdir(parents=True)
    split = {role: [] for role in ("fit", "val", "dev", "screen", "confirm")}
    entries = []
    for role, count in (("fit", fit_count), ("val", val_count)):
        for index in range(count):
            name = f"{role}{index}"
            image = run / f"{name}.png"
            Image.new("RGB", (64, 64), (index, 10 if role == "fit" else 20, 40)).save(image)
            item = dict(item_id=name, parent_id=name + "_parent", dataset="DocVQA_TRAIN", role=role,
                        image_path=str(image), image_sha256=sha256(image), original_split="train",
                        question="Read the date", answers=["accepted"])
            split[role].append(item)
            row = dict(item_id=name, parent_id=item["parent_id"], role=role, dataset=item["dataset"],
                       image_sha256=item["image_sha256"], group=item["dataset"],
                       features=torch.zeros(4, 1024, 2), question=torch.zeros(2, 2),
                       question_content=torch.zeros(2, 2), teacher=torch.ones(1024),
                       answer_readability=dict(available=True, training_eligible=role == "fit"),
                       readability_mask=True, readability_source="source_OCR_projection_silver")
            path = cache / (name + ".pt")
            torch.save(row, path)
            entries.append(dict(path=str(path), sha256=sha256(path), **{k: item[k] for k in
                                ("item_id", "parent_id", "role", "dataset")}))
    (cache / "index.json").write_text(json.dumps(dict(rows=entries, complete=True)))
    return dict(datasets={"DocVQA_TRAIN": split}), entries


@pytest.mark.parametrize("reader", ["input", "augmentation"])
def test_cache_readers_reject_changed_payload_before_any_model_call(tmp_path, reader):
    manifest, entries = _panel(tmp_path)
    path = Path(entries[0]["path"])
    path.write_bytes(path.read_bytes() + b"unapproved change")
    with pytest.raises(ValueError, match="SHA|bytes changed"):
        if reader == "input":
            inputs.input_rosters(tmp_path, manifest)
        else:
            aug.build_augmentations(None, tmp_path, manifest)


def test_input_rosters_keep_negative_silver_and_do_not_invent_missing_labels(tmp_path):
    manifest, entries = _panel(tmp_path)
    for index, entry in enumerate(entries):
        row = torch.load(entry["path"], weights_only=False)
        if index == 0:
            row["readability_mask"] = False
        else:
            row.pop("readability_mask")
            row["pending"] = {"readability_mask": "no_source_OCR_match"}
        torch.save(row, entry["path"])
        entry["sha256"] = sha256(entry["path"])
    (tmp_path / "cache/index.json").write_text(json.dumps(dict(rows=entries, complete=True)))
    result = inputs.input_rosters(tmp_path, manifest)
    assert len(result["fit"]) == 1 and result["fit"][0]["readability_mask"] is False
    assert result["val"] == [] and not result["fit"][0]["human_legibility_verified"]
    report = json.loads((tmp_path / "input_rosters.json").read_text())
    assert report["coverage"][1]["reason"] == "no_source_OCR_match"


@pytest.mark.parametrize("reader", ["input", "augmentation"])
def test_cache_label_source_image_must_match_current_manifest(tmp_path, reader):
    manifest, entries = _panel(tmp_path)
    row = torch.load(entries[0]["path"], weights_only=False)
    row["image_sha256"] = "different_source"
    torch.save(row, entries[0]["path"])
    entries[0]["sha256"] = sha256(entries[0]["path"])
    (tmp_path / "cache/index.json").write_text(json.dumps(dict(rows=entries, complete=True)))
    with pytest.raises(ValueError, match="image SHA"):
        if reader == "input":
            inputs.input_rosters(tmp_path, manifest)
        else:
            aug.build_augmentations(None, tmp_path, manifest)


def test_numeric_rival_skips_semantically_equal_numeric_aliases():
    candidate = inputs.with_numeric_negative(dict(role="fit", answers=["1000", "1,001"]))
    assert candidate["silver_numeric_negative"] == "1002"
    assert inputs.numeric_negative(candidate) == "1002"
    exhausted = inputs.with_numeric_negative(dict(role="val", answers=["1000", *[f"1,00{i}" for i in range(1, 10)]]))
    assert "silver_numeric_negative" not in exhausted


def test_intervention_resume_preserves_exact_candidate_pixels(tmp_path):
    public = dict(item_id="a", dataset="DocVQA_TRAIN", question="q", image_path="unused", image_sha256="unused")
    image = Image.new("RGB", (10, 10), "white")
    first = aug._saved_public(public, image, tmp_path, "candidate")
    assert aug._saved_public(public, image.copy(), tmp_path, "candidate") == first
    with pytest.raises(ValueError, match="pixels differ"):
        aug._saved_public(public, Image.new("RGB", (10, 10), "black"), tmp_path, "candidate")
    with Image.open(first["image_path"]) as preserved:
        assert preserved.getpixel((0, 0)) == (255, 255, 255)


def test_empty_or_unknown_evaluation_jobs_never_become_completed_experiments(tmp_path):
    manifest, _ = _panel(tmp_path)
    (tmp_path / "input_training").mkdir()
    (tmp_path / "input_training/ledger.json").write_text(json.dumps(dict(jobs={})))
    (tmp_path / "routing").mkdir()
    (tmp_path / "routing/summary.json").write_text(json.dumps(dict(jobs=[])))
    (tmp_path / "p0_report.json").write_text(json.dumps(dict(timing={"bag11": {"1": 10.}})))
    store = Store(tmp_path / "eval.sqlite")
    assert inputs.evaluate_inputs(None, tmp_path, manifest, store)["status"] == "pending_training"
    assert routing.evaluate_routers(None, tmp_path, manifest, {}, store)["status"] == "pending_training"
    for role in ("fit", "val", "dev"):
        with pytest.raises(ValueError, match="held-out"):
            inputs.evaluate_inputs(None, tmp_path, manifest, store, role=role)
        with pytest.raises(ValueError, match="held-out"):
            routing.evaluate_routers(None, tmp_path, manifest, {}, store, role=role)
    with pytest.raises(ValueError, match="Unknown"):
        inputs.evaluate_inputs(None, tmp_path, manifest, store, job_keys=["misspelled"])
    with pytest.raises(ValueError, match="Unknown"):
        routing.evaluate_routers(None, tmp_path, manifest, {}, store, job_keys=["misspelled"])
    assert store.count() == 0
    store.close()


def test_zero_item_input_panel_is_partial_even_with_a_valid_checkpoint(tmp_path, monkeypatch):
    manifest, _ = _panel(tmp_path)
    directory = tmp_path / "input_training"
    directory.mkdir()
    checkpoint = directory / "example.pt"
    torch.save({}, checkpoint)
    (directory / "ledger.json").write_text(json.dumps(dict(jobs={"example": dict(status="trained",
        checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint))})))
    monkeypatch.setattr(inputs, "load_trained_input", lambda *args: (nn.Linear(1, 1), {}))
    store = Store(tmp_path / "empty.sqlite")
    result = inputs.evaluate_inputs(SimpleNamespace(model=SimpleNamespace(device="cpu")), tmp_path,
                                    manifest, store, role="confirm")
    assert result["status"] == "partial" and result["coverage"]["example"] == {"expected": 0, "actual": 0}
    store.close()


def test_routing_label_payload_requires_its_published_checksum(tmp_path, monkeypatch):
    manifest, _ = _panel(tmp_path)
    directory = tmp_path / "routing"
    directory.mkdir()
    item = manifest["datasets"]["DocVQA_TRAIN"]["fit"][0]
    identity = {key: item[key] for key in ("item_id", "parent_id", "role", "dataset", "image_sha256")}
    path = directory / (item["item_id"] + ".pt")
    torch.save(dict(**identity, provenance_sha256="fixture"), path)
    (directory / "label_index.json").write_text(json.dumps(dict(items={item["item_id"]: dict(
        identity=identity, path=str(path), sha256="0" * 64)})))
    monkeypatch.setattr(routing, "_provenance", lambda *args: {"sha256": "fixture"})
    with pytest.raises(ValueError, match="payload/identity changed"):
        routing.train_routers(None, tmp_path, manifest, {}, None)


def test_input_training_keeps_fit_val_separate_and_binds_resume_to_cache(tmp_path, monkeypatch):
    manifest, entries = _panel(tmp_path, 4, 2)
    source = tmp_path / "source"
    source.mkdir()
    (source / "protocol.json").write_text("{}")
    monkeypatch.setattr(screen, "SOURCE", source)
    calls = []
    def train(engine, fit, val, prepare, directory, kind, seed, steps, **kwargs):
        assert all(item["role"] == "fit" for item in fit)
        assert all(item["role"] == "val" for item in val)
        assert not {item["parent_id"] for item in fit} & {item["parent_id"] for item in val}
        calls.append((kind, tuple(i["item_id"] for i in fit), tuple(i["item_id"] for i in val)))
        directory.mkdir(parents=True)
        checkpoint = directory / "checkpoint.pt"
        torch.save(dict(kind=kind), checkpoint)
        return dict(status="complete", checkpoint=str(checkpoint))
    monkeypatch.setattr(inputs, "train_input_adapter", train)
    ledger = inputs.train_inputs(None, tmp_path, manifest, steps=2, seeds=(11,))
    assert ledger["status"] == "complete" and len(calls) == 5
    inputs.train_inputs(None, tmp_path, manifest, steps=2, seeds=(11,))
    assert len(calls) == 5
    row = torch.load(entries[0]["path"], weights_only=False)
    row["readability_mask"] = False
    torch.save(row, entries[0]["path"])
    entries[0]["sha256"] = sha256(entries[0]["path"])
    (tmp_path / "cache/index.json").write_text(json.dumps(dict(rows=entries, complete=True)))
    with pytest.raises(ValueError, match="provenance changed"):
        inputs.train_inputs(None, tmp_path, manifest, steps=2, seeds=(11,))
    assert len(calls) == 5


@pytest.mark.parametrize("upgrade", [False, True])
def test_router_uses_only_public_inputs_and_charges_low_encode_on_both_paths(tmp_path, monkeypatch, upgrade):
    manifest, _ = _panel(tmp_path)
    item = manifest["datasets"]["DocVQA_TRAIN"]["fit"][0]
    item["teacher"] = "PRIVATE"
    operations = []
    def context(engine, source, arm):
        operations.append(arm)
        return dict(prep=dict(n_vis=256 if arm == "rres512" else 1024), arm=arm)
    def features(ctx, public, mode):
        assert set(public) == {"dataset", "item_id", "image_path", "image_sha256", "question"}
        assert ctx["arm"] == "rres512"
        return torch.tensor([1., 2.])
    def keep(engine, ctx, arm, models):
        assert arm == "bag23" and ctx["arm"] == "full"
        return torch.arange(256)
    def generate(engine, ctx, keep, cap, fixed):
        operations.append("generate:" + ctx["arm"])
        assert cap == 16 and fixed
        return dict(text="prediction", token_ids=[7] * 16, actual_visual_count=256,
                    generation_ready_perf_counter=time.perf_counter())
    monkeypatch.setattr(routing, "context_for", context)
    monkeypatch.setattr(routing, "feature_vector", features)
    monkeypatch.setattr(routing, "keep_for", keep)
    monkeypatch.setattr(routing.runtime, "sync", lambda: None)
    monkeypatch.setattr(routing.runtime, "generate", generate)
    cp = dict(kind="repair_break", mode="base", mean=torch.zeros(2), scale=torch.ones(2),
              seed=23, cost_weight=.00005, min_net_gain=.01)
    logits = torch.tensor([[20., -20.]]) if upgrade else torch.tensor([[-20., 20.]])
    result = routing.infer_router(None, item, {}, lambda x: logits, cp, 10., 16, True)
    assert operations == (["rres512", "full", "generate:full"] if upgrade else ["rres512", "generate:rres512"])
    assert result["upgraded"] is upgrade and result["low_encoder_always_charged"]
    assert not result["decision_uses_answer"] and result["elapsed_ms"] > 0


@pytest.mark.parametrize("edited_val_correct", [False, True])
def test_augmentation_preserves_base_rows_and_validates_val_edit_without_relabeling_fit(tmp_path, monkeypatch, edited_val_correct):
    manifest, original_entries = _panel(tmp_path)
    original_hashes = {entry["path"]: sha256(entry["path"]) for entry in original_entries}
    split = manifest["datasets"]["DocVQA_TRAIN"]
    split["fit"][0]["answers"] += ["fit_rival_a", "fit_rival_b", "fit_rival_c"]
    split["val"][0]["answers"] += ["VAL_PRIVATE_RIVAL"]
    calls, proposals, pools = [], [], []
    def prepare(engine, public, variant="stock", **kwargs):
        assert set(public) == {"dataset", "item_id", "image_path", "image_sha256", "question"}
        stage = ("shifted" if "image" in kwargs else "edited" if public["image_path"].endswith("_edit.png")
                 else "control" if public["image_path"].endswith("_control.png") else "original")
        calls.append((public["item_id"], stage))
        number = ("original", "control", "shifted", "edited").index(stage)
        V = torch.full((1024, 2), float(number))
        return dict(V=V, DS=[V.clone() for _ in range(3)], stage=stage, public=public)
    def generate(engine, ctx, keep, cap):
        valid = not (ctx["stage"] == "edited" and ctx["public"]["item_id"] == "val0" and not edited_val_correct)
        return dict(text="accepted" if valid else "wrong", truncated=False)
    def propose(item, structure, allow_validation=False):
        assert allow_validation is (item["role"] == "val")
        proposals.append((item["role"], allow_validation))
        return SimpleNamespace(original_image=Image.new("RGB", (64, 64), "white"),
                               edited_image=Image.new("RGB", (64, 64), "black"),
                               token_edit_mask=[True] + [False] * 1023,
                               metadata=dict(training_eligible=False, validation_only=allow_validation,
                                             candidate_requires_full_qa_validation=True)), None
    def option(engine, item, pool, row):
        pools.append(pool[:])
        return dict(eligible=False, reason="test_has_no_option_model")
    model = nn.Embedding(20, 2)
    engine = SimpleNamespace(tok=lambda text, **kwargs: {"input_ids": torch.tensor([[3, 4]])},
                             model=SimpleNamespace(get_input_embeddings=lambda: model))
    monkeypatch.setattr(aug.runtime, "prepare_context", prepare)
    monkeypatch.setattr(aug.runtime, "generate", generate)
    monkeypatch.setattr(aug.runtime, "score_item", lambda item, text: float(text in item["answers"]))
    monkeypatch.setattr(aug.runtime, "stock_image", lambda *args: (Image.new("RGB", (1024, 1024)),
                                                                {"source_to_output": [[16, 0, 0], [0, 16, 0], [0, 0, 1]]}))
    monkeypatch.setattr(aug, "build_structure_metadata", lambda item, affine: {"available": True})
    monkeypatch.setattr(aug, "propose_field_edit", propose)
    monkeypatch.setattr(aug, "option_view", option)
    audit = aug.build_augmentations(engine, tmp_path, manifest)
    assert audit["complete"] and proposals == [("fit", False), ("val", True)]
    assert all("VAL_PRIVATE_RIVAL" not in pool for pool in pools)
    assert len(calls) == 8
    assert audit["eligible_counts"]["irrelevant_consistency"] == {"fit": 1, "val": int(edited_val_correct)}
    assert all(sha256(path) == digest for path, digest in original_hashes.items())
    index = json.loads((tmp_path / "cache/index.json").read_text())
    for entry in index["rows"]:
        assert Path(entry["path"]).parent.name == "augmented" and sha256(entry["path"]) == entry["sha256"]
        row = torch.load(entry["path"], weights_only=False)
        view = row["variant_inputs"]["irrelevant_consistency"]
        assert row["role"] == entry["role"]
        assert view["edit_metadata"]["training_eligible"] is False
        assert view["edit_metadata"]["validation_only"] is (row["role"] == "val")
        assert view["unchanged_mask"].sum() == 1023
        assert not torch.equal(row["features"], view["aug_features"])
    aug.build_augmentations(engine, tmp_path, manifest)
    assert len(calls) == 8  # checksum-verified resume performs no new inference
