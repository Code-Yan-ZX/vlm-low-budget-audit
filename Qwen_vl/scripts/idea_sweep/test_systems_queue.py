"""CPU execution of the queue with real crop/DP/cache/MLP/M13 mechanisms.

Tiny weights replace the GPU model; the CUDA profiler is the only execution
path explicitly stubbed. No test imports or loads a pretrained checkpoint.
"""
from contextlib import contextmanager
import json
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from . import systems_queue as q
from .storage import Store


class Attention(nn.Module):
    def forward(self, x, **kwargs):
        return .001 * (x + x.mean(0, keepdim=True))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.mlp = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.mlp.weight.copy_(torch.eye(2) * .002)

    def forward(self, x, **kwargs):
        x = x + self.attn(x)
        return x + self.mlp(x)


class Merger(nn.Module):
    def forward(self, x):
        return x.reshape(-1, 4, 2).mean(1)


class Visual(nn.Module):
    spatial_merge_size = 2
    deepstack_visual_indexes = [8, 16, 24]

    def __init__(self):
        super().__init__()
        self.patch_embed = SimpleNamespace(proj=nn.Linear(3, 2, bias=False))
        # M13 requires both callable patch_embed and its .proj weight.
        class Embed(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(3, 2, bias=False)
                with torch.no_grad():
                    self.proj.weight.fill_(.1)
            def forward(self, x):
                return self.proj(x)
        self.patch_embed = Embed()
        self.blocks = nn.ModuleList([Block() for _ in range(27)])
        self.deepstack_merger_list = nn.ModuleList([Merger() for _ in range(3)])
        self.merger = Merger()
        self.calls = 0

    def fast_pos_embed_interpolate(self, grid):
        return torch.zeros(int(grid.prod(-1).sum()), 2)

    def rot_pos_emb(self, grid):
        return torch.zeros(int(grid.prod(-1).sum()), 1)

    def forward(self, pv, grid_thw):
        self.calls += 1
        x, ds = self.patch_embed(pv), []
        for index, block in enumerate(self.blocks):
            x = block(x)
            if index in self.deepstack_visual_indexes:
                ds.append(self.deepstack_merger_list[self.deepstack_visual_indexes.index(index)](x))
        return self.merger(x), ds


class Tokenizer:
    padding_side = "right"
    eos_token_id = 2

    def __call__(self, text, **kwargs):
        return {"input_ids": torch.tensor([[3, 10 + sum(text.encode()) % 20]])}

    def decode(self, ids, **kwargs):
        return " ".join(map(str, ids))


def pixels(n):
    indices = torch.arange(n * 4, dtype=torch.float32)
    return torch.stack([indices / (n * 4), torch.ones_like(indices), indices.remainder(7) / 7], -1)


class Processor:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []
        self.fail = False

    def apply_chat_template(self, messages, **kwargs):
        return {"images": sum(row["type"] == "image" for row in messages),
                "question": messages[-1]["value"]}

    def __call__(self, text, images, **kwargs):
        self.calls.append(dict(text=text, images=images, kwargs=kwargs, padding_side=self.tokenizer.padding_side))
        if self.fail:
            raise RuntimeError("synthetic processor failure")
        assert kwargs["do_resize"] is False and kwargs["padding"] is True
        totals, cursor = [], 0
        for prompt in text:
            subset = images[cursor:cursor + prompt["images"]]
            totals.append(sum((im.width // 32) * (im.height // 32) for im in subset))
            cursor += prompt["images"]
        assert cursor == len(images)
        ids = torch.zeros(len(text), max(totals) + 2, dtype=torch.long)
        for index, n in enumerate(totals):
            ids[index, -n-1:-1] = 99
            ids[index, -1] = 3
        return dict(input_ids=ids, attention_mask=(ids != 0).long(),
                    image_grid_thw=torch.tensor([[1, im.height // 16, im.width // 16] for im in images]),
                    pixel_values=torch.cat([pixels((im.width // 32) * (im.height // 32)) for im in images]))

    def batch_decode(self, rows, **kwargs):
        return [self.tokenizer.decode([int(v) for v in row if int(v) != 2]) for row in rows]


class Engine:
    def __init__(self):
        self.inner = SimpleNamespace(visual=Visual().eval())
        self.text = SimpleNamespace(_deepstack_process=lambda hidden_states, visual_pos_masks, visual_embeds: hidden_states)
        self.tok = Tokenizer()
        self.image_token_id, self.eos_ids, self.side = 99, {2}, 1024
        self.prepares, self.encodes, self.prefills, self.stock_calls = 0, 0, 0, 0
        self.processor = Processor(self.tok)
        self.vlm = SimpleNamespace(processor=self.processor, _build_messages=lambda message, dataset: message,
                                   _move_inputs_to_model=lambda inputs: inputs)
        embedding = nn.Embedding(128, 2)
        self.model = SimpleNamespace(training=False, get_input_embeddings=lambda: embedding,
                                     generate=self.stock_generate)

    def prepare(self, message, dataset):
        self.prepares += 1
        n = (self.side // 32) ** 2
        ids = torch.tensor([[3] + [99] * n + [4]])
        return dict(pv=pixels(n), gthw=torch.tensor([[1, self.side // 16, self.side // 16]]),
                    n_vis=n, ids=ids, img_start=1, img_end=n+1, has_image=True,
                    question=message[-1]["value"])

    def encode(self, prep):
        self.encodes += 1
        return self.inner.visual(prep["pv"], grid_thw=prep["gthw"])

    def keep_sequence(self, prep, keep):
        return torch.cat([torch.tensor([0]), keep + 1, torch.tensor([prep["n_vis"] + 1])])

    def positions_full(self, prep):
        return torch.arange(prep["n_vis"] + 2).reshape(1, 1, -1).expand(3, -1, -1), None

    def prefill(self, prep, V, DS, keep, **kwargs):
        self.prefills += 1
        if V is None:
            V, DS = kwargs["V_sel"], kwargs["DS_sel"]
            assert len(V) == len(keep) and len(DS) == 3
        sequence = self.keep_sequence(prep, keep)
        state = SimpleNamespace(keep_idx=keep.clone(), keep_seq=sequence, ds_lengths=[len(keep)] * 3,
                                positions_prefill=self.positions_full(prep)[0][:, :, sequence],
                                lk=len(sequence), decode_positions=[], prep=prep)
        state.cache = SimpleNamespace(get_seq_length=lambda: state.lk + len(state.decode_positions))
        return state

    def decode(self, state, cap, ignore_eos=False):
        length = cap if ignore_eos else min(2, cap)
        first = int(self.positions_full(state.prep)[0].max()) + 1
        state.decode_positions = list(range(first, first + length - 1))
        ids = [7] * length
        return ids, self.tok.decode(ids)

    def stock_generate(self, **kwargs):
        self.stock_calls += 1
        V, DS = self.inner.visual(kwargs["pixel_values"], grid_thw=kwargs["image_grid_thw"])
        for ds in DS:
            self.text._deepstack_process(V, None, ds)
        cap = kwargs["max_new_tokens"]
        new = [7] * cap if "min_new_tokens" in kwargs else ([7, 7, 2][:cap])
        return torch.cat([kwargs["input_ids"], torch.tensor([new] * len(kwargs["input_ids"]))], -1)


class Runtime:
    def __init__(self):
        self.native = SimpleNamespace(low_resolution=self.low_resolution)

    @staticmethod
    @contextmanager
    def low_resolution(engine, side):
        before = engine.side
        engine.side = side
        try:
            yield
        finally:
            engine.side = before

    @staticmethod
    def sync(*args):
        pass

    @staticmethod
    def public_item(item):
        return {key: item[key] for key in ("dataset", "item_id", "image_path", "image_sha256", "question")}

    @staticmethod
    def message_for(item):
        assert set(item) == {"dataset", "item_id", "image_path", "image_sha256", "question"}
        return [dict(type="image", value=item["image_path"]), dict(type="text", value=item["question"])]

    @staticmethod
    def dataset_name(name):
        return name

    def prepare_context(self, engine, item, variant="stock", side=1024, image=None):
        assert q._sha(item["image_path"]) == item["image_sha256"]
        with self.low_resolution(engine, image.width if image is not None else side):
            prep = engine.prepare(self.message_for(item), item["dataset"])
        V, DS = engine.encode(prep)
        return q._encoded_context(self, engine, item, prep, V, DS)

    @staticmethod
    def stock_image(engine, public, side=1024):
        with Image.open(public["image_path"]) as source:
            width, height = source.size
            return source.convert("RGB").resize((side, side)), dict(
                source_to_output=[[side/width, 0, 0], [0, side/height, 0], [0, 0, 1]])

    @staticmethod
    def scorer_output(model, context):
        n = len(context["V"])
        # Spread top32 across the image; no private fields are accepted.
        cells = torch.arange(n, dtype=torch.float32)
        return {"scores": (-(cells.remainder(13) - 6).abs()).reshape(1, 1, -1)}

    @staticmethod
    def score_keep(scores, k):
        return scores.flatten().argsort(descending=True, stable=True)[:k].sort().values

    @staticmethod
    def generate(engine, context, keep, cap, fixed):
        prep = context["prep"]
        keep = torch.arange(prep["n_vis"]) if keep is None else keep
        state = engine.prefill(prep, context["V"], context["DS"], keep, deepstack=True)
        ids, text = engine.decode(state, cap, fixed)
        return dict(text=text, token_ids=ids, truncated=len(ids) >= cap, actual_visual_count=len(keep),
                    deepstack=True, ds_lengths=state.ds_lengths, keep_idx=keep.tolist(),
                    generation_ready_perf_counter=time.perf_counter())

    @staticmethod
    def score_item(item, text):
        return float(text == "7 7")


def make_manifest(tmp_path):
    path = tmp_path / "image.png"
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, 16:48] = 220
    Image.fromarray(image).save(path)
    base = dict(dataset="DocVQA_TRAIN", image_path=str(path), image_sha256=q._sha(path),
                question="what number?", answers=["7 7"], original_split="train", parent_id="page0")
    split = {role: [] for role in ("dev", "fit", "screen", "val", "confirm")}
    for role, count in (("dev", 4), ("fit", 1), ("screen", 1)):
        for index in range(count):
            item = dict(base, item_id=f"{role}{index}", role=role)
            if role == "fit":
                item["original_questions"] = [dict(question_id="a", question="What number?", answers=["7 7"]),
                                               dict(question_id="b", question="What year?", answers=["7 7"]),
                                               dict(question_id="c", question=" what number? ", answers=["7 7"])]
            split[role].append(item)
    return {"datasets": {"DocVQA_TRAIN": split}}


def teacher_cache(run, manifest):
    item = manifest["datasets"]["DocVQA_TRAIN"]["fit"][0]
    cache = run / "cache"
    cache.mkdir(exist_ok=True)
    path = cache / "teacher.pt"
    torch.save(dict(item_id=item["item_id"], role="fit", dataset=item["dataset"],
                    image_sha256=item["image_sha256"], teacher=torch.arange(1024).float(),
                    teacher_correctness=1.), path)
    entry = dict(path=str(path), sha256=q._sha(path), item_id=item["item_id"], role="fit")
    (cache / "index.json").write_text(json.dumps(dict(rows=[entry], complete=True)))
    return path


def test_stock_multiview_budget_deepstack_and_restoration(tmp_path):
    manifest = make_manifest(tmp_path)
    item = manifest["datasets"]["DocVQA_TRAIN"]["dev"][0]
    engine, rt = Engine(), Runtime()
    result = q.stock_generate_views(rt, engine, [item], [[Image.new("RGB", (256, 256)), Image.new("RGB", (512, 384))]])
    assert result["actual_visual_counts"] == [256]
    assert result["image_visual_counts"] == [64, 192]
    assert result["ds_audit"]["ds_injection_rows"] == [256] * 3
    assert result["token_ids_batch"] == [[7, 7]] and result["truncated"] == [False]
    assert engine.prefills == 0 and engine.stock_calls == 1
    assert engine.tok.padding_side == "right" and "padding_side" not in engine.tok.__dict__
    original = engine.text._deepstack_process
    engine.processor.fail = True
    with pytest.raises(RuntimeError, match="processor"):
        q.stock_generate_views(rt, engine, [item], [[Image.new("RGB", (512, 512))]])
    assert engine.text._deepstack_process is original
    assert engine.tok.padding_side == "right"
    assert not engine.inner.visual._forward_hooks


def test_system_queue_all_mechanisms_real_cpu_and_idempotent_resume(tmp_path, monkeypatch):
    rt, engine = Runtime(), Engine()
    manifest = make_manifest(tmp_path)
    teacher_cache(tmp_path, manifest)
    monkeypatch.setattr(q, "_runtime", lambda: rt)
    monkeypatch.setattr(q, "SCREEN_LIMIT", 1)
    monkeypatch.setattr(q, "FIT_LIMIT", 1)
    monkeypatch.setattr(q, "BATCH_REPEATS", 1)
    monkeypatch.setattr(q, "MULTIQUESTION_PAGES", 1)
    monkeypatch.setattr(q, "_cuda_mlp_profile", lambda *args: {"measurement": "CPU_TEST_PROFILE_STUB"})
    events = []
    with_store = Store(tmp_path / "test.sqlite")
    summary = q.run_system_screens(engine, tmp_path, manifest, {"bag11": object()}, with_store,
                                   lambda **event: events.append(event))
    rows = with_store.rows("systems")
    errors = [r for r in rows if r["status"] != "OK"]
    assert errors == [], [(r["arm"], r.get("error")) for r in errors]
    assert set(summary["ideas"]) == {"25", "26", "27", "28", "29"}
    assert not summary["confirmation"] and all(not s["confirmed"] for s in summary["ideas"].values())
    assert all(s["status"].startswith("HOLD") for s in summary["ideas"].values())
    assert all(row["image_sha256"] == manifest["datasets"]["DocVQA_TRAIN"]["fit"][0]["image_sha256"] for row in rows)
    crop = next(row for row in rows if row["arm"] == "i25_global_plus_crop")
    assert crop["actual_visual_counts"] == [256] and crop["roi"]["low_encoder_cost_included"]
    schedule = next(row for row in rows if row["arm"] == "i26_offline_schedule")
    assert schedule["answer_dependent"] and not schedule["deployable"]
    assert all(plan["cost_ms"] <= plan["budget_ms"] + 1e-8 for plan in schedule["plans"])
    assert any(row["arm"] == "i26_batch_k144_b4" for row in rows)
    depth = [row for row in rows if row["arm"].startswith("i27_teacher_depth") and row["cap"] == 128]
    assert len(depth) == 4 and all(row["keep_idx"] == list(range(768, 1024)) for row in depth)
    assert all(row["ds_lengths"] == [256] * 3 and row["answer_in_selection"] for row in depth)
    mlp = next(row for row in rows if row["arm"] == "i28_pixelvariance" and row["cap"] == 16)
    assert len(mlp["token_ids"]) == 16 and mlp["attention_token_count_unchanged"]
    assert all(value == [4096] for value in mlp["attention_rows"].values())
    assert all(value["executed_patch_rows"] == 2048 for value in mlp["mlp_audit"].values())
    cached = [row for row in rows if row["arm"] == "i29_rres512_fresh_vs_visual_cache" and row["cap"] == 16]
    assert len(cached) == 2 and [row["cached"]["cache_hit"] for row in cached] == [False, True]
    assert all(row["answer_identity"] and not row["language_kv_cached"] for row in cached)
    amortized = next(row for row in rows if row["arm"] == "i29_bag11_amortized")
    assert [p["distinct_questions"] for p in amortized["prefixes"]] == [1, 2]
    assert amortized["unsupported_question_counts"] == [4, 8]
    calls = (engine.encodes, engine.prepares, engine.prefills, engine.stock_calls)
    q.run_system_screens(engine, tmp_path, manifest, {"bag11": object()}, with_store, lambda **kwargs: None)
    assert calls == (engine.encodes, engine.prepares, engine.prefills, engine.stock_calls)
    assert with_store.count() == len(rows)
    assert all(not block.mlp._forward_hooks and "forward" not in block.mlp.__dict__ for block in engine.inner.visual.blocks)
    with_store.close()


def test_changed_teacher_or_source_is_rejected_durably(tmp_path):
    manifest = make_manifest(tmp_path)
    item = manifest["datasets"]["DocVQA_TRAIN"]["fit"][0]
    path = teacher_cache(tmp_path, manifest)
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        q._teacher_keep(tmp_path, item)
    store = Store(tmp_path / "errors.sqlite")
    records = q._Records(store, lambda **kwargs: None)
    Image.new("RGB", (4, 4)).save(item["image_path"])
    executed = []
    row = records.run(25, item, "changed", lambda: executed.append(1))
    assert row["status"] == "ERROR" and "SHA256" in row["error"] and not executed
    assert records.run(25, item, "changed", lambda: executed.append(1)) is row
    assert store.count() == 1
    store.close()


def test_mlp_failure_restores_attention_and_mlp_wrappers(tmp_path, monkeypatch):
    rt, engine = Runtime(), Engine()
    item = make_manifest(tmp_path)["datasets"]["DocVQA_TRAIN"]["fit"][0]
    original = engine.encode
    def broken(prep):
        engine.inner.visual.blocks[8].attn(prep["pv"][:10, :2])
        return original(prep)
    monkeypatch.setattr(engine, "encode", broken)
    with pytest.raises(ValueError, match="attention tokens"):
        q._mlp_action(rt, engine, item, {"bag11": object()}, "uniform", 1, True)
    for block in engine.inner.visual.blocks:
        assert not block.attn._forward_pre_hooks
        assert "forward" not in block.mlp.__dict__ and not hasattr(block.mlp, "_idea_sweep_sparse")
    with pytest.raises(ValueError, match="CUDA events"):
        q._cuda_mlp_profile(rt, engine, item)


def test_cache_partial_resume_rebuilds_only_visual_features(tmp_path, monkeypatch):
    rt, engine = Runtime(), Engine()
    manifest = make_manifest(tmp_path)
    monkeypatch.setattr(q, "MULTIQUESTION_PAGES", 1)
    store = Store(tmp_path / "resume.sqlite")
    records = q._Records(store, lambda **kwargs: None)
    q._screen29(rt, engine, manifest, {"bag11": object()}, records, tmp_path)
    count = store.count()
    # Simulate a crash after recording request 0 but before request 1/summary.
    name = "i29_rres512_fresh_vs_visual_cache"
    second = manifest["datasets"]["DocVQA_TRAIN"]["fit"][0]["item_id"] + ":sourceqa:b"
    store.db.execute("DELETE FROM calls WHERE phase='systems' AND item=? AND arm=? AND cap=16", (second, name))
    store.db.execute("DELETE FROM calls WHERE phase='systems' AND arm='i29_rres512_amortized' AND cap=16")
    store.db.commit()
    before = engine.encodes, engine.prefills
    records = q._Records(store, lambda **kwargs: None)
    q._screen29(rt, engine, manifest, {"bag11": object()}, records, tmp_path)
    assert engine.encodes - before[0] == 2  # visual rebuild + fresh comparator
    assert engine.prefills - before[1] == 2  # fresh and cached new-question KV
    row = records.existing[(second, name, 16, 0)]
    assert row["status"] == "OK" and row["cached"]["cache_hit"]
    assert row["resume_rebuild_outside_timing"] and not row["language_kv_cached"]
    assert store.count() == count
    # A crash only between the final request and its aggregate needs no model
    # execution at all; aggregate exactly the durable measured requests.
    before = engine.prepares, engine.encodes, engine.prefills
    store.db.execute("DELETE FROM calls WHERE phase='systems' AND arm='i29_rres512_amortized' AND cap=16")
    store.db.commit()
    q._screen29(rt, engine, manifest, {"bag11": object()}, q._Records(store, lambda **kwargs: None), tmp_path)
    assert before == (engine.prepares, engine.encodes, engine.prefills)
    assert store.count() == count
    store.close()


def test_queue_error_is_durable_and_independent_ideas_continue(tmp_path, monkeypatch):
    manifest = make_manifest(tmp_path)
    visited = []
    monkeypatch.setattr(q, "_runtime", Runtime)
    def failed(*args):
        raise RuntimeError("intentional mechanism failure")
    monkeypatch.setattr(q, "_screen25", failed)
    for number in (26, 27, 28, 29):
        def succeeding(*args, number=number):
            visited.append(number)
            return "HOLD_TEST_DIAGNOSTIC"
        monkeypatch.setattr(q, f"_screen{number}", succeeding)
    store = Store(tmp_path / "failure.sqlite")
    summary = q.run_system_screens(Engine(), tmp_path, manifest, {}, store, lambda **kwargs: None)
    assert visited == [26, 27, 28, 29]
    assert summary["ideas"]["25"]["status"] == "failed_or_partial"
    assert summary["ideas"]["25"]["errors"] == 1
    assert "intentional mechanism failure" in store.rows("systems")[0]["error"]
    assert json.loads((tmp_path / "systems_summary.json").read_text()) == summary
    store.close()


def test_staged_queue_preserves_prior_summaries_and_avoids_replay(tmp_path, monkeypatch):
    manifest = make_manifest(tmp_path)
    rt, engine = Runtime(), Engine()
    teacher_cache(tmp_path, manifest)
    monkeypatch.setattr(q, "_runtime", lambda: rt)
    for name in ("FIT_LIMIT", "SCREEN_LIMIT", "BATCH_REPEATS", "MULTIQUESTION_PAGES"):
        monkeypatch.setattr(q, name, 1)
    monkeypatch.setattr(q, "_cuda_mlp_profile", lambda *args: {"measurement": "CPU_TEST_PROFILE_STUB"})
    store = Store(tmp_path / "staged.sqlite")
    progress = []
    first = q.run_system_screens(engine, tmp_path, manifest, {"bag11": object()}, store,
                                 lambda **event: progress.append(event), idea_ids=(29, 25))
    assert list(first["ideas"]) == ["29", "25"]
    assert [event["idea"] for event in progress if event["status"] == "running"] == [29, 25]
    first_rows = store.rows("systems")
    assert {row["idea"] for row in first_rows} == {29, 25}
    calls = engine.prepares, engine.encodes, engine.prefills, engine.stock_calls
    repeated = q.run_system_screens(engine, tmp_path, manifest, {"bag11": object()}, store,
                                    lambda **event: None, idea_ids=(29, 25))
    assert calls == (engine.prepares, engine.encodes, engine.prefills, engine.stock_calls)
    assert repeated["ideas"] == first["ideas"] and store.rows("systems") == first_rows
    second = q.run_system_screens(engine, tmp_path, manifest, {"bag11": object()}, store,
                                  lambda **event: None, idea_ids=(26, 27, 28))
    assert set(second["ideas"]) == {"25", "26", "27", "28", "29"}
    assert second["latest_requested_ideas"] == [26, 27, 28]
    assert second["ideas"]["25"] == first["ideas"]["25"]
    assert second["ideas"]["29"] == first["ideas"]["29"]
    assert all(row["status"] == "OK" for row in store.rows("systems"))
    assert [row for row in store.rows("systems") if row["idea"] in (25, 29)] == first_rows
    assert json.loads((tmp_path / "systems_summary.json").read_text()) == second
    for bad in ([], [25, 25], [30], [True], ["25"]):
        with pytest.raises(ValueError, match="idea_ids"):
            q.run_system_screens(engine, tmp_path, manifest, {}, store, lambda **event: None, idea_ids=bad)
    store.close()
