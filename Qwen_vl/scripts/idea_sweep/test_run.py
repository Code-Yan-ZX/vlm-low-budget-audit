from scripts.idea_sweep.run import compare_discovery, _series_arms, promotion_plan, supplemental_timing
from scripts.idea_sweep.storage import Store


def panel(candidate="medium768_bag", control="old_bag", delta=.04):
    manifest = {"datasets": {name: {
        "screen": [{"item_id": name + "_s"}],
        "dev": [{"item_id": name + "_d"}]} for name in ("Doc", "Text", "Info")}}
    rows = []
    for dataset, split in manifest["datasets"].items():
        for name, score, cost in ((candidate, .7 + delta, 200.), (control, .7, 300.)):
            for arm in _series_arms(name):
                rows.append(dict(phase="screen", cap=128, block=0, item=split["screen"][0]["item_id"],
                                 arm=arm, score=score, dataset=dataset))
            arms = ["bag11"] if name == "old_bag" else _series_arms(name)
            for arm in arms:
                for cap in (1, 16):
                    for block in range(3):
                        rows.append(dict(phase="medium_timing", cap=cap, block=block,
                            item=split["dev"][0]["item_id"], arm=arm, elapsed_ms=cost + cap * 40))
    return rows, manifest


def test_all_seeds_and_both_actual_latency_lengths_promote():
    rows, manifest = panel()
    value = compare_discovery(rows, manifest, "medium768_bag", "old_bag")
    assert value["promote"] and abs(value["delta_pp"] - 4) < 1e-6
    assert value["reason"] == "accuracy_and_cost"


def test_missing_weak_seed_cannot_be_cherry_picked():
    rows, manifest = panel()
    rows = [r for r in rows if not (r["phase"] == "screen" and r["arm"] == "medium768_bag37")]
    value = compare_discovery(rows, manifest, "medium768_bag", "old_bag")
    assert not value["promote"] and value["reason"] == "incomplete_discovery_or_seeds"


def test_no_promotion_without_fixed16_or_with_large_dataset_regression():
    rows, manifest = panel()
    no_fixed16 = [r for r in rows if not (r["cap"] == 16 and r["arm"] == "medium768_bag23")]
    assert compare_discovery(no_fixed16, manifest, "medium768_bag", "old_bag")["reason"] == "incomplete_fresh_timing"
    for row in rows:
        if row["phase"] == "screen" and row["item"] == "Info_s" and row["arm"].startswith("medium"):
            row["score"] = .67
    assert not compare_discovery(rows, manifest, "medium768_bag", "old_bag")["promote"]


def test_error_stays_zero_in_paired_denominator():
    rows, manifest = panel()
    for row in rows:
        if row["phase"] == "screen" and row["arm"] == "medium768_bag37":
            row["error"] = "inference failure"
    result = compare_discovery(rows, manifest, "medium768_bag", "old_bag")
    assert not result["promote"] and result["delta_pp"] < 0


def test_faster_ttft_does_not_hide_slower_fixed16():
    rows, manifest = panel(candidate="once_bicubic", control="rres512", delta=0)
    for row in rows:
        if row["cap"] == 16 and row["arm"] == "once_bicubic":
            row["elapsed_ms"] = 1500
    assert not compare_discovery(rows, manifest, "once_bicubic", "rres512")["promote"]


def test_missing_results_do_not_freeze_final_nonpromotion(tmp_path):
    rows,manifest=panel()
    store=Store(tmp_path/'results.sqlite')
    value=promotion_plan(tmp_path,store,manifest,'test',[("medium768_bag","old_bag")])
    assert value['status']=='pending_input' and not (tmp_path/'promotion_test.json').exists()
    for row in rows:
        payload={k:v for k,v in row.items() if k not in ('phase','item','arm','cap','block')}
        store.put(row['phase'],row['item'],row['arm'],payload,row['cap'],row['block'])
    value=promotion_plan(tmp_path,store,manifest,'test',[("medium768_bag","old_bag")])
    assert value['status']=='complete' and value['promoted']==['medium768_bag']
    assert (tmp_path/'promotion_test.json').exists()
    store.close()


def test_supplemental_timing_records_ready_latency_and_cap(monkeypatch,tmp_path):
    from scripts.idea_sweep import screen,runtime
    import time
    monkeypatch.setattr(runtime,'sync',lambda:None)
    def infer(*args,cap,**kwargs):
        return dict(token_ids=list(range(cap)),generation_ready_perf_counter=time.perf_counter()+.001),None
    monkeypatch.setattr(screen,'infer',infer)
    manifest={'datasets':{'Doc':{'dev':[dict(item_id='d',dataset='Doc',parent_id='p')]}}}
    store=Store(tmp_path/'results.sqlite')
    supplemental_timing(None,manifest,{},store,lambda **kw:None)
    rows=store.rows();assert len(rows)==12
    assert all(r['elapsed_ms']>0 and 'generation_ready_perf_counter' not in r for r in rows)
    supplemental_timing(None,manifest,{},store,lambda **kw:None)
    assert len(store.rows())==12
    store.close()


def test_one_pending_candidate_does_not_block_completed_candidate(tmp_path):
    rows,manifest=panel()
    store=Store(tmp_path/'results.sqlite')
    for row in rows:
        store.put(row['phase'],row['item'],row['arm'],
            {k:v for k,v in row.items() if k not in ('phase','item','arm','cap','block')},row['cap'],row['block'])
    value=promotion_plan(tmp_path,store,manifest,'mixed',[
        ('medium768_bag','old_bag'),('role_options','trainfullbag')])
    assert value['status']=='partial' and value['promoted']==['medium768_bag']
    assert value['pending_candidates']==['role_options']
    assert (tmp_path/'promotion_mixed/medium768_bag.json').exists()
    assert not (tmp_path/'promotion_mixed.json').exists()
    store.close()
