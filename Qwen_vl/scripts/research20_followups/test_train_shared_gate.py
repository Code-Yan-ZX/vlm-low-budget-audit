"""Durability and identity gates for long native learning, with no model/GPU."""
import json
import pytest
from scripts.research20_followups import train_shared_gate as runner


def items():return [dict(item_id='fit_'+str(i),parent_id='parent_'+str(i),image_sha256='image_'+str(i)) for i in range(8)]


def test_checkpoint_cannot_change_arm_parent_order_or_protocol():
    roster=items()
    rows=[dict(step=i,item_id=roster[i]['item_id'],parent_id=roster[i]['parent_id'],
        decoder_no_parameter_grad=True,per_active_layer_grad_norm=[1.]*35) for i in range(8)]
    saved=dict(schema='shared_gate_training_checkpoint_v1',arm='local32',protocol_sha256='frozen',
        active_layers=list(runner.ACTIVE),rows=rows)
    assert len(runner.validate_checkpoint(saved,'local32','frozen',roster))==8
    with pytest.raises(ValueError,match='identity'):runner.validate_checkpoint(saved,'global32','frozen',roster)
    with pytest.raises(ValueError,match='identity'):runner.validate_checkpoint(saved,'local32','changed',roster)
    saved['rows'][2]['parent_id']='wrong_parent'
    with pytest.raises(ValueError,match='FIT order'):runner.validate_checkpoint(saved,'local32','frozen',roster)


def test_failed_and_orphan_updates_consume_budget(tmp_path):
    p=tmp_path/'events';p.mkdir()
    for name,state,ms in [('one','complete',100.),('two','failed',200.)]:
        (p/(name+'_update_local32_0.json')).write_text(json.dumps(dict(state=state,elapsed_ms=ms)))
    assert runner.update_work_spent(tmp_path)==pytest.approx(.3)
    (p/'three_update_local32_1.json').write_text(json.dumps(dict(state='running')))
    with pytest.raises(RuntimeError,match='Unknown'):runner.update_work_spent(tmp_path)


def test_qa_event_recovers_raw_output_without_a_second_model_call(tmp_path,monkeypatch):
    monkeypatch.setattr(runner.native,'sync',lambda:None)
    identity=runner.qa_identity(items()[0],'local32','frozen',False)
    count=[]
    def call():count.append(1);return dict(text='actual output',identity=identity,token_ids=[3,4])
    first,event=runner.durable_qa_event(tmp_path,'qa_dev_local32_fit_0',call,identity)
    again,recovered=runner.durable_qa_event(tmp_path,'qa_dev_local32_fit_0',call,identity)
    assert count==[1] and first==again and recovered['recovered_without_new_model_call'] is True
    raw=json.loads(open(event['artifact_path']).read())
    assert raw['raw_result']['text']=='actual output'
    assert raw['state']=='complete' and raw['elapsed_ms']>=0


def test_failed_qa_is_preserved_without_silent_regeneration(tmp_path,monkeypatch):
    monkeypatch.setattr(runner.native,'sync',lambda:None)
    identity=runner.qa_identity(items()[0],'full','frozen',False)
    calls=[]
    def fail():calls.append(1);raise RuntimeError('actual operation failed')
    with pytest.raises(RuntimeError,match='actual operation failed'):runner.durable_qa_event(tmp_path,'qa_failed',fail,identity)
    with pytest.raises(RuntimeError,match='no silent'):runner.durable_qa_event(tmp_path,'qa_failed',fail,identity)
    assert calls==[1]


def test_completed_prediction_must_match_real_budget_and_native_interface():
    item=items()[0]
    row=dict(identity=runner.qa_identity(item,'rres','frozen',False),actual_visual_count=256,
        ds_lengths=[256]*3,fresh_kv=True,answer_in_selection=False,native_positions=True,
        token_ids=[1],fixed_generation_length=False)
    runner.validate_qa(row,item,'rres','frozen',False)
    with pytest.raises(ValueError,match='identity'):runner.validate_qa(row,item,'full','frozen',False)
    row['ds_lengths']=[256,256,1024]
    with pytest.raises(ValueError,match='budget'):runner.validate_qa(row,item,'rres','frozen',False)


def test_complete_queue_rejects_a_duplicate_or_missing_key_even_when_scores_exist(tmp_path):
    (tmp_path/'protocol.json').write_text('{}')
    digest=runner.sha256(tmp_path/'protocol.json')
    fit=[dict(i,role='fit') for i in items()]
    dev=[dict(item_id='dev_'+str(i),parent_id='dev_parent_'+str(i),image_sha256='dev_image_'+str(i),role='dev') for i in range(6)]
    paths=[]
    for phase,arms,roster in [('dev_exploratory',runner.QA_ARMS,dev),('fit_positive_only',('full','exact_positive32'),fit)]:
        for arm in arms:
            for item in roster:
                n=576 if arm=='dense768' else 256 if arm=='rres' else 1024
                row=dict(identity=runner.qa_identity(item,arm,digest,phase=='fit_positive_only'),
                    phase=phase,arm=arm,item_id=item['item_id'],actual_visual_count=n,ds_lengths=[n]*3,
                    fresh_kv=True,answer_in_selection=False,native_positions=True,token_ids=[1],fixed_generation_length=False)
                p=runner.prediction_path(tmp_path,phase,arm,item);p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(row));paths.append(p)
    assert runner.validate_complete_queue(tmp_path,fit+dev)==82
    duplicate=paths[0].with_name('duplicate.json');duplicate.write_text(paths[0].read_text())
    with pytest.raises(RuntimeError,match='duplicate'):runner.validate_complete_queue(tmp_path,fit+dev)
    duplicate.unlink();paths[0].unlink()
    with pytest.raises(RuntimeError,match='incomplete'):runner.validate_complete_queue(tmp_path,fit+dev)
