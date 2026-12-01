"""Important native decoder/stop regression checks; pixels have full-panel CPU proof."""
import time
import torch
import pytest
from scripts.pixel_readout_probe import run


def test_native_decoder_matches_frozen_stock_text_loop():
    from scripts.research20.test_decoder import fixture
    engine,packet=fixture()
    a=engine.prefill(packet['prep'],packet['V'],packet['DS'],None,deepstack=True)
    b=engine.prefill(packet['prep'],packet['V'],packet['DS'],None,deepstack=True)
    expected,_=engine.decode(a,8,ignore_eos=True)
    actual,trace=run.decode(engine,b,8,True,float('inf'))
    assert actual==expected and trace['cap_reached'] and not trace['stopped_on_eos']


def test_stop_criteria_and_native_decode_do_not_start_another_token(tmp_path,monkeypatch):
    sentinel=tmp_path/'STOP_REQUESTED';monkeypatch.setattr(run,'STOP_FILE',sentinel)
    run.check(float('inf'));sentinel.write_text('owner stop')
    with pytest.raises(InterruptedError): run.BoundStop(float('inf'))(torch.tensor([[1]]),None)
    with pytest.raises(TimeoutError):
        monkeypatch.setattr(run,'STOP_FILE',None);run.check(time.monotonic()-1)


def test_instructions_preserve_original_suffix_and_do_not_read_labels():
    public=dict(question='What is written?',image_path='/public/image.png')
    a=run.message(public,'rres512_generic')[-1]['value'];b=run.message(public,'rres512_neutral')[-1]['value']
    assert a==public['question']+'\n'+run.GENERIC+run.SUFFIX
    assert b==public['question']+'\n'+run.NEUTRAL+run.SUFFIX
    assert run.message(public,'full')==run.message(public,'rres512')==run.message(public,'lr512_up1024')
