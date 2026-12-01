"""Native low-RGB capture, controlled upsampling/readout prompts, bounded QA.

Default CPU qualification; GPU requires --execute. No student or training.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace, MethodType

import torch
from PIL import Image
from transformers import AutoProcessor, AutoConfig, StoppingCriteria, StoppingCriteriaList

QWEN = Path(__file__).resolve().parents[2]
for path in (QWEN, QWEN/'VLMEvalKit'):
    if str(path) not in sys.path: sys.path.insert(0, str(path))

ARMS = ('full', 'rres512', 'lr512_up1024', 'rres512_generic', 'rres512_neutral')
GENERIC = 'Read the exact text at the location named in the question. Do not substitute a nearby label.'
NEUTRAL = 'Please use the provided image to give a direct, clear, and concise answer to the question.'
SUFFIX = '\nPlease answer concisely with short words or phrases when possible.'
STOP_FILE = None


def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def tensor_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def rgb_sha(image):
    return hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');os.replace(tmp,path)


class Records:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/'events.jsonl'
    def emit(self,phase,**values):
        row=dict(phase=phase,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**values)
        with self.path.open('a') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno())
        atomic_json(self.root/'status.json',row)


def check(deadline):
    if STOP_FILE is not None and STOP_FILE.exists(): raise InterruptedError('Owner STOP_REQUESTED')
    if time.monotonic()>deadline: raise TimeoutError('Post-load 900-second budget exhausted')


class BoundStop(StoppingCriteria):
    def __init__(self,deadline): self.deadline=deadline
    def __call__(self,input_ids,scores,**kwargs): check(self.deadline);return False


def sync(device):
    if torch.device(device).type=='cuda': torch.cuda.synchronize(device)


def message(public,arm):
    extra=GENERIC if arm=='rres512_generic' else NEUTRAL if arm=='rres512_neutral' else ''
    prompt=public['question']+ ('\n'+extra if extra else '') + SUFFIX
    return [{'type':'image','value':public['image_path']},{'type':'text','value':prompt}]


class CaptureProcessor:
    def __init__(self,original): self.original=original;self.images=None
    def __getattr__(self,name): return getattr(self.original,name)
    def __call__(self,*args,**kwargs):
        self.images=kwargs.get('images')
        return self.original(*args,**kwargs)


@contextmanager
def processor_capture(engine,explicit_image=None):
    vlm=engine.vlm;original=vlm.processor;proxy=CaptureProcessor(original)
    existed='_processor_inputs' in vlm.__dict__;previous=vlm.__dict__.get('_processor_inputs')
    vlm.processor=proxy
    if explicit_image is not None:
        def process(self,messages):
            text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            values=self.processor(text=text,images=[explicit_image],do_resize=False,return_tensors='pt')
            return self._move_inputs_to_model(values)
        vlm._processor_inputs=MethodType(process,vlm)
    try: yield proxy
    finally:
        vlm.processor=original
        if existed: vlm._processor_inputs=previous
        elif '_processor_inputs' in vlm.__dict__: del vlm._processor_inputs


def stock_rgb(engine,public,side=512):
    from scripts.paired_pruning.runtime import low_resolution
    from vlmeval.vlm.qwen3_vl.model_fixed_res import expand2square
    from qwen_vl_utils import process_vision_info
    with low_resolution(engine,side):
        messages=engine.vlm._build_messages(message(public,'rres512'),dataset='TextVQA_VAL')
        images,_,_=process_vision_info(messages,image_patch_size=16,return_video_kwargs=True,return_video_metadata=True)
        mean=engine.vlm.processor.image_processor.image_mean
        return expand2square(images[0],tuple(int(x*255) for x in mean)).resize((side,side))


def pixels(engine,public,arm,explicit_image=None):
    from scripts.paired_pruning.runtime import low_resolution
    side=1024 if arm in ('full','lr512_up1024') else 512
    if arm=='lr512_up1024' and explicit_image is None:
        explicit_image=stock_rgb(engine,public,512).resize((1024,1024),Image.Resampling.BICUBIC)
    with low_resolution(engine,side), processor_capture(engine,explicit_image) as capture:
        prep=engine.prepare(message(public,arm),'TextVQA_VAL')
    rgb=capture.images[0]
    if rgb.size!=(side,side) or prep['n_vis']!=(side//32)**2:
        raise AssertionError('Actual native RGB/grid budget changed')
    return prep,rgb


def cpu_engine(model_path):
    from vlmeval.vlm.qwen3_vl.model_fixed_res import Qwen3VLChatFixedRes
    from model.native_qwen3 import NativeEngine
    vlm=object.__new__(Qwen3VLChatFixedRes)
    vlm.processor=AutoProcessor.from_pretrained(model_path,local_files_only=True)
    vlm.model=SimpleNamespace(device=torch.device('cpu'),dtype=torch.bfloat16)
    vlm.min_pixels=vlm.max_pixels=1024*1024;vlm.system_prompt=None
    engine=object.__new__(NativeEngine);engine.vlm=vlm;engine.model=vlm.model
    config=AutoConfig.from_pretrained(model_path,local_files_only=True)
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
    engine.inner=SimpleNamespace(visual=SimpleNamespace(dtype=torch.bfloat16),config=config)
    engine.inner.get_rope_index=MethodType(Qwen3VLModel.get_rope_index,engine.inner)
    engine.image_token_id=config.image_token_id
    return engine


def cpu_qualify(manifest,args):
    engine=cpu_engine(args.model);rows=[];asset=args.run_dir/'pixel_snapshot';asset.mkdir(parents=True,exist_ok=True)
    for item in manifest['items']:
        if sha256(item['image_path'])!=item['image_sha256']: raise ValueError('Source image changed')
        prep,rgb=pixels(engine,item,'rres512')
        reentered,_=pixels(engine,item,'rres512',explicit_image=rgb)
        if not all(torch.equal(prep[k],reentered[k]) for k in ('ids','gthw','pv')):
            raise AssertionError('Actual512 RGB reentry IDs/grid/normalized pixels not exact')
        explicit=stock_rgb(engine,item,512)
        if rgb_sha(explicit)!=rgb_sha(rgb): raise AssertionError('Native stock RGB capture differs from explicit helper')
        up,up_rgb=pixels(engine,item,'lr512_up1024');high,_=pixels(engine,item,'full')
        if not torch.equal(up['ids'],high['ids']) or not torch.equal(engine.positions_full(up)[0],engine.positions_full(high)[0]):
            raise AssertionError('CPU LRup and full native IDs/mRoPE differ')
        path=asset/(item['item_id']+'_native512.png');rgb.save(path)
        hashes={}
        for arm in ('rres512_generic','rres512_neutral'):
            other,other_rgb=pixels(engine,item,arm)
            if not torch.equal(prep['pv'],other['pv']) or rgb_sha(rgb)!=rgb_sha(other_rgb):
                raise AssertionError('Prompt changed image pixels')
            hashes[arm+'_prompt_tokens']=len(engine.vlm.processor.tokenizer(message(item,arm)[-1]['value'])['input_ids'])
        rows.append(dict(item_id=item['item_id'],actual512_rgb_sha256=rgb_sha(rgb),normalized512_sha256=tensor_sha(prep['pv']),
            up1024_rgb_sha256=rgb_sha(up_rgb),normalized_up1024_sha256=tensor_sha(up['pv']),full_up_ids_positions_exact=True,
            actual512_png=str(path.resolve()),actual512_png_sha256=sha256(path),grid_thw=prep['gthw'].tolist(),
            reentry_ids_grid_normalized_exact=True,prompt_pixels_identical=True,**hashes))
    report=dict(status='PASS',GPU_calls=0,model_weight_loads=0,manifest_sha256=sha256(args.manifest),
        recipe='qwenutils smart resize + stock gray square + stock PIL resize; captured at real processor ingress',rows=rows)
    atomic_json(args.run_dir/'cpu_pixel_qualification.json',report)
    return report


def freeze(args,manifest):
    import transformers, qwen_vl_utils
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    from transformers.models.qwen2_vl import image_processing_qwen2_vl_fast
    root=args.run_dir/'source_snapshot';root.mkdir(parents=True,exist_ok=True)
    paths=list(Path(__file__).parent.glob('*.py'))+[args.manifest,args.old_targets,args.run_dir/'cpu_pixel_qualification.json']
    from scripts.paired_pruning.runtime import source_paths
    paths += source_paths()
    paths += [QWEN/'VLMEvalKit/vlmeval/config.py']
    for relative in ('model/native_qwen3.py','scripts/paired_pruning/runtime.py','scripts/student_transfer/runtime.py',
        'VLMEvalKit/vlmeval/vlm/qwen3_vl/model_fixed_res.py','VLMEvalKit/vlmeval/vlm/qwen3_vl/model.py'):
        paths.append(QWEN/relative)
    paths += [Path(inspect.getfile(modeling_qwen3_vl)),Path(inspect.getfile(image_processing_qwen2_vl_fast))]
    paths += list(Path(inspect.getfile(qwen_vl_utils)).parent.glob('*.py'))
    paths += list((args.run_dir/'pixel_snapshot').glob('*.png'))
    paths += [p for p in (args.manifest.parent/'instruction_token_actual.json',) if p.exists()]
    paths += list(args.model.glob('*.json'))
    entries=[]
    for i,p in enumerate(sorted(set(x.resolve() for x in paths))):
        dest=root/f'{i:03d}_{p.name}';shutil.copyfile(p,dest);entries.append(dict(source=str(p),snapshot=str(dest),sha256=sha256(dest)))
    for p in (QWEN.parent/'AGENTS.md',QWEN.parent/'docs/RESEARCH_CURRENT.md'):
        shutil.copyfile(p,root/('navigation_'+p.name))
    atomic_json(args.run_dir/'freeze.json',dict(files=entries,manifest_sha256=sha256(args.manifest),
        old_targets_sha256=sha256(args.old_targets),transformers=transformers.__version__,torch=torch.__version__,
        model_path=str(args.model),no_training=True,model_weights_stat=[dict(name=p.name,size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in args.model.glob('*.safetensors')]))


def decode(engine,state,cap,fixed,deadline):
    tokens=[];logits=state.logits;eos=None
    for step in range(cap):
        check(deadline);token=int(logits.argmax(-1).item())
        if not fixed and token in engine.eos_ids: eos=token;break
        tokens.append(token)
        if len(tokens)>=cap: break
        cp=state.lk+step
        out=engine.text(input_ids=torch.tensor([[token]],device=logits.device),
            attention_mask=torch.ones(1,cp+1,dtype=torch.long,device=logits.device),
            position_ids=torch.full((3,1,1),cp+state.rope_delta,dtype=torch.long,device=logits.device),
            past_key_values=state.cache,cache_position=torch.tensor([cp],device=logits.device))
        logits=engine.model.lm_head(out.last_hidden_state[:,-1:])
    return tokens,dict(stopped_on_eos=eos is not None,eos_token_id=eos,cap_reached=len(tokens)==cap)


def audit_after(engine,prep,rgb):
    return dict(actual_rgb_sha256=rgb_sha(rgb),normalized_pixels_sha256=tensor_sha(prep['pv']),
                actual_visual_count=prep['n_vis'],grid_thw=prep['gthw'].cpu().tolist(),
                positions_sha256=tensor_sha(engine.positions_full(prep)[0]))


def infer(engine,item,arm,cap,fixed,deadline,records,rep=None,phase='natural_answer',pixel_proofs=None):
    check(deadline);records.emit('call_started',item_id=item['item_id'],arm=arm,cap=cap,fixed=fixed,rep=rep,kind=phase)
    sync(engine.model.device);start=time.perf_counter()
    prep,rgb=pixels(engine,item,arm);sync(engine.model.device);preprocessed=time.perf_counter()
    V,DS=engine.encode(prep);sync(engine.model.device);encoded=time.perf_counter()
    state=engine.prefill(prep,V,DS,None,deepstack=True,pos='mrope3d');sync(engine.model.device);prefilled=time.perf_counter()
    tokens,trace=decode(engine,state,cap,fixed,deadline);sync(engine.model.device);done=time.perf_counter()
    raw=dict(item_id=item['item_id'],arm=arm,token_ids=tokens,text=engine.tok.decode(tokens,skip_special_tokens=True),
        generated_length=len(tokens),cap=cap,fixed_generation_length=fixed,rep=rep,truncated=not fixed and len(tokens)==cap,
        ttft_logits_ready_ms=(prefilled-start)*1000,total_ms=(done-start)*1000,
        stages_ms=dict(preprocess=(preprocessed-start)*1000,encoder=(encoded-preprocessed)*1000,prefill=(prefilled-encoded)*1000,decode=(done-prefilled)*1000),**trace,no_gold_access=True)
    records.emit('raw_answer',**raw)
    audit=audit_after(engine,prep,rgb)
    if pixel_proofs is not None and arm!='full':
        expected=pixel_proofs[item['item_id']]['normalized_up1024_sha256' if arm=='lr512_up1024' else 'normalized512_sha256']
        if audit['normalized_pixels_sha256']!=expected:
            raise AssertionError('Runtime normalized encoder pixels differ from frozen CPU native proof')
    if len(DS)!=3 or any(len(x)!=prep['n_vis'] for x in DS) or state.ds_lengths!=[prep['n_vis']]*3:
        raise AssertionError('Three native DeepStack streams lost alignment')
    records.emit(phase,**raw,**audit,prompt_tokens=len(engine.tok(message(item,arm)[-1]['value'])['input_ids']),
        peak_allocated=torch.cuda.max_memory_allocated(engine.model.device),peak_reserved=torch.cuda.max_memory_reserved(engine.model.device))
    return tokens


def gpu_gates(engine,manifest,targets,deadline,records):
    # Two fixed items x full/Rres x (native direct / native stock) = 8 generations.
    for item in manifest['items'][:2]:
        for arm in ('full','rres512'):
            check(deadline);prep,rgb=pixels(engine,item,arm);V,DS=engine.encode(prep)
            full=engine.prefill(prep,V,DS,None,deepstack=True,pos='mrope3d')
            all_keep=engine.prefill(prep,V,DS,torch.arange(len(V),device=V.device),deepstack=True,pos='mrope3d')
            if not torch.equal(full.logits,all_keep.logits) or full.ds_lengths!=[len(V)]*3:
                raise AssertionError('All-retained native V/DeepStack prefill identity failed')
            generated,_=decode(engine,full,8,False,deadline)
            stock=engine.model.generate(**prep['inputs'],max_new_tokens=8,do_sample=False,
                stopping_criteria=StoppingCriteriaList([BoundStop(deadline)]))
            stock_ids=stock[0,prep['ids'].shape[1]:].tolist();clean=[]
            for token in stock_ids:
                if token in engine.eos_ids: break
                clean.append(token)
            expected=targets[item['item_id']][arm]['token_ids'][:8]
            records.emit('identity_gate',item_id=item['item_id'],arm=arm,token_ids=generated,stock_token_ids=clean,
                expected_old_prefix=expected,passed=generated==clean==expected,all_retained_streams_exact=True)
            if generated!=clean or generated!=expected: raise AssertionError('Old/current/stock first8 generation mismatch')
            up,up_rgb=pixels(engine,item,'lr512_up1024');high,high_rgb=pixels(engine,item,'full')
            if up['n_vis']!=1024 or not torch.equal(engine.positions_full(up)[0],engine.positions_full(high)[0]):
                raise AssertionError('LRup/full native positions do not match')
            del prep,V,DS,full,all_keep,stock
    gc.collect();torch.cuda.empty_cache()


def execute(args,manifest,records):
    from scripts.student_transfer.runtime import load_engine
    load_started=time.monotonic()
    engine=load_engine(str(args.model));started=time.monotonic();deadline=started+args.postload_seconds
    targets={x['item_id']:x for x in json.loads(args.old_targets.read_text())['items']}
    pixel_proofs={x['item_id']:x for x in json.loads((args.run_dir/'cpu_pixel_qualification.json').read_text())['rows']}
    records.emit('loaded',postload_limit=args.postload_seconds,model=str(args.model),
        model_load_seconds=started-load_started,allocated_memory=torch.cuda.memory_allocated(engine.model.device),
        reserved_memory=torch.cuda.memory_reserved(engine.model.device))
    gpu_gates(engine,manifest,targets,deadline,records)
    items={x['item_id']:x for x in manifest['items']}
    for item in manifest['items']:
        for arm in ARMS[2:]:
            torch.cuda.reset_peak_memory_stats(engine.model.device)
            infer(engine,item,arm,128,False,deadline,records,pixel_proofs=pixel_proofs)
    for item_id in manifest['timing_item_ids']:
        for rep in range(3):
            # deterministic rotating order, fixed before any new model output.
            order=ARMS[rep:]+ARMS[:rep]
            for arm in order:
                torch.cuda.reset_peak_memory_stats(engine.model.device)
                infer(engine,items[item_id],arm,16,True,deadline,records,rep,'fixed_timing',pixel_proofs)
    records.emit('complete',new_natural_answers=96,fixed_timing_calls=120,gate_generation_calls=8,
        postload_seconds=time.monotonic()-started,no_training=True,scientific_scope='Exposed diagnostic; no method or causal sampling claim')


def main():
    global STOP_FILE
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--old-targets',type=Path,required=True);parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path,required=True);parser.add_argument('--postload-seconds',type=int,default=900)
    parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    if not 1<=args.postload_seconds<=900: parser.error('Budget must be 1..900 seconds')
    STOP_FILE=args.run_dir/'STOP_REQUESTED';records=Records(args.run_dir)
    if (args.run_dir/'execution_started.json').exists(): raise RuntimeError('Never overwrite an existing attempt')
    manifest=json.loads(args.manifest.read_text())
    if len(manifest['items'])!=32 or len(manifest['timing_item_ids'])!=8: raise ValueError('Fixed 32-parent/8-timing panel required')
    forbidden={'answer','answers','gold','student','stratum','stratum_audit_only'}
    if any(forbidden.intersection(x) for x in manifest['items']): raise ValueError('Model manifest contains nonpublic selection/answer fields')
    if not (args.run_dir/'cpu_pixel_qualification.json').exists(): cpu_qualify(manifest,args)
    proof=json.loads((args.run_dir/'cpu_pixel_qualification.json').read_text())
    if proof['status']!='PASS' or proof['manifest_sha256']!=sha256(args.manifest): raise ValueError('CPU pixel proof identity mismatch')
    records.emit('cpu_qualified',model_weights_loaded=False,GPU_started=False,new_natural_expected=96,fixed_expected=120)
    if not args.execute:return
    freeze(args,manifest);atomic_json(args.run_dir/'execution_started.json',dict(pid=os.getpid()))
    try:execute(args,manifest,records)
    except Exception as exc:
        records.emit('stopped',error=repr(exc),traceback=traceback.format_exc(),incomplete=True);raise


if __name__=='__main__':main()
