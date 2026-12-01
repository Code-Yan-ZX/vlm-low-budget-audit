"""Complete all three frozen seeds at both intermediate encoder resolutions."""
from __future__ import annotations

from pathlib import Path
import time

from . import runtime


def infer_medium(engine,item,models,side,seed,cap=128,fixed=False):
    runtime.sync();start=time.perf_counter()
    ctx=runtime.prepare_context(engine,runtime.public_item(item),side=side)
    output=runtime.scorer_output(models[f'bag{seed}'],ctx)
    keep=runtime.score_keep(output['scores'])
    result=runtime.generate(engine,ctx,keep,cap,fixed)
    result['elapsed_ms']=1000*(result.pop('generation_ready_perf_counter')-start)
    result.update(source_visual_count=ctx['prep']['n_vis'],source_resolution=side,
                  student_seed=seed,selection_answer_dependent=False)
    return result


def run_extra(engine,manifest,models,store,progress=None,role='screen',sides=(768,896),seeds=(23,37)):
    for side in sides:
        for seed in seeds:
            arm=f'medium{side}_bag{seed}'
            for dataset,splits in manifest['datasets'].items():
                for item in splits[role]:
                    if store.has(role,item['item_id'],arm):continue
                    result=infer_medium(engine,item,models,side,seed)
                    result.update(score=runtime.score_item(item,result['text']),dataset=dataset,parent_id=item['parent_id'])
                    store.put(role,item['item_id'],arm,result)
                    if progress:progress(phase='medium_all_seeds',item=item['item_id'],arm=arm)
                if role!='screen':continue
                for item in splits['dev']:
                    for cap in (1,16):
                        if all(store.has('medium_timing',item['item_id'],arm,cap,b) for b in range(3)):continue
                        for _ in range(2):infer_medium(engine,item,models,side,seed,cap,True)
                        for block in range(3):
                            if store.has('medium_timing',item['item_id'],arm,cap,block):continue
                            result=infer_medium(engine,item,models,side,seed,cap,True)
                            result.update(dataset=dataset,parent_id=item['parent_id'])
                            store.put('medium_timing',item['item_id'],arm,result,cap,block)
    return dict(status='complete',sides=list(sides),seeds=list(seeds),role=role)
