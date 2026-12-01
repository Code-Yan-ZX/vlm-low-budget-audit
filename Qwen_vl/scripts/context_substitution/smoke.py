"""Small synthetic GPU integration check before freezing any research run."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from scripts.paired_pruning.artifacts import atomic_json, sha256
from scripts.idea_sweep import runtime as rt
from .encoder import encode_context
from .run import ARMS, fixed_keep, infer, prepare_pixels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    items=[]
    for index in range(2):
        rng=np.random.default_rng(119+index)
        im=Image.fromarray(rng.integers(0,256,(384,512,3),dtype=np.uint8))
        draw=ImageDraw.Draw(im)
        draw.rectangle((30,30,450,180),fill='white')
        draw.text((40,60),f'Example {index}: 12345',fill='black',font_size=32)
        p=out/f'image{index}.png'
        im.save(p)
        items.append(dict(dataset='DocVQA_TRAIN',item_id=f'synthetic{index}',
            question='What is the number?',image_path=str(p),image_sha256=sha256(p)))
    engine=rt.load_engine()
    raster,_=rt.stock_image(engine,items[0])
    prep=prepare_pixels(engine,items[0],image=raster)
    V,DS=engine.encode(prep)
    encoded=encode_context(engine.inner.visual,prep,torch.arange(1024,device=V.device),mode='drop')
    differences=[float((a.float()-b.float()).abs().max()) for a,b in zip((V,*DS),(encoded.V,*encoded.DS))]
    if not all(torch.allclose(a,b,rtol=.005,atol=.015625) for a,b in zip((V,*DS),(encoded.V,*encoded.DS))):
        raise ValueError('Synthetic fullkeep native identity failed')
    result=dict(fullkeep_max_abs=differences,arms={})
    del V,DS,encoded,prep
    for arm in ARMS:
        row=infer(engine,items[0],arm,donor=items[1],cap=2,fixed=True)
        result['arms'][arm]=dict(elapsed_ms=row['elapsed_ms'],text=row['text'],
            actual_visual_count=row['actual_visual_count'],ds_lengths=row['ds_lengths'],
            native_positions=row['native_positions'],metadata=row['context_metadata'])
        print(json.dumps(dict(arm=arm,elapsed_ms=row['elapsed_ms'])),flush=True)
    result['passed']=True
    atomic_json(out/'result.json',result)


if __name__=='__main__':
    main()
