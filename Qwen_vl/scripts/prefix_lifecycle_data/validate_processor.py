"""Verify metadata using the actual local processor, CPU only; no model load."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import numpy as np
from PIL import Image
from transformers import AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import smart_resize


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ids_sha(ids):return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-dir',required=True);ap.add_argument('--model-dir',required=True);args=ap.parse_args()
    out=Path(args.data_dir).resolve(); manifest=json.loads((out/'manifest.json').read_text());p=AutoProcessor.from_pretrained(args.model_dir,local_files_only=True)
    cfg=json.loads((Path(args.model_dir)/'config.json').read_text()); marker=cfg['vision_end_token_id']; image_marker=cfg['image_token_id']; rows=[]
    for d in manifest['documents']:
        images=[Image.open(x['image_path']).convert('RGB') for x in d['pages']]
        prompts=[];idsets=[]
        for q in d['questions']:
            content=[{'type':'image','image':x['image_path']} for x in d['pages']]+[{'type':'text','text':q['question']+'\nAnswer the question using the entire document. Give only the short answer. If the document cannot answer it, answer Not answerable.'}]
            rendered=p.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
            batch=p(text=[rendered],images=images,return_tensors='pt')
            ids=batch['input_ids'][0].tolist();grid=batch['image_grid_thw'].tolist()
            if grid!=[x['grid_thw'] for x in d['pages']]:raise ValueError(('grid mismatch',d['document_id'],grid))
            n=sum(t*h*w//4 for t,h,w in grid)
            if n!=d['native_tokens'] or ids.count(image_marker)!=n:raise ValueError('visual token count mismatch')
            ends=[i for i,t in enumerate(ids) if t==marker]
            if len(ends)!=d['page_count']:raise ValueError('one visual_end per page required')
            prefixlen=ends[-1]+1;prefix=ids[:prefixlen]
            prompts.append({'question_id':q['question_id'],'rendered_prompt':rendered,'input_token_count':len(ids),'visual_token_count':n,'shared_prefix_tokens':prefixlen,'prefix_end_token_id':marker,'shared_prefix_input_ids_sha256':ids_sha(prefix),'full_input_ids_sha256':ids_sha(ids),'question_suffix_ids':ids[prefixlen:]})
            idsets.append(ids);del batch
        prefixlen=prompts[0]['shared_prefix_tokens']
        same=all(x[:prefixlen]==idsets[0][:prefixlen] for x in idsets)
        if not same:raise ValueError('native common image prefix differs across questions')
        rr=[]
        # Explicit half-width/half-height rendering reference, then same native processor.
        for image in images:
            half=image.resize((max(1,image.width//2),max(1,image.height//2)),Image.Resampling.LANCZOS)
            batch=p.image_processor(images=[half],return_tensors='pt'); rr.append(batch['image_grid_thw'][0].tolist());del batch
        rows.append({'document_id':d['document_id'],'page_count':d['page_count'],'native_tokens':d['native_tokens'],'native_grid_thw':[x['grid_thw'] for x in d['pages']],'shared_prefix_equal_across_questions':same,'shared_prefix_tokens':prefixlen,'prefix_end_token_id':marker,'prompts':prompts,'rres_half_dimensions_grid_thw':rr,'rres_half_dimensions_tokens':sum(t*h*w//4 for t,h,w in rr)})
        print(d['document_id'],d['native_tokens'],prefixlen,flush=True)
        for image in images:image.close()
    result={'decision':'PASS','gpu_calls':0,'model_calls':0,'manifest_sha256':sha(out/'manifest.json'),'processor_class':type(p).__name__,'image_processor_class':type(p.image_processor).__name__,'model_dir':str(Path(args.model_dir).resolve()),'model_config_sha256':sha(Path(args.model_dir)/'config.json'),'preprocessor_config_sha256':sha(Path(args.model_dir)/'preprocessor_config.json'),'actual_processor_source':inspect.getsourcefile(type(p.image_processor)),'smart_resize_source':inspect.getsource(smart_resize),'metadata_matches_actual_processor':True,'prefix_definition':'through final image vision_end token; excludes all current/future question text','documents':rows}
    write(out/'processor_validation.json',result)

if __name__=='__main__':main()
