"""Select all remaining official questions and verify CPU prefix/mRoPE identity.

Original PDFs, rendered pixels, six questions and prior results stay immutable.
No model weights, GPU, predictions, external judge or answer-based selection.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
from types import SimpleNamespace


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def tdigest(x):return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--parent-data',required=True);ap.add_argument('--output-data',required=True);ap.add_argument('--model-dir',required=True);a=ap.parse_args()
    parent=Path(a.parent_data).resolve();out=Path(a.output_data).resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():raise FileExistsError('Supplement manifest already exists; do not overwrite a frozen stage')
    original=json.loads((parent/'manifest.json').read_text());official_path=parent/'source/official_data_samples.json';records=json.loads(official_path.read_text())
    # Only public question text, doc IDs, original row identities enter selection.
    public=[{'document_id':r['doc_id'],'source_row':i,'question':r['question'],'question_id':'mmlongdoc_github_%04d'%i} for i,r in enumerate(records)]
    del records
    old_ids={q['question_id'] for d in original['documents'] for q in d['questions']};salt='prefix_lifecycle_20261116_supplement_v1';selected=[];summary=[]
    for doc in original['documents']:
        allq=[r for r in public if r['document_id']==doc['document_id']];new=[r for r in allq if r['question_id'] not in old_ids]
        new.sort(key=lambda q:(hashlib.sha256((salt+'\0'+q['document_id']+'\0'+q['question']).encode()).hexdigest(),q['source_row']))
        if len(allq)>8:raise ValueError('Predeclared per-document maximum 8 exceeded')
        copy=json.loads(json.dumps(doc));copy['questions']=[{k:v for k,v in q.items() if k!='document_id'} for q in new];copy['question_count']=len(new);selected.append(copy)
        original_doc_ids={q['question_id'] for q in doc['questions']};newids={q['question_id'] for q in new}
        if original_doc_ids&newids or original_doc_ids|newids!={q['question_id'] for q in allq}:raise ValueError('Question set conservation failed')
        summary.append({'document_id':doc['document_id'],'official_questions':len(allq),'old_question_ids':sorted(original_doc_ids),'new_question_ids':[q['question_id'] for q in new],'new_questions':len(new),'native_tokens':doc['native_tokens'],'page_count':doc['page_count']})
    new_ids=[q['question_id'] for d in selected for q in d['questions']]
    if len(new_ids)!=17 or len(set(new_ids))!=17 or set(new_ids)&old_ids:raise ValueError('Expected exactly 17 disjoint remaining questions')
    selection={'stage':'supplement_v1','rule':'all remaining official questions for the same three fixed documents; hash order only; no score/answer/evidence-page selection','salt':salt,'parent_manifest_path':str(parent/'manifest.json'),'parent_manifest_sha256':sha(parent/'manifest.json'),'official_source_sha256':sha(official_path),'source_revision':original['source']['github_revision'],'questions_before':6,'new_questions':17,'all_questions':23,'natural_calls_expected':68,'fixed16_calls_expected':68,'excluded_question_ids':sorted(old_ids),'gold_read_for_selection':False,'documents':summary}
    write(out/'selection.json',selection)
    # Gold is accessed only after all identities and their conservation are durable.
    raw=json.loads(official_path.read_text());gold=[]
    for d in selected:
        for q in d['questions']:
            row=raw[q['source_row']]
            if row['question']!=q['question'] or row['doc_id']!=d['document_id']:raise ValueError('Selected identity/source mismatch')
            gold.append(dict(row,source_row=q['source_row'],question_id=q['question_id']))
    manifest={k:v for k,v in original.items() if k not in ('documents','gold_path','selection_sha256')}
    manifest.update(stage='supplement_v1',parent_manifest_path=str(parent/'manifest.json'),parent_manifest_sha256=sha(parent/'manifest.json'),excluded_question_ids=sorted(old_ids),selection_sha256=sha(out/'selection.json'),documents=selected,gold_path=str(out/'gold.json'),gold_not_in_model_input=True,expected_natural_answers=68,expected_fixed16_outputs=68,question_count=17)
    manifest['limitations']=original['limitations']+['same-document exploratory expansion after the initial six-question pilot; not independent confirmation','all remaining official questions included; no choice based on initial model failures']
    write(out/'manifest.json',manifest);write(out/'gold.json',{'source':original['source'],'questions':gold})
    (out/'source').mkdir(exist_ok=True)
    for name in ('official_eval_eval_score.py','official_data_samples.json','github_head.json'):
        shutil.copyfile(parent/'source'/name,out/'source'/name)
    # Actual local processor plus native mRoPE function; configuration only, no weights.
    import torch
    from transformers import AutoProcessor,AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel
    p=AutoProcessor.from_pretrained(a.model_dir,local_files_only=True);cfg=AutoConfig.from_pretrained(a.model_dir,local_files_only=True)
    fake=SimpleNamespace(config=cfg);validation=[];old_cpu=json.loads((parent/'processor_validation.json').read_text())
    old_grids={d['document_id']:d for d in old_cpu['documents']}
    suffix='\nAnswer the question using the entire document. Give only the short answer. If the document cannot answer it, answer Not answerable.'
    for doc in selected:
        variants=[]
        for variant,grid in [('native',[x['grid_thw'] for x in doc['pages']]),('rres_half_dimensions',old_grids[doc['document_id']]['rres_half_dimensions_grid_thw'])]:
            baseline_ids=None;baseline_pos=None;proof=[]
            for q in doc['questions']:
                content=[{'type':'image','image':x['image_path']} for x in doc['pages']]+[{'type':'text','text':q['question']+suffix}]
                rendered=p.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
                marker='<|prefix_lifecycle_placeholder|>'
                if marker in rendered or p.image_token in q['question']:raise ValueError('Reserved placeholder in question')
                for t,h,w in grid:rendered=rendered.replace(p.image_token,marker*(t*h*w//4),1)
                if p.image_token in rendered:raise ValueError('Unexpanded placeholder')
                rendered=rendered.replace(marker,p.image_token);ids=p.tokenizer(rendered,return_tensors='pt',truncation=False)['input_ids'];grids=torch.tensor(grid)
                pos,delta=Qwen3VLModel.get_rope_index(fake,ids,grids,attention_mask=torch.ones_like(ids));ends=(ids[0]==cfg.vision_end_token_id).nonzero().flatten()
                if len(ends)!=doc['page_count']:raise ValueError('Visual_end markers do not cover every full PDF page')
                boundary=int(ends[-1])+1;prefix=ids[:,:boundary];prefixpos=pos[:,:,:boundary]
                if baseline_ids is None:baseline_ids=prefix.clone();baseline_pos=prefixpos.clone()
                if not torch.equal(prefix,baseline_ids) or not torch.equal(prefixpos,baseline_pos):raise ValueError('Question changed original prefix IDs or mRoPE')
                proof.append({'question_id':q['question_id'],'input_token_count':ids.shape[1],'prefix_tokens':boundary,'prefix_ids_sha256':tdigest(prefix),'prefix_mrope_sha256':tdigest(prefixpos),'visual_token_count':int((ids==cfg.image_token_id).sum()),'mrope_delta':delta.tolist()})
            variants.append({'variant':variant,'all_question_prefix_ids_equal':True,'all_question_prefix_mrope_equal':True,'grid_thw':grid,'questions':proof})
        validation.append({'document_id':doc['document_id'],'new_questions':len(doc['questions']),'variants':variants})
        print(doc['document_id'],len(doc['questions']),'prefix IDs and mRoPE PASS',flush=True)
    result={'status':'PASS','model_weights_loaded':False,'GPU_calls':0,'model_generation_calls':0,'manifest_sha256':sha(out/'manifest.json'),'parent_manifest_sha256':sha(parent/'manifest.json'),'official_questions_set_conserved':True,'old_new_question_ids_disjoint':True,'all_17_new_questions_validated':True,'PDF_and_pixels_unchanged':True,'get_rope_index_source':inspect.getsourcefile(Qwen3VLModel.get_rope_index),'get_rope_index_source_sha256':sha(inspect.getsourcefile(Qwen3VLModel.get_rope_index)),'model_config_sha256':sha(Path(a.model_dir)/'config.json'),'documents':validation,'limitations':['Token expansion reuses exact prevalidated processor grids from unchanged PDF pixels; no new rendering or full image preprocessing.','mRoPE is computed by the installed native function with config only, not inferred from 1D sequence indices.','Compressed mean prefix uses the same deterministic original-position subset per question; GPU all-packet signature validation remains required.']}
    write(out/'processor_validation.json',result)
    entries=[{'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path)} for path in sorted(out.rglob('*')) if path.is_file() and path.name!='data_integrity.json']
    write(out/'data_integrity.json',{'stage':'supplement_v1','files':entries,'parent_manifest_sha256':sha(parent/'manifest.json'),'reused_complete_PDF_and_pixels':[{'document_id':d['document_id'],'pdf_path':d['pdf_path'],'pdf_sha256':d['pdf_sha256'],'pages':d['pages']} for d in selected],'code_path':str(Path(__file__).resolve()),'code_sha256':sha(__file__),'old6_new17_all23_conserved':True,'raw_answers_do_not_enter_inference_manifest':True})
    print(json.dumps({'output_data':str(out),'documents':3,'new_questions':17,'natural_expected':68,'fixed16_expected':68,'manifest_sha256':sha(out/'manifest.json')},indent=2))
if __name__=='__main__':main()
