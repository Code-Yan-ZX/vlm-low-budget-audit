"""CPU-only full-PDF panel preparation; run with system Python (PyMuPDF).

Selection uses document IDs, question text and metadata only. Gold and evidence
are accessed only after the fixed IDs have been written to selection.json.
The official GitHub sample version is used; HF's differing version is not mixed.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

SALT = 'prefix_lifecycle_20261116_v1'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')

def native_resize(h, w, minimum=65536, maximum=16777216):
    # Exact Qwen2VLImageProcessorFast smart_resize with factor=patch_size*merge_size=32.
    if max(h, w) / min(h, w) > 200:
        raise ValueError('aspect ratio > 200')
    hh, ww = round(h / 32) * 32, round(w / 32) * 32
    if hh * ww > maximum:
        beta = math.sqrt(h * w / maximum)
        hh, ww = max(32, math.floor(h / beta / 32) * 32), max(32, math.floor(w / beta / 32) * 32)
    elif hh * ww < minimum:
        beta = math.sqrt(minimum / (h * w))
        hh, ww = math.ceil(h * beta / 32) * 32, math.ceil(w * beta / 32) * 32
    return hh, ww

def digest(text):
    return hashlib.sha256((SALT+'\0'+text).encode()).hexdigest()

def main():
    import fitz
    ap=argparse.ArgumentParser(); ap.add_argument('--run-dir', required=True); ap.add_argument('--docs-dir', required=True); ap.add_argument('--max-native-tokens', type=int, default=20000); args=ap.parse_args()
    out=Path(args.run_dir).resolve()/'data'; src=out/'source'; out.mkdir(parents=True,exist_ok=True)
    gt_path=src/'official_data_samples.json'
    # Parse only prediction-independent columns for eligibility and selection.
    source_rows=json.loads(gt_path.read_text())
    questions=[{'document_id':r['doc_id'],'question':r['question'],'source_row':i} for i,r in enumerate(source_rows)]
    bydoc=collections.defaultdict(list)
    for q in questions: bydoc[q['document_id']].append(q)
    del source_rows
    tree=json.loads((src/'github_tree.json').read_text())['tree']
    official={i['path'].split('/')[-1]:i for i in tree if i['path'].startswith('data/documents/')}
    inventory=[]
    for name,item in sorted(official.items()):
        path=Path(args.docs_dir).resolve()/name
        r={'document_id':name,'question_count':len(bydoc[name]),'selection_hash':digest(name)}
        if not path.is_file(): r['error']='missing local PDF'; inventory.append(r); continue
        raw=path.read_bytes(); blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        r.update(pdf_path=str(path),pdf_sha256=hashlib.sha256(raw).hexdigest(),git_blob_sha1=blob,pdf_bytes=len(raw))
        if blob!=item['sha']: r['error']='official Git blob mismatch'; inventory.append(r); continue
        try:
            with fitz.open(path) as doc:
                pages=[]
                for i,page in enumerate(doc):
                    rect=(page.rect*fitz.Matrix(2,2)).irect
                    h,w=rect.height,rect.width; hh,ww=native_resize(h,w)
                    pages.append({'page_index':i,'width':w,'height':h,'resized_width':ww,'resized_height':hh,'native_tokens':hh*ww//1024,'grid_thw':[1,hh//16,ww//16]})
                r.update(pages=pages,page_count=len(pages),native_tokens=sum(p['native_tokens'] for p in pages),rendered_pixels=sum(p['height']*p['width'] for p in pages))
        except Exception as exc: r['error']=repr(exc)
        inventory.append(r)
    write(out/'inventory.json', {'render_dpi':144,'processor_pixels':{'min':65536,'max':16777216},'documents':inventory})
    eligible=[r for r in inventory if 'error' not in r and r['page_count']>=2 and r['question_count']>=2 and r['native_tokens']<=args.max_native_tokens]
    chosen=sorted(eligible,key=lambda r:r['selection_hash'])[:8]
    selection={'rule':{'salt':SALT,'render_dpi':144,'max_documents':8,'max_native_tokens':args.max_native_tokens,'min_pages':2,'min_questions':2,'document_rank':'sha256(salt NUL document_id)','question_rank':'sha256(salt NUL document_id NUL question); source_row tie break','selection_reads_gold_or_evidence':False,'complete_pdf':True},'selected':[]}
    for d in chosen:
        qq=sorted(bydoc[d['document_id']],key=lambda q:(digest(q['document_id']+'\0'+q['question']),q['source_row']))[:2]
        selection['selected'].append({'document_id':d['document_id'],'native_tokens':d['native_tokens'],'page_count':d['page_count'],'questions':[dict(q,question_id='mmlongdoc_github_%04d'%q['source_row']) for q in qq]})
    write(out/'selection.json',selection)
    # Only after selection.json is durable, retrieve gold for scoring. Never send to runner input.
    source_rows=json.loads(gt_path.read_text()); gold=[]; docs=[]
    for d,sel in zip(chosen,selection['selected']):
        images_dir=out/'images'/d['document_id'].removesuffix('.pdf'); images_dir.mkdir(parents=True,exist_ok=True)
        pages=[]
        with fitz.open(d['pdf_path']) as pdf:
            for p in d['pages']:
                image_path=images_dir/('page_%04d.png'%p['page_index'])
                if not image_path.exists(): pdf[p['page_index']].get_pixmap(dpi=144,colorspace=fitz.csRGB,alpha=False).save(image_path)
                image=fitz.Pixmap(image_path)
                if (image.height,image.width)!=(p['height'],p['width']): raise ValueError('render/metadata dimensions differ')
                pages.append(dict(p,image_path=str(image_path),image_sha256=sha(image_path)))
        for q in sel['questions']:
            row=source_rows[q['source_row']]
            gold.append(dict(row,source_row=q['source_row'],question_id=q['question_id']))
        docs.append({k:v for k,v in d.items() if k not in ['pages','selection_hash']}|{'pages':pages,'questions':sel['questions']})
    manifest={'schema_version':1,'source':{'github_revision':json.loads((src/'github_head.json').read_text())['sha'],'github_samples_sha256':sha(gt_path),'question_count':len(questions),'document_count':len(bydoc),'version_note':'GitHub 1082-question version; HF 1091-question version intentionally not mixed'},'selection_sha256':sha(out/'selection.json'),'render_dpi':144,'processor_native':True,'documents':docs,'gold_path':str(out/'gold.json'),'gold_not_in_model_input':True,'limitations':['exploratory length-constrained subset, not whole benchmark','no claim of model pretraining independence','project-external MMLong data has prior usage; old predictions were not inspected','no oracle page filtering or evidence truncation','official answer extraction uses GPT-4o; no external judge invoked in CPU preparation']}
    write(out/'gold.json',{'source':manifest['source'],'questions':gold}); write(out/'manifest.json',manifest)
    ok=[r for r in inventory if 'error'not in r]; bins=[0,20000,32768,65536,131072,262144,10000000]
    histogram=[{'lower_exclusive':lo,'upper_inclusive':hi,'documents':sum(lo<r['native_tokens']<=hi for r in ok)} for lo,hi in zip(bins[:-1],bins[1:])]
    summary={'decision':'PANEL_PREPARED_CPU_ONLY' if docs else 'HOLD_NO_ELIGIBLE_COMPLETE_DOCUMENT','gpu_calls':0,'model_calls':0,'render_dpi':144,'cap_native_tokens':args.max_native_tokens,'total_official_documents':len(inventory),'matched_available_pdfs':len(ok),'missing_or_mismatched':[{k:v for k,v in r.items() if k in ['document_id','error']} for r in inventory if 'error'in r],'eligible_documents':len(eligible),'selected_documents':len(docs),'selected_questions':sum(len(d['questions']) for d in docs),'selected_native_tokens':sum(d['native_tokens'] for d in docs),'selected_pages':sum(d['page_count'] for d in docs),'native_token_histogram':histogram,'token_min':min(r['native_tokens'] for r in ok),'token_max':max(r['native_tokens'] for r in ok),'page_min':min(r['page_count'] for r in ok),'page_max':max(r['page_count'] for r in ok),'documents':[{k:d[k] for k in ['document_id','native_tokens','page_count']} for d in docs]}
    write(out/'cpu_summary.json',summary); print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
