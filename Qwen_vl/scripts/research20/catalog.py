"""Frozen mechanism/arm mapping. Configuration variants never count as ideas."""
from __future__ import annotations


def arm(name, kind, idea=0, **kwargs):
    return dict(name=name,kind=kind,idea=idea,**kwargs)


ARMS={}
def add(a):
    assert a['name'] not in ARMS
    ARMS[a['name']]=a
    return a['name']


for name,side in [('full',1024),('rres',512),('dense768',768),('dense896',896)]:
    add(arm(name,'native',side=side,baseline='full'))
for name in ['eadp','divprune','cdpruner','visionzip','uniform','random','bag11','bag23','bag37']:
    add(arm(name,'native',side=1024,baseline=name))

IDEAS={}
def register(i,title,variants,*,kind='representation',main=None,control=None,key=None,reference='rres',**extra):
    names=[]
    for v in variants:
        name=f'i{i:02d}_{v}'
        names.append(add(arm(name,kind,idea=i,variant=v,key=key,k=256,**extra)))
    IDEAS[i]=dict(id=i,title=title,arms=names,main=f'i{i:02d}_{main or variants[0]}',
        control=f'i{i:02d}_{control or variants[1]}',reference=reference)


register(1,'Source-coordinate pixel packing',['source','packed'],kind='special')
register(2,'Independent visual-stream assignments',['candidate','shared','spatial','permuted'])
register(3,'Two representatives for projected covariance',['candidate','mean','medoids','random'])
register(4,'Interpolate missing vision FFN updates',['candidate','nearest','skip'],kind='special',reference='full')
register(5,'Cross-stream 3-bit quantization error feedback',['candidate','independent','shuffled'],kind='special',reference='full')
register(6,'Inter-region graph boundary representatives',['candidate','edge','degree','random'])
register(7,'Separate assignment metric from feature payload',['candidate','raw','random','payload'])
register(8,'Learned compressed-to-dense last-text-state transport',['seed11','seed23','seed37','identity','mean','shuffled'],kind='transport',control='identity')
for seed in (23,37):
    n=add(arm(f'i08_shuffled{seed}','transport',idea=8,variant='shuffled',seed=seed,k=256))
    IDEAS[8]['arms'].append(n)
register(9,'Adaptive variable-area spatial representation',['candidate','uniform','main','random'])
register(10,'Full vision queries with pooled KV landmarks',['candidate','harddrop'],kind='special',reference='full')
register(11,'Signed-vector cancellation KV coreset',['method','scalar','value_norm'],kind='decoder',key='influence',reference='attention_kv')
register(12,'Key variance correction of softmax cluster mass',['method','count'],kind='decoder',key='moments',reference='attention_kv')
register(13,'Full-support importance-sampled visual attention',['method','count','no_weight'],kind='decoder',key='importance_sample',reference='attention_kv')
for seed in (23,37):
    n=add(arm(f'i13_seed{seed}','decoder',idea=13,key='importance_sample',variant='method',seed=seed,k=256))
    IDEAS[13]['arms'].append(n)
    for v in ('count','no_weight'):
        n=add(arm(f'i13_{v}{seed}','decoder',idea=13,key='importance_sample',variant=v,seed=seed,k=256))
        IDEAS[13]['arms'].append(n)
register(14,'DeRoPE selection geometry with original retained keys',['method','rotated'],kind='decoder',key='phase',reference='attention_kv')
register(15,'Freeze visual hidden state and reproject each-layer KV',['method','compute_control'],kind='decoder',key='freeze',reference='full')
register(16,'Causal-order by compression interaction',['method','raster','reverse','full','full_raster','full_reverse'],kind='decoder',key='causal_order',reference='full')
for variant in ('random','full_random'):
    for seed in (11,23,37):
        n=add(arm(f'i16_{variant}{seed}','decoder',idea=16,key='causal_order',variant=variant,seed=seed,k=256))
        IDEAS[16]['arms'].append(n)
register(17,'Exact lazy top-K stability certificate',['method','dynamic'],kind='decoder',key='lazy_retrieval',reference='attention_kv')
register(18,'Generated-query evidence-use trigger for KV retirement',['method','fixed'],kind='decoder',key='retirement',reference='full')
for step in (4,8):
    n=add(arm(f'i18_fixed{step}','decoder',idea=18,key='retirement',variant='fixed',fixed_step=step,k=256))
    IDEAS[18]['arms'].append(n)
register(19,'Shared image-prefix KV with current-question compression',['method','full'],kind='decoder',key='shared_prefix',reference='attention_kv')
register(20,'Dense visual-KV graft into compressed text state',['method','hard','dense_pruned'],kind='decoder',key='graft',reference='full')
IDEAS[20]['diagnostic_only']=True
add(arm('attention_kv','decoder',key='attention_kv',variant='method',k=256))
add(arm('value_refit','decoder',key='value_refit',variant='method',k=256))
for original in ('full','rres','bag11','attention_kv','i19_method','i19_full'):
    add({**ARMS[original],'name':original+'_vcache','workload_only':True,'visual_cache':True})
add(arm('rres_prefix_vcache','decoder',key='shared_prefix',variant='full',side=512,k=256,workload_only=True,visual_cache=True))


def names(ideas=None,baselines=True):
    ids=set(IDEAS if ideas is None else ideas)
    return [n for n,a in ARMS.items() if not a.get('workload_only') and (a['idea'] in ids or (baselines and a['idea']==0))]


def workload_names(kind):
    if kind=='bundle':
        return ['full','rres','uniform','attention_kv']+[n for n,a in ARMS.items() if a['idea'] in (11,12,13,14,15,17,18,20)]
    if kind=='multiquestion':return ['full','rres','bag11','attention_kv','i19_method','i19_full','full_vcache','rres_vcache','bag11_vcache','attention_kv_vcache','i19_method_vcache','i19_full_vcache','rres_prefix_vcache']
    raise ValueError(kind)
