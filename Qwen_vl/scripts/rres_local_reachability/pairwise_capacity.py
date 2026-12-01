"""Count independent-parent support for within-question action ranking."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import hashlib
import json

from scripts.rres_keep_where.runner import BASELINE, BOXES, THUMBNAIL
from scripts.rres_local_reachability.diagnostic import ACTION_RUN, completed_db
from scripts.rres_local_reachability.strong_default import read_fit_dev
from scripts.rres_repair.common import ROOT, read

OUT = ROOT / 'Qwen_vl/outputs/rres_local_reachability/pairwise_capacity_cpu_20261127'
PROTOCOL = ROOT / 'docs/rres_pairwise_label_capacity_20261127.md'
EPS = 1e-9

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    manifest_path = ACTION_RUN / 'data/manifest.json'
    targets_path = ACTION_RUN / 'data/fit_dev_targets_private.json'
    scores_path = ACTION_RUN / 'fit_dev_scores.json'
    by_role = {role: [i for i in read(manifest_path)['items'] if i['role']==role] for role in ('fit','dev')}
    assert [len(by_role[r]) for r in ('fit','dev')] == [640,160]
    receipt = {}
    detailed = []
    with completed_db(ACTION_RUN,'inference_complete') as (db,_):
        data = read_fit_dev(db,targets_path,scores_path)
        for role,items in by_role.items():
            count=Counter()
            for item in items:
                scores = data[f'{role}_qa',item['id']]
                assert set(BOXES) <= set(scores) and {BASELINE,THUMBNAIL} <= set(scores)
                baseline=scores[BASELINE]
                if baseline['action']=='rres20':
                    assert baseline['prediction']==scores[THUMBNAIL]['prediction']
                    assert baseline['visual_tokens']==scores[THUMBNAIL]['visual_tokens']
                else:
                    assert baseline['action']=='uniform118'
                frame={name:scores[name]['score'] for name in BOXES}
                all_actions=frame | {BASELINE:baseline['score']}
                if baseline['action']!='rres20':
                    all_actions[THUMBNAIL]=scores[THUMBNAIL]['score']
                assert all(scores[name]['visual_tokens'] <= baseline['visual_tokens'] for name in frame)
                local_delta=[v-baseline['score'] for v in frame.values()]
                for label, group in [('local5',frame),('all_valid',all_actions)]:
                    gaps=[abs(a[1]-b[1]) for a,b in combinations(group.items(),2)]
                    strict=[x for x in gaps if x>EPS]
                    count[f'{label}_total_pairs']+=len(gaps)
                    count[f'{label}_strict_pairs']+=len(strict)
                    count[f'{label}_strict_at_least_0.3_pairs']+=sum(x>=.3-EPS for x in strict)
                    count[f'{label}_strict_at_least_0.6_pairs']+=sum(x>=.6-EPS for x in strict)
                    count[f'{label}_parents_with_strict']+=bool(strict)
                positive=[v for v in local_delta if v>EPS]
                negative=[v for v in local_delta if v< -EPS]
                top=max(frame.values())
                count['parents_any_local_gain']+=bool(positive)
                count['parents_any_local_loss']+=bool(negative)
                count['parents_both_gain_and_loss']+=bool(positive and negative)
                count['parents_positive_and_unique_best_local']+=bool(positive and sum(abs(v-top)<=EPS for v in frame.values())==1)
                count['parents_positive_and_multiple_best_local']+=bool(positive and sum(abs(v-top)<=EPS for v in frame.values())>1)
                count['parents_baseline_native']+=baseline['action']=='rres20'
                detailed.append({'id':item['id'],'parent':item['parent'],'role':role,
                                 'n_local_strict':sum(abs(a-b)>EPS for a,b in combinations(frame.values(),2)),
                                 'n_gain':len(positive),'n_loss':len(negative),
                                 'n_best_local':sum(abs(v-top)<=EPS for v in frame.values())})
            receipt[role]={'parents':len(items),**dict(count)}
    assert len({r['parent'] for r in detailed}) == 800
    result={'source_scope':'completed fit/dev only; no active confirmation answers',
            'sources_sha256':{str(p):digest(p) for p in (manifest_path,targets_path,scores_path,ACTION_RUN/'requests.sqlite',PROTOCOL,Path(__file__))},
            'counts':receipt,'new_training_or_gpu':False}
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (OUT/'parents.json').write_text(json.dumps(detailed,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
