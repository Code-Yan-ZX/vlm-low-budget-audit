"""CPU-only mathematical gates; no model or GPU work."""
import unittest
import tempfile
import json
from pathlib import Path
import torch
from scripts.research20_followups import sparse_l0_attention_cost as cost


def fixture(singletons=False):
    generator=torch.Generator().manual_seed(71);n=12;start=2;end=14;length=17
    labels=torch.arange(n) if singletons else torch.tensor([0,1,2,0,1,2,0,1,2,0,1,2])
    k=int(labels.max())+1;groups=[(labels==j).nonzero().flatten() for j in range(k)]
    width=max(map(len,groups));indices=torch.zeros(k,width,dtype=torch.long);valid=torch.zeros_like(indices,dtype=torch.bool)
    for j,g in enumerate(groups):indices[j,:len(g)]=g;valid[j,:len(g)]=True
    rows=torch.tensor([0,1,2,4,8,13,14,16])
    return dict(q=torch.randn(4,len(rows),4,generator=generator,dtype=torch.float64),
        keys=torch.randn(2,length,4,generator=generator,dtype=torch.float64),
        values=torch.randn(2,length,4,generator=generator,dtype=torch.float64),
        rows=rows,anchors=torch.tensor([int(g[0]) for g in groups]),labels=labels,
        indices=indices,valid=valid,size=valid.sum(-1),start=start,end=end,scaling=.5)


class OperatorGates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_all_arms_against_independent_fp64(self):
        p=fixture()
        for arm in cost.ARMS:
            actual,_=cost.run_operator(p,arm,chunk=3,accum_dtype=torch.float64)
            self.assertTrue(torch.allclose(actual,cost.oracle(p,arm),atol=1e-12,rtol=1e-12),arm)
    def test_K_equals_N(self):
        p=fixture(True);target=cost.oracle(p,'exact_dense')
        for arm in cost.ARMS:
            actual,_=cost.run_operator(p,arm,accum_dtype=torch.float64)
            self.assertTrue(torch.allclose(actual,target,atol=1e-12,rtol=1e-12))
    def test_chunk_identity(self):
        p=fixture();one,_=cost.run_operator(p,'prefix_prefix_count',chunk=1,accum_dtype=torch.float64)
        many,_=cost.run_operator(p,'prefix_prefix_count',chunk=8,accum_dtype=torch.float64)
        self.assertTrue(torch.allclose(one,many,atol=1e-12,rtol=1e-12))
    def test_suffix_alias(self):
        p=fixture();whole,_=cost.run_operator(p,'whole_prefix_count',accum_dtype=torch.float64)
        prefix,_=cost.run_operator(p,'prefix_prefix_count',accum_dtype=torch.float64)
        self.assertTrue(torch.allclose(whole[-2:],prefix[-2:],atol=1e-12,rtol=1e-12))
        self.assertGreater((whole[2:-2]-prefix[2:-2]).abs().max().item(),1e-4)
    def test_visible_mass_and_zero(self):
        p=fixture();m=cost.visible_mass(p,p['rows'])
        self.assertTrue(torch.equal(m.sum(-1),(p['rows']-p['start']+1).clamp(min=0,max=12)))
        output,_=cost.run_operator(p,'prefix_prefix_count',accum_dtype=torch.float64)
        self.assertTrue(torch.isfinite(output).all())
    def test_GQA_native_repeat(self):
        x=torch.arange(2*5*4).reshape(1,2,5,4)
        self.assertTrue(torch.equal(cost.repeat_kv(x,2),x.repeat_interleave(2,1)))
    def test_no_unused_prefix_in_whole(self):
        whole=cost.source_payload(fixture(),torch.float64,False)
        self.assertNotIn('pk',whole);self.assertIn('keys',whole)
    def test_resume_row_rejects_identity_cost_and_contamination(self):
        expected=dict(parent_id='parent',item_id='item',arm='exact_dense',block=0,query_count=264,
            query_rows_sha256='q',query_source_ids=[1,2],source_freeze_sha256='source')
        row=dict(expected,state='complete',contaminated=False,other_compute_after=[],wall_ms=1.,
            cuda_stream_elapsed_ms=.8,output_norm=1.,small_BF16_vs_FP64_operator_relative_l2=.01,
            small_BF16_vs_FP64_max_abs=.005)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'row.json';path.write_text(json.dumps(row))
            cost.validate_row(path,expected)
            for key,value in [('source_freeze_sha256','wrong'),('wall_ms',float('nan')),
                              ('contaminated',True),('query_source_ids',[2,1])]:
                path.write_text(json.dumps(dict(row,**{key:value})))
                with self.assertRaises(RuntimeError):cost.validate_row(path,expected)


if __name__=='__main__':unittest.main()
