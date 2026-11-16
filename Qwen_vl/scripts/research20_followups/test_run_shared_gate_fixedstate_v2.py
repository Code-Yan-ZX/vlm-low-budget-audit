import json
from pathlib import Path
import tempfile
import unittest
import torch

from scripts.research20_followups.run_shared_gate_fixedstate_v2 import (
    atomic_json, canonical, discover_weights, json_metadata, prior_attempt_cost, sha,
    validate_layer_commit, verify_model, load_collection,
)


class RunnerTests(unittest.TestCase):
    def test_freeze_integer_layer_keys_survive_json_roundtrip(self):
        original={'weight_map':{i:{'gate':str(i)} for i in range(36)},'configuration':[0,7]}
        loaded=json.loads(json.dumps(original))
        self.assertEqual(canonical(original),canonical(loaded))
        loaded['weight_map']['10']['gate']='changed'
        self.assertNotEqual(canonical(original),canonical(loaded))

    def test_actual_key_discovery_rejects_missing_or_ambiguous_stack(self):
        d={'weight_map':{f'model.language_model.layers.{i}.mlp.{k}.weight':'safetensor' for i in (0,7) for k in ('gate_proj','down_proj')}}
        self.assertEqual(discover_weights(d,[0,7])[7]['gate_proj']['prefix'],'model.language_model')
        with self.assertRaises(RuntimeError):discover_weights(d,[0,1])
        d['weight_map']['other.layers.0.mlp.gate_proj.weight']='other'
        with self.assertRaises(RuntimeError):discover_weights(d,[0,7])

    def test_failed_attempt_is_charged_and_unknown_attempt_refuses_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'attempts/a.json',{'state':'failed','elapsed_seconds':3.5})
            self.assertEqual(prior_attempt_cost(p),3.5)
            atomic_json(p/'attempts/b.json',{'state':'running'})
            with self.assertRaises(RuntimeError):prior_attempt_cost(p)

    def test_commit_hash_identity_and_parent_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=p/'layer_00.pt';f.write_bytes(b'frozen factors')
            row={'state':'complete','layer':0,'freeze_sha256':'source','factor_path':str(f),'factor_sha256':sha(f),
                 'dev_reports':[{'parent_id':i} for i in range(6)],'elapsed_seconds':2.}
            atomic_json(p/'row.json',row)
            validate_layer_commit(p/'row.json',0,'source')
            with self.assertRaises(RuntimeError):validate_layer_commit(p/'row.json',7,'source')
            f.write_bytes(b'changed')
            with self.assertRaises(RuntimeError):validate_layer_commit(p/'row.json',0,'source')

    def test_json_report_contains_no_tensor(self):
        v=json_metadata({'nested':[torch.arange(5),{'value':2.}]})
        text=json.dumps(v,allow_nan=False)
        self.assertIn('tensor_stored_in_factor_artifact',text)
        self.assertEqual(v['nested'][0]['shape'],[5])

    def test_model_metadata_or_weight_stat_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';p.write_text('{}')
            st=p.stat();identity={'model_metadata_sha256':{str(p):sha(p)},'model_weight_stat':{str(p):{'size':st.st_size,'mtime_ns':st.st_mtime_ns}}}
            verify_model(identity);p.write_text('{"changed":true}')
            with self.assertRaises(RuntimeError):verify_model(identity)

    def test_incomplete_collector_is_refused_before_loading_tensors(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'result.json',{'state':'partial','parents':13})
            atomic_json(p/'protocol.json',{})
            with self.assertRaises(RuntimeError):load_collection(p)


if __name__=='__main__':unittest.main()
