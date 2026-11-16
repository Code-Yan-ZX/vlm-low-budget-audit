"""Small CPU gates; execute only after formal original timing completes."""
import unittest

import torch

from scripts.research20 import representations as frozen
from scripts.research20_followups.e03_subcluster import compress_features


class E03SubclusterGates(unittest.TestCase):
    def streams(self, n=49, dtype=torch.float32):
        gen = torch.Generator(device='cpu').manual_seed(701)
        return [torch.randn(n, 12, generator=gen).to(dtype) for _ in range(4)]

    def call(self, streams, variant='pc_halves', budget=8):
        return compress_features(streams[0], streams[1:], budget, variant=variant)

    def assert_payload_matches_fp64_linear_map(self, streams, result):
        """Independent FP64 weighted-map oracle with a reduction error bound.

        CPU kernels need not sum a sorted subgroup in the same order as a
        boolean-indexed subgroup.  gamma_(2*m+4) conservatively bounds the
        FP32 mean/subtract/add path by its absolute weighted input sum.  This
        checks the actual linear map, rather than widening allclose globally.
        """
        md=result['metadata']; labels=torch.tensor(md['source_cluster_labels'])
        partition=torch.tensor(md['source_partition_low0_high1'])
        u=torch.finfo(torch.float32).eps/2
        for cluster in md['clusters']:
            mask=labels==cluster['cluster']; sub=partition[mask]; m=int(mask.sum())
            sign=cluster['payload_sign_at_pc_high']; low=sub==0; high=sub==1
            residual=torch.zeros(m,dtype=torch.float64)
            residual[low]=-sign/(2*int(low.sum()))
            residual[high]=sign/(2*int(high.sum()))
            A=torch.stack((torch.full_like(residual,1/m)-residual,
                           torch.full_like(residual,1/m)+residual))
            self.assertTrue(torch.allclose(A.mean(0),torch.full_like(residual,1/m),atol=1e-15,rtol=0))
            rows=torch.searchsorted(result['keep'],torch.tensor(cluster['receivers_pc_order']))
            gamma=(2*m+4)*u/(1-(2*m+4)*u)
            for source,output in zip(streams,[result['V'],*result['DS']]):
                x=source[mask].double(); expected=A@x
                bound=gamma*(A.abs()@x.abs())
                error=(output[rows].double()-expected).abs()
                self.assertTrue(bool((error<=bound).all()),
                    f'FP64 map mismatch: max error {error.max().item()}, bound max {bound.max().item()}')

    def test_same_frozen_geometry_both_variants(self):
        streams = self.streams()
        reference = frozen._two_representatives(streams, 8, (7, 7), 'candidate')
        for variant in ('pc_halves', 'spatial_halves'):
            result = self.call(streams, variant)
            self.assertTrue(torch.equal(reference['keep'], result['keep']))
            self.assertEqual(result['keep'].unique().numel(), 8)
            self.assertEqual(len(result['metadata']['source_cluster_labels']), 49)

    def test_odd_and_even_mean_and_literal_construction(self):
        streams = self.streams()
        for variant in ('pc_halves', 'spatial_halves'):
            result = self.call(streams, variant)
            md = result['metadata']
            labels = torch.tensor(md['source_cluster_labels'])
            partition = torch.tensor(md['source_partition_low0_high1'])
            self.assertGreater(md['odd_cluster_count'], 0)
            self.assertLess(md['odd_cluster_count'], md['cluster_count'])
            self.assert_payload_matches_fp64_linear_map(streams,result)
            for cluster in md['clusters']:
                c = cluster['cluster']
                members = labels == c
                rows = torch.searchsorted(result['keep'], torch.tensor(cluster['receivers_pc_order']))
                for stream, output in zip(streams, [result['V'], *result['DS']]):
                    mean = stream[members].mean(0)
                    self.assertTrue(torch.allclose(output[rows].mean(0), mean, atol=2e-7, rtol=2e-6))

    def test_pc_partition_matches_stable_projected_order(self):
        from scripts.research20_followups.e03_subcluster import _pc_geometry
        streams = self.streams()
        result = self.call(streams)
        md = result['metadata']
        labels = torch.tensor(md['source_cluster_labels'])
        partition = torch.tensor(md['source_partition_low0_high1'])
        for c in range(md['cluster_count']):
            members = (labels == c).nonzero().flatten()
            values, _, _, _, _ = _pc_geometry(streams[0], members)
            order = values.argsort(stable=True)
            self.assertTrue(torch.all(partition[members[order[:len(members)//2]]] == 0))
            self.assertTrue(torch.all(partition[members[order[len(members)//2:]]] == 1))

    def test_degenerate_pc_and_spatial_sign_convention(self):
        streams = self.streams()
        streams[0] = torch.ones_like(streams[0])
        for variant in ('pc_halves', 'spatial_halves'):
            result = self.call(streams, variant)
            md = result['metadata']
            self.assertEqual(md['pc_degenerate_cluster_count'], md['cluster_count'])
            reference = frozen._two_representatives(streams, 8, (7, 7), 'candidate')
            self.assertTrue(torch.equal(result['keep'], reference['keep']))
            labels = torch.tensor(md['source_cluster_labels'])
            for row in md['clusters']:
                members = (labels == row['cluster']).nonzero().flatten()
                self.assertEqual(row['receivers_pc_order'], members[:2].tolist())
                self.assertEqual(row['payload_sign_at_pc_high'], 1)
                for stream in row['streams']:
                    self.assertIsNone(stream['new_over_reference_norm'])
                    self.assertIsNone(stream['residual_cosine'])
            if variant == 'spatial_halves':
                self.assertGreater(md['spatial_receiver_sign_ambiguous_clusters'], 0)

    def test_ds_does_not_choose_partition_and_each_payload_is_independent(self):
        streams = self.streams()
        original = self.call(streams, 'spatial_halves')
        changed_streams = [streams[0], streams[1] + 10, streams[2] * 3, streams[3]]
        changed = self.call(changed_streams, 'spatial_halves')
        self.assertTrue(torch.equal(original['keep'], changed['keep']))
        self.assertEqual(original['metadata']['source_partition_low0_high1'],
                         changed['metadata']['source_partition_low0_high1'])
        self.assertTrue(torch.equal(original['V'], changed['V']))
        # Test the transformed FP32 inputs against an independent FP64 map.
        # Multiplying a rounded output by 3 need not equal reducing x*3.
        self.assert_payload_matches_fp64_linear_map(streams,original)
        self.assert_payload_matches_fp64_linear_map(changed_streams,changed)
        self.assertTrue(torch.equal(original['DS'][2], changed['DS'][2]))

    def test_bfloat16_boundary_is_reported_not_exact_identity(self):
        streams = self.streams(dtype=torch.bfloat16)
        result = self.call(streams)
        self.assertEqual(result['V'].dtype, torch.bfloat16)
        self.assertTrue(all(x.dtype == torch.bfloat16 for x in result['DS']))
        self.assertFalse(result['metadata']['exact_native_mean_identity_claimed'])
        self.assertTrue(all(torch.isfinite(x).all() for x in [result['V'], *result['DS']]))
        for cluster in result['metadata']['clusters']:
            self.assertTrue(all(s['pair_mean_max_error_native'] >= 0 for s in cluster['streams']))

    def test_determinism_and_json_safe_audit(self):
        import json
        streams = self.streams()
        a, b = self.call(streams), self.call(streams)
        self.assertEqual(a['metadata'], b['metadata'])
        self.assertTrue(torch.equal(a['V'], b['V']))
        json.dumps(a['metadata'], allow_nan=False)
        self.assertFalse(a['metadata']['residual_norm_matched'])

    def test_invalid_inputs_fail(self):
        streams = self.streams()
        with self.assertRaises(ValueError):
            self.call(streams, budget=7)
        with self.assertRaises(ValueError):
            self.call(streams, variant='best_of_two')
        with self.assertRaises(ValueError):
            compress_features(streams[0], streams[1:3], 8)
        with self.assertRaises(ValueError):
            self.call(self.streams(n=16), budget=16)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
