import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mergeproof.io import header


class SafetensorsMetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'tensor.safetensors'

    def write(self, metadata, payload=b'\0' * 4):
        raw = json.dumps(metadata).encode()
        self.path.write_bytes(struct.pack('<Q', len(raw)) + raw + payload)

    def test_huge_nested_shape_is_rejected_before_product_or_tensor_read(self):
        self.write({'x': {'dtype': 'F32', 'shape': [2 ** 63, [2 ** 63]], 'data_offsets': [0, 4]}})
        with mock.patch('mergeproof.io.math.prod', side_effect=AssertionError('unbounded product')), \
                mock.patch('mergeproof.io.SafetensorsReader.tile', side_effect=AssertionError('tensor read')):
            with self.assertRaises(ValueError):
                header(self.path)

    def test_malformed_inventory_is_rejected(self):
        valid = {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]}
        cases = [
            {'x': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4], 'extra': 1}},
            {'x': dict(valid, shape=[True])},
            {'x': dict(valid, shape=[-1])},
            {'x': dict(valid, shape=[0] * 65)},
            {'x': dict(valid, shape=[2 ** 31])},
            {'x': dict(valid, dtype='OBJECT')},
            {'x': dict(valid, data_offsets=[0, 4, 4])},
            {'x': dict(valid, data_offsets=[1, 4])},
            {'x': dict(valid, data_offsets=[0, 3])},
            {'x': dict(valid, data_offsets=[0, 8])},
            {'x': dict(valid, data_offsets=[4, 0])},
            {'x': valid, 'y': dict(valid, data_offsets=[0, 4])},
            {'x': valid, 'y': dict(valid, data_offsets=[2, 4])},
            {'__metadata__': 'not a mapping'},
        ]
        for metadata in cases:
            with self.subTest(metadata=metadata):
                self.write(metadata)
                with self.assertRaises(ValueError):
                    header(self.path)

    def test_contiguous_tensors_and_zero_length_tensor_are_valid(self):
        self.write({'x': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]},
                    'empty': {'dtype': 'F32', 'shape': [0], 'data_offsets': [4, 4]}})
        inventory, start = header(self.path)
        self.assertEqual(set(inventory), {'x', 'empty'})
        self.assertGreater(start, 8)


if __name__ == '__main__':
    unittest.main()
