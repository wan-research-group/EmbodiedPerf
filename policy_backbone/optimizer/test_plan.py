"""CPU-only contract tests for the plan compiler: graph dataflow and physical bindings."""
from ctypes import c_void_p, sizeof
from dataclasses import replace
import unittest

from optimizer.plan import Buffer, Stage, Region, lower


class Contracts(unittest.TestCase):
    def region(self):
        return Region([Buffer('obs', 0x1000, 16, host=0x10000, input=True),
                       Buffer('latent', 0x2000, 8),
                       Buffer('action', 0x3000, 4, host=0x20000, output=True)],
                      [Stage('decoder', 2, ('latent',), ('action',)),
                       Stage('encoder', 1, ('obs',), ('latent',))], stream=99)

    def rebind(self, index, **changes):
        r = self.region()
        buffers = list(r.buffers)
        buffers[index] = replace(buffers[index], **changes)
        return replace(r, buffers=buffers)

    def test_actual_dependency_controls_order_and_transfers(self):
        p = lower(self.region())
        self.assertEqual(p['stage_order'], ['encoder', 'decoder'])
        self.assertEqual(p['graphs'], [1, 2])
        self.assertEqual(p['input_copies'], [(0x1000, 0x10000, 16)])
        self.assertEqual(p['output_copies'], [(0x20000, 0x3000, 4)])
        self.assertEqual(p['gpu_intermediates'], ['latent'])

    def test_unknown_read_rejected(self):
        r = self.region()
        with self.assertRaisesRegex(ValueError, 'Unbound'):
            lower(replace(r, stages=[Stage('bad', 1, ('unknown',), ('action',))]))

    def test_cycles_rejected(self):
        r = self.region()
        with self.assertRaisesRegex(ValueError, 'Cyclic'):
            lower(replace(r, stages=[Stage('a', 1, ('latent',), ('action',)),
                                     Stage('b', 2, ('action',), ('latent',))]))

    def test_output_binding_required(self):
        with self.assertRaisesRegex(ValueError, 'host endpoint'):
            lower(self.rebind(2, host=0))

    def test_device_aliases_rejected_even_for_different_logical_versions(self):
        for address in (0x1000, 0x1008, 0x0FFC):
            with self.subTest(address=address), self.assertRaisesRegex(ValueError, 'Overlapping device'):
                lower(self.rebind(1, device=address))

    def test_adjacent_device_ranges_are_legal(self):
        r = self.rebind(1, device=0x1010)
        self.assertEqual(lower(r)['stage_order'], ['encoder', 'decoder'])

    def test_full_sonic_decoder_slices_remain_legal(self):
        r = Region([
            Buffer('obs', 0x1000, 1751 * 4, host=0x10000, input=True),
            Buffer('latent', 0x4000, 64 * 4),
            Buffer('tail', 0x4100, 930 * 4, host=0x20000, input=True),
            Buffer('action', 0x6000, 29 * 4, host=0x30000, output=True)],
            [Stage('encoder', 1, ('obs',), ('latent',)),
             Stage('decoder', 2, ('latent', 'tail'), ('action',))], 99)
        p = lower(r)
        self.assertEqual(p['input_bytes'], (1751 + 930) * 4)
        self.assertEqual(p['output_bytes'], 29 * 4)

    def test_host_input_output_and_output_output_aliases_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Overlapping writable host'):
            lower(self.rebind(2, host=0x10008))
        r = self.rebind(1, host=0x20002, output=True)
        with self.assertRaisesRegex(ValueError, 'Overlapping writable host'):
            lower(r)

    def test_shared_readonly_host_inputs_are_legal(self):
        r = self.region()
        r = replace(r, buffers=[*r.buffers, Buffer('obs2', 0x4000, 8, host=0x10004, input=True)],
                    stages=[r.stages[0], replace(r.stages[1], reads=('obs', 'obs2'))])
        self.assertEqual(len(lower(r)['input_copies']), 2)

    def test_adjacent_host_ranges_are_legal(self):
        lower(self.rebind(2, host=0x10010))

    def test_host_device_overlap_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Overlapping host/device'):
            lower(self.rebind(2, host=0x1008))

    def test_explicit_same_buffer_inplace_update_is_legal(self):
        for roles in ({'input': True}, {'persistent': True}):
            with self.subTest(roles=roles):
                r = Region([Buffer('state', 0x1000, 16, host=0x10000, output=True, **roles)],
                           [Stage('update', 1, ('state',), ('state',))], 99)
                p = lower(r)
                self.assertEqual(len(p['input_copies']), int('input' in roles))
                self.assertEqual(len(p['output_copies']), 1)

    def test_uninitialized_inplace_update_is_rejected(self):
        r = Region([Buffer('state', 0x1000, 16)],
                   [Stage('update', 1, ('state',), ('state',))], 99)
        with self.assertRaisesRegex(ValueError, 'Read before initialization'):
            lower(r)

    def test_pointer_and_size_validation(self):
        maximum = (1 << (8 * sizeof(c_void_p))) - 1
        for field, values in {
            'device': (0, -1, True, 1.25, maximum + 1, maximum - 8),
            'nbytes': (0, -1, True, 1.25, maximum),
            'host': (-1, True, 1.25, maximum + 1, maximum - 8),
            'input': ('yes', 1),
        }.items():
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    lower(self.rebind(0, **{field: value}))

    def test_stream_and_graph_validation(self):
        r = self.region()
        for stream in (0, 1, 2, -1, True, 3.5, 1 << 64):
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                lower(replace(r, stream=stream))
        for graph in (0, -1, True, 1.5, 1 << 64):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                lower(replace(r, stages=[replace(r.stages[0], graph=graph), r.stages[1]]))

    def test_invalid_and_duplicate_identifiers_rejected(self):
        for name in ('', ' ', None, 7, []):
            with self.subTest(name=name), self.assertRaises(ValueError):
                lower(self.rebind(0, name=name))
        with self.assertRaisesRegex(ValueError, 'Duplicate buffer'):
            lower(self.rebind(0, name='latent'))
        r = self.region()
        for change in ({'reads': 'obs'}, {'reads': ('obs', 'obs')}, {'after': ('unknown',)}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                lower(replace(r, stages=[r.stages[0], replace(r.stages[1], **change)]))


if __name__ == '__main__':
    unittest.main()
