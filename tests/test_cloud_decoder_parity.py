"""Scalar/vector parity on synthetic clouds; not a simulator accuracy test."""
import builtins
import struct

import numpy as np
import pytest

from morai_reliable.sensors.bundle import _decode_xyzi_numpy, _decode_xyzi_struct
from morai_reliable.sensors import decode_pointcloud2


@pytest.mark.parametrize('prefix', ['<', '>'])
@pytest.mark.parametrize('layout', ['float32', 'reordered', 'mixed'])
def test_scalar_vector_identical_bytes_with_strides_and_invalid_points(prefix, layout):
    if layout == 'mixed':
        selected = [(0, 8, 1), (8, 8, 1), (16, 8, 1), (24, 2, 1)]
        step = 32
        pack = lambda x, y, z, i: struct.pack(prefix+'dddB', x, y, z, i)+bytes(7)
    elif layout == 'reordered':
        selected = [(12, 7, 1), (0, 7, 1), (8, 7, 1), (4, 7, 1)]
        step = 24
        pack = lambda x, y, z, i: struct.pack(prefix+'ffff', y, i, z, x)+bytes(8)
    else:
        selected = [(i*4, 7, 1) for i in range(4)]
        step = 20
        pack = lambda x, y, z, i: struct.pack(prefix+'ffff', x, y, z, i)+bytes(4)
    rng = np.random.default_rng(20261211)
    values = [[float(x), float(y), float(z), int(i)]
              for (x, y, z), i in zip(rng.normal(size=(42, 3)), rng.integers(0, 256, 42))]
    values[3][0] = float('nan')
    values[9][2] = float('inf')
    values[13][:3] = [-0., 0., -1e-30]
    width, height, padding = 7, 6, 11
    data = b''.join(b''.join(pack(*v) for v in values[r*width:(r+1)*width])+bytes(padding)
                    for r in range(height))
    args = (data, width, height, step, width*step+padding, selected, prefix, 'ros255')
    assert _decode_xyzi_numpy(*args, np) == _decode_xyzi_struct(*args)


@pytest.mark.parametrize('values,scale,error', [
    [(1., 2., 3., 2.), 'unit', 'intensity'],
    [(1e300, 2., 3., 1.), 'unit', 'float32 range'],
    [(float('nan'), 2., 3., 1.), 'unit', 'no finite'],
    [(1., 2., 3., -1.), 'ros255', 'intensity'],
])
def test_both_decoders_reject_the_same_invalid_input(values, scale, error):
    selected = [(i*8, 8, 1) for i in range(4)]
    args = (struct.pack('<dddd', *values), 1, 1, 32, 32, selected, '<', scale)
    for decode, extra in [(_decode_xyzi_struct, ()), (_decode_xyzi_numpy, (np,))]:
        with pytest.raises(ValueError, match=error):
            decode(*args, *extra)


def test_nonfinite_coordinates_are_discarded_before_intensity_range_check():
    selected = [(i*4, 7, 1) for i in range(4)]
    data = struct.pack('<ffffffff', float('nan'), 0., 0., 999., 1., 2., 3., .5)
    args = (data, 2, 1, 16, 32, selected, '<', 'unit')
    assert _decode_xyzi_numpy(*args, np) == _decode_xyzi_struct(*args)


def test_public_decoder_still_runs_when_numpy_is_not_installed(monkeypatch):
    raw = struct.pack('<ffffffff', 1., 2., 3., .5, -0., 2., 3., 1.)
    message = dict(width=2, height=1, point_step=16, row_step=32, is_bigendian=False,
        data=raw, fields=[dict(name=name, offset=i*4, datatype=7, count=1)
                         for i, name in enumerate(('x', 'y', 'z', 'intensity'))])
    expected = decode_pointcloud2(message, max_bytes=32, max_points=2, intensity_scale='unit')
    original = builtins.__import__
    def no_numpy(name, *args, **kwargs):
        if name == 'numpy':
            raise ModuleNotFoundError('test without optional NumPy', name='numpy')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_numpy)
    assert decode_pointcloud2(message, max_bytes=32, max_points=2,
                              intensity_scale='unit') == expected
