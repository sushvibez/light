"""Writes pth/testdata/state_dict_torch04.pth: a legacy (non-zip) torch.save
file as torch 0.3 / 0.4 wrote it, the format of pytorch/examples'
fast_neural_style saved_models (candy.pth ...).

Usage: python -I scripts/verify/gen_pth_torch04_fixture.py pth/testdata

Differences from today's legacy files (torch.save(...,
_use_new_zipfile_serialization=False)): tensors are rebuilt with
torch._utils._rebuild_tensor(storage, offset, size, stride), without the
requires_grad / backward_hooks arguments of _rebuild_tensor_v2, and the
state dict is an OrderedDict carrying a _metadata attribute (BUILD after the
items). Written by hand with pickle so no old torch is needed; torch.load
reads it back as the check.

Contents (w = arange(12, f32).reshape(3, 4) * 0.25, storage A):
  conv1.conv2d.weight  w
  conv1.conv2d.bias    (3,) [1, -2, 3] (storage B)
  in1.weight           w.t() (strides (1, 4) over A)
  in1.running_mean     w[1:, 1:3] (offset 5, strides (4, 1) over A)
  in1.running_var      (2,) F64 [0.5, 4]
  steps                (2,) I64 [-5, 6]
"""
import collections
import os
import pickle
import struct
import sys

import numpy as np
import torch
import torch._utils


class Storage:
    def __init__(self, key, typ, arr):
        self.key, self.typ, self.arr = key, typ, arr


class Tensor:
    def __init__(self, st, off, size, stride):
        self.args = (st, off, size, stride)

    def __reduce__(self):
        return (torch._utils._rebuild_tensor, self.args)


class Pickler(pickle.Pickler):
    def persistent_id(self, obj):
        if isinstance(obj, Storage):
            return ("storage", obj.typ, obj.key, "cpu", obj.arr.size, None)
        return None


def dump(f, obj):
    Pickler(f, protocol=2).dump(obj)


def main():
    out = os.path.join(sys.argv[1], "state_dict_torch04.pth")
    a = Storage("94001", torch.FloatStorage, (np.arange(12, dtype=np.float32) * 0.25))
    b = Storage("94002", torch.FloatStorage, np.array([1, -2, 3], dtype=np.float32))
    c = Storage("94003", torch.DoubleStorage, np.array([0.5, 4], dtype=np.float64))
    d = Storage("94004", torch.LongStorage, np.array([-5, 6], dtype=np.int64))
    sd = collections.OrderedDict()
    sd["conv1.conv2d.weight"] = Tensor(a, 0, (3, 4), (4, 1))
    sd["conv1.conv2d.bias"] = Tensor(b, 0, (3,), (1,))
    sd["in1.weight"] = Tensor(a, 0, (4, 3), (1, 4))
    sd["in1.running_mean"] = Tensor(a, 5, (2, 2), (4, 1))
    sd["in1.running_var"] = Tensor(c, 0, (2,), (1,))
    sd["steps"] = Tensor(d, 0, (2,), (1,))
    sd._metadata = collections.OrderedDict([("", {"version": 1}), ("in1", {"version": 1})])
    with open(out, "wb") as f:
        dump(f, 0x1950A86A20F9469CFC6C)
        dump(f, 1001)
        dump(f, {"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 4}})
        dump(f, sd)
        stores = [a, b, c, d]
        dump(f, [s.key for s in stores])
        for s in stores:
            f.write(struct.pack("<q", s.arr.size))
            f.write(s.arr.tobytes())
    got = torch.load(out, weights_only=False)
    assert list(got) == list(sd), list(got)
    w = torch.arange(12, dtype=torch.float32).reshape(3, 4) * 0.25
    assert torch.equal(got["conv1.conv2d.weight"], w)
    assert torch.equal(got["in1.weight"], w.t())
    assert torch.equal(got["in1.running_mean"], w[1:, 1:3])
    assert torch.equal(got["in1.running_var"], torch.tensor([0.5, 4], dtype=torch.float64))
    assert torch.equal(got["steps"], torch.tensor([-5, 6]))
    print("wrote", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
