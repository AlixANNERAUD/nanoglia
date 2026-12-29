"""Generate the test models and golden outputs of `testdata/`.

Golden outputs come from the LiteRT interpreter with the reference kernels
(`OpResolverType.BUILTIN_REF`), which compute the same results as TFLite Micro
built with double rounding (`TFLITE_SINGLE_ROUNDING=0`), except where
`documentation/explanation/bit-exactness.md` says otherwise.

Every case is a directory with:

- `model.tflite` (per-op cases only; MLPerf Tiny cases point at the shared model),
- `input_<i>.bin` / `output_<i>.bin`: raw little-endian bytes of subgraph input
  / output tensor `i`,
- `case.json`: the model path (relative to the repository root), the input and
  output tensors (name, dtype, shape, scale, zero point) and the tolerance.

Generation is deterministic: each case seeds its own random generator from its
name, so re-running this script rewrites identical bytes.

Run with `mise run oracle`, or `uv run python -I generate.py` from this directory.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter, OpResolverType

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tflite_builder import ModelBuilder, composite_options, schema, tensor_type  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OPS_DIR = REPO / "testdata" / "ops"
MLPERF_DIR = REPO / "testdata" / "mlperf-tiny"
GOLDEN_DIR = MLPERF_DIR / "golden"

MLPERF_MODELS = [
    "ad01_int8",
    "kws_ref_model",
    "str_ww_ref_model",
    "pretrainedResnet_quant",
    "vww_96_int8",
]
MLPERF_SAMPLES = 3

# Max allowed difference with the golden float outputs, relative to
# max(1, |expected|). Quantized outputs must match exactly (tolerance 0).
FLOAT_TOLERANCE = 1e-5

Op = schema.BuiltinOperator
Act = schema.ActivationFunctionType
Pad = schema.Padding

F32, I8, I16 = "float32", "int8", "int16"

# Operator versions, per activation type, as the TFLite converter sets them.
VERSIONS = {
    Op.CONV_2D: {F32: 1, I8: 3, I16: 4},
    Op.DEPTHWISE_CONV_2D: {F32: 1, I8: 3, I16: 5},
    Op.FULLY_CONNECTED: {F32: 1, I8: 4, I16: 7},
    Op.AVERAGE_POOL_2D: {F32: 1, I8: 2, I16: 3},
    Op.MAX_POOL_2D: {F32: 1, I8: 2, I16: 3},
    Op.SOFTMAX: {F32: 1, I8: 2, I16: 3},
    Op.ADD: {F32: 1, I8: 2, I16: 3},
    Op.SUB: {F32: 1, I8: 2, I16: 3},
    Op.MUL: {F32: 1, I8: 2, I16: 4},
    Op.RESHAPE: {F32: 1, I8: 1, I16: 1},
    Op.PAD: {F32: 1, I8: 2, I16: 4},
    Op.MEAN: {F32: 1, I8: 2, I16: 3},
    Op.LOGISTIC: {F32: 1, I8: 2, I16: 3},
    Op.TANH: {F32: 1, I8: 2, I16: 3},
    Op.RELU: {F32: 1, I8: 2, I16: 3},
    Op.RELU6: {F32: 1, I8: 2, I16: 3},
    Op.CONCATENATION: {F32: 1, I8: 2, I16: 3},
    Op.MAXIMUM: {F32: 1, I8: 2, I16: 4},
    Op.MINIMUM: {F32: 1, I8: 2, I16: 4},
    Op.QUANTIZE: {F32: 1, I8: 2, I16: 3},
    Op.DEQUANTIZE: {F32: 1, I8: 2, I16: 4},
}


# --------------------------------------------------------------------------
# Quantization helpers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    """Type and quantization of an activation tensor (scale None: float)."""

    dtype: str
    scale: float | None = None
    zero_point: int | None = None

    def quantize(self, x: np.ndarray) -> np.ndarray:
        if self.scale is None:
            return x.astype(np.float32)
        info = np.iinfo(self.dtype)
        q = np.round(x / self.scale) + self.zero_point
        return np.clip(q, info.min, info.max).astype(self.dtype)


FLOAT = Spec(F32)


def act_spec(mode: str, lo: float, hi: float) -> Spec:
    """Quantization of an activation spanning [lo, hi].

    int8: asymmetric (the range always contains 0, so the zero point is
    usually nonzero). int16: symmetric, zero point 0 (16x8 quantization).
    """
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    if hi - lo < 1e-6:
        hi = lo + 1e-6
    if mode == F32:
        return FLOAT
    if mode == I8:
        scale = np.float32((hi - lo) / 255.0)
        zp = int(np.clip(np.round(-128 - lo / float(scale)), -128, 127))
        return Spec(I8, float(scale), zp)
    if mode == I16:
        scale = np.float32(max(-lo, hi) / 32767.0)
        return Spec(I16, float(scale), 0)
    raise ValueError(mode)


def range_spec(mode: str, *arrays: np.ndarray) -> Spec:
    """Quantization covering the range of all `arrays`."""
    lo = min(float(a.min()) for a in arrays)
    hi = max(float(a.max()) for a in arrays)
    return act_spec(mode, lo, hi)


def quantize_weights(w: np.ndarray, axis: int | None):
    """Symmetric int8 weights, per channel along `axis` (None: per tensor)."""
    if axis is None:
        absmax = np.array([np.abs(w).max()])
        scale = np.maximum(absmax / 127.0, 1e-9).astype(np.float32)
        q = np.round(w / scale[0])
    else:
        other = tuple(i for i in range(w.ndim) if i != axis)
        absmax = np.abs(w).max(axis=other)
        scale = np.maximum(absmax / 127.0, 1e-9).astype(np.float32)
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.round(w / scale.reshape(shape))
    return np.clip(q, -127, 127).astype(np.int8), scale


def add_weights(b: ModelBuilder, name, w, x: Spec, axis, per_channel=True):
    """Add a weight tensor: float, or int8 symmetric quantized (zero point 0)."""
    if x.scale is None:
        return b.add_tensor(name, np.float32, w.shape, data=w.astype(np.float32)), None
    q, scale = quantize_weights(w, axis if per_channel else None)
    t = b.add_tensor(
        name,
        np.int8,
        w.shape,
        data=q,
        scale=scale,
        zero_point=[0] * scale.size,
        quantized_dimension=axis if per_channel else 0,
    )
    return t, scale


def add_bias(b: ModelBuilder, name, bias, x: Spec, w_scale):
    """Add a bias: float, int32 (int8 activations) or int64 (int16 activations),
    with scale input_scale * weight_scale and zero point 0."""
    if bias is None:
        return -1
    if x.scale is None:
        return b.add_tensor(name, np.float32, bias.shape, data=bias.astype(np.float32))
    scale = (np.float32(x.scale) * w_scale).astype(np.float32)
    if scale.size == 1:
        scale = np.repeat(scale, bias.size)
        q_scale = scale[:1]
    else:
        q_scale = scale
    dtype = np.int32 if x.dtype == I8 else np.int64
    q = np.round(bias / scale.astype(np.float64)).astype(dtype)
    return b.add_tensor(
        name, dtype, bias.shape, data=q, scale=q_scale, zero_point=[0] * q_scale.size
    )


def add_act(b: ModelBuilder, name, spec: Spec, shape):
    return b.add_tensor(name, spec.dtype, shape, scale=spec.scale, zero_point=spec.zero_point)


def version(op: int, spec: Spec) -> int:
    return VERSIONS[op][spec.dtype]


def rng_for(name: str) -> np.random.Generator:
    """The random generator of a case, seeded from its name without the type
    suffix: the float32, int8 and int16 variants of a case share their data."""
    base, _, suffix = name.rpartition("_")
    if suffix in ("f32", "int8", "int16") and base:
        name = base
    return np.random.default_rng(zlib.crc32(name.encode()))


def conv_out(size, k, stride, dilation, padding):
    eff = (k - 1) * dilation + 1
    if padding == Pad.SAME:
        return (size + stride - 1) // stride
    return (size - eff + stride) // stride


# --------------------------------------------------------------------------
# Interpreter
# --------------------------------------------------------------------------


def make_interpreter(model_path=None, model_content=None) -> Interpreter:
    it = Interpreter(
        model_path=None if model_path is None else str(model_path),
        model_content=model_content,
        experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
    )
    it.allocate_tensors()
    return it


def invoke(it: Interpreter, inputs):
    for d, x in zip(it.get_input_details(), inputs, strict=True):
        if x.dtype != d["dtype"] or list(x.shape) != list(d["shape"]):
            raise ValueError(f"input {d['name']}: {x.dtype}{x.shape} != {d['dtype']}{d['shape']}")
        it.set_tensor(d["index"], x)
    it.invoke()
    return [it.get_tensor(d["index"]).copy() for d in it.get_output_details()]


def run(model: bytes, inputs) -> list[np.ndarray]:
    """Run a model held in memory (calibration of the quantized cases)."""
    return invoke(make_interpreter(model_content=model), inputs)


def tensor_json(d) -> dict:
    scale, zp = d["quantization"]
    return {
        "name": d["name"],
        "dtype": np.dtype(d["dtype"]).name,
        "shape": [int(s) for s in d["shape"]],
        "scale": float(np.float32(scale)),
        "zero_point": int(zp),
    }


def write_case(case_dir: Path, model_path: Path, inputs, tolerance: float,
               expected=None) -> None:
    """Run `model_path` on `inputs` and write the case files into `case_dir`.

    `expected` replaces LiteRT's outputs, for the few cases its reference
    kernels compute wrongly (see `quantized_sum`).
    """
    case_dir.mkdir(parents=True, exist_ok=True)
    it = make_interpreter(model_path=model_path)
    outputs = invoke(it, inputs)
    if expected is not None:
        for got, want in zip(outputs, expected, strict=True):
            if got.shape != want.shape or got.dtype != want.dtype:
                raise ValueError(f"{case_dir.name}: expected {want.dtype}{want.shape}")
        outputs = expected
    for i, x in enumerate(inputs):
        (case_dir / f"input_{i}.bin").write_bytes(x.astype(x.dtype.newbyteorder("<")).tobytes())
    for i, y in enumerate(outputs):
        (case_dir / f"output_{i}.bin").write_bytes(y.astype(y.dtype.newbyteorder("<")).tobytes())
    case = {
        # Relative to the repository root; absolute for a model outside it.
        "model": (model_path.relative_to(REPO) if model_path.is_relative_to(REPO)
                  else model_path).as_posix(),
        "inputs": [tensor_json(d) for d in it.get_input_details()],
        "outputs": [tensor_json(d) for d in it.get_output_details()],
        "tolerance": tolerance,
    }
    (case_dir / "case.json").write_text(json.dumps(case, indent=2) + "\n")


CASES: list[str] = []


def save_op_case(name: str, model: bytes, inputs, tolerance=None, expected=None) -> None:
    if name in CASES:
        raise ValueError(f"duplicate case {name}")
    CASES.append(name)
    case_dir = OPS_DIR / name
    case_dir.mkdir(parents=True)
    model_path = case_dir / "model.tflite"
    model_path.write_bytes(model)
    if tolerance is None:
        outputs = make_interpreter(model_content=model).get_output_details()
        tolerance = FLOAT_TOLERANCE if any(d["dtype"] == np.float32 for d in outputs) else 0
    write_case(case_dir, model_path, inputs, tolerance, expected)


def single_op(op, in_specs, in_shapes, out_spec, out_shape, options=None, consts=(), ver_spec=None):
    """A model with one operator: activation inputs, then constant inputs.

    `consts` holds (name, array) pairs appended to the operator inputs.
    """
    b = ModelBuilder()
    ins = [add_act(b, f"input_{i}", s, shp) for i, (s, shp) in enumerate(zip(in_specs, in_shapes))]
    cs = [b.add_tensor(n, a.dtype, a.shape, data=a) for n, a in consts]
    y = add_act(b, "output", out_spec, out_shape)
    b.add_operator(op, ins + cs, [y], options, version=version(op, ver_spec or in_specs[0]))
    return b.build(ins, [y])


def calibrated_case(name, mode, xs, build, *, out=None, same_in=False, tolerance=None):
    """Save a case whose quantization is calibrated on a float run.

    `build(in_specs, out_spec)` returns the model bytes; `xs` are the float
    inputs. In quantized modes, the input ranges come from `xs` (one shared
    range if `same_in`) and the output range from the float model's output,
    unless `out` fixes the output: a Spec, or "same" for the input 0 params.
    """
    float_model = build([FLOAT] * len(xs), FLOAT)
    if mode == F32:
        save_op_case(name, float_model, xs, tolerance)
        return
    y = run(float_model, xs)[0]
    if same_in:
        in_specs = [range_spec(mode, *xs)] * len(xs)
    else:
        in_specs = [range_spec(mode, x) for x in xs]
    if out is None:
        out_spec = range_spec(mode, y)
    elif out == "same":
        out_spec = in_specs[0]
    else:
        out_spec = out
    model = build(in_specs, out_spec)
    save_op_case(name, model, [s.quantize(x) for s, x in zip(in_specs, xs)], tolerance)


def uniform(rng, shape, lo=-1.0, hi=3.0):
    """Float activations; the default range is asymmetric (nonzero zero points)."""
    return rng.uniform(lo, hi, size=shape).astype(np.float32)


def weights(rng, shape, fan_in, channel_axis):
    """Random weights whose channels have different magnitudes."""
    w = rng.normal(0.0, 1.0 / np.sqrt(fan_in), size=shape)
    gain_shape = [1] * len(shape)
    gain_shape[channel_axis] = shape[channel_axis]
    w *= rng.uniform(0.25, 2.0, size=gain_shape)
    return w.astype(np.float32)


# --------------------------------------------------------------------------
# Per-op cases
# --------------------------------------------------------------------------


def conv2d(name, mode, in_shape, out_ch, k, stride=1, padding=Pad.SAME, dilation=1,
           act=Act.NONE):
    rng = rng_for(name)
    n, h, w_, c = in_shape
    x = uniform(rng, in_shape)
    w = weights(rng, (out_ch, k, k, c), k * k * c, 0)
    bias = rng.normal(0.0, 0.2, size=out_ch).astype(np.float32)
    out_shape = [n, conv_out(h, k, stride, dilation, padding),
                 conv_out(w_, k, stride, dilation, padding), out_ch]
    opts = schema.Conv2DOptionsT(padding=padding, strideW=stride, strideH=stride,
                                 fusedActivationFunction=act, dilationWFactor=dilation,
                                 dilationHFactor=dilation)

    def build(ins, out):
        b = ModelBuilder()
        xi = add_act(b, "input", ins[0], in_shape)
        wi, ws = add_weights(b, "filter", w, ins[0], axis=0)
        bi = add_bias(b, "bias", bias, ins[0], ws)
        y = add_act(b, "output", out, out_shape)
        b.add_operator(Op.CONV_2D, [xi, wi, bi], [y], opts, version=version(Op.CONV_2D, ins[0]))
        return b.build([xi], [y])

    calibrated_case(name, mode, [x], build)


def depthwise_conv2d(name, mode, in_shape, multiplier, k=3, stride=1, padding=Pad.SAME,
                     dilation=1, act=Act.NONE, per_channel=True):
    rng = rng_for(name)
    n, h, w_, c = in_shape
    out_ch = c * multiplier
    x = uniform(rng, in_shape)
    w = weights(rng, (1, k, k, out_ch), k * k, 3)
    bias = rng.normal(0.0, 0.2, size=out_ch).astype(np.float32)
    out_shape = [n, conv_out(h, k, stride, dilation, padding),
                 conv_out(w_, k, stride, dilation, padding), out_ch]
    opts = schema.DepthwiseConv2DOptionsT(padding=padding, strideW=stride, strideH=stride,
                                          depthMultiplier=multiplier,
                                          fusedActivationFunction=act,
                                          dilationWFactor=dilation, dilationHFactor=dilation)

    def build(ins, out):
        b = ModelBuilder()
        xi = add_act(b, "input", ins[0], in_shape)
        wi, ws = add_weights(b, "filter", w, ins[0], axis=3, per_channel=per_channel)
        bi = add_bias(b, "bias", bias, ins[0], ws)
        y = add_act(b, "output", out, out_shape)
        b.add_operator(Op.DEPTHWISE_CONV_2D, [xi, wi, bi], [y], opts,
                       version=version(Op.DEPTHWISE_CONV_2D, ins[0]))
        return b.build([xi], [y])

    calibrated_case(name, mode, [x], build)


def fully_connected(name, mode, in_shape, units, *, in_features=None, per_channel=True,
                    use_bias=True, keep_num_dims=False, act=Act.NONE):
    """`in_features` defaults to the last input dimension; a multiple of it
    makes the operator flatten the input into [-1, in_features]."""
    rng = rng_for(name)
    x = uniform(rng, in_shape)
    in_features = in_features or in_shape[-1]
    w = weights(rng, (units, in_features), in_features, 0)
    bias = rng.normal(0.0, 0.2, size=units).astype(np.float32) if use_bias else None
    if keep_num_dims:
        out_shape = list(in_shape[:-1]) + [units]
    else:
        out_shape = [int(np.prod(in_shape)) // in_features, units]
    opts = schema.FullyConnectedOptionsT(fusedActivationFunction=act, keepNumDims=keep_num_dims)

    def build(ins, out):
        b = ModelBuilder()
        xi = add_act(b, "input", ins[0], in_shape)
        wi, ws = add_weights(b, "weights", w, ins[0], axis=0, per_channel=per_channel)
        bi = add_bias(b, "bias", bias, ins[0], ws)
        y = add_act(b, "output", out, out_shape)
        b.add_operator(Op.FULLY_CONNECTED, [xi, wi, bi], [y], opts,
                       version=version(Op.FULLY_CONNECTED, ins[0]))
        return b.build([xi], [y])

    calibrated_case(name, mode, [x], build)


def pool2d(name, mode, op, in_shape, k, stride, padding, act=Act.NONE):
    rng = rng_for(name)
    n, h, w_, c = in_shape
    x = uniform(rng, in_shape)
    out_shape = [n, conv_out(h, k, stride, 1, padding), conv_out(w_, k, stride, 1, padding), c]
    opts = schema.Pool2DOptionsT(padding=padding, strideW=stride, strideH=stride,
                                 filterWidth=k, filterHeight=k, fusedActivationFunction=act)

    def build(ins, out):
        return single_op(op, ins, [in_shape], out, out_shape, opts)

    # Quantized pooling keeps the input quantization.
    calibrated_case(name, mode, [x], build, out="same")


def softmax(name, mode, shape, beta=1.0):
    rng = rng_for(name)
    x = uniform(rng, shape, -4.0, 4.0)
    out = {I8: Spec(I8, 1.0 / 256.0, -128), I16: Spec(I16, 1.0 / 32768.0, 0)}.get(mode)
    opts = schema.SoftmaxOptionsT(beta=beta)

    def build(ins, o):
        return single_op(Op.SOFTMAX, ins, [shape], o, shape, opts)

    calibrated_case(name, mode, [x], build, out=out)


def binary(name, mode, op, shape_a, shape_b, act=Act.NONE):
    rng = rng_for(name)
    a = uniform(rng, shape_a, -1.0, 3.0)
    bb = uniform(rng, shape_b, -2.0, 1.5)
    out_shape = list(np.broadcast_shapes(tuple(shape_a), tuple(shape_b)))
    if op == Op.ADD:
        opts = schema.AddOptionsT(fusedActivationFunction=act, potScaleInt16=False)
    elif op == Op.SUB:
        opts = schema.SubOptionsT(fusedActivationFunction=act, potScaleInt16=False)
    elif op == Op.MUL:
        opts = schema.MulOptionsT(fusedActivationFunction=act)
    else:
        opts = None

    def build(ins, out):
        return single_op(op, ins, [shape_a, shape_b], out, out_shape, opts)

    # MAXIMUM / MINIMUM compare raw quantized values: one quantization for all.
    shared = op in (Op.MAXIMUM, Op.MINIMUM)
    calibrated_case(name, mode, [a, bb], build, same_in=shared, out="same" if shared else None)


def unary(name, mode, op, shape, lo=-4.0, hi=5.0, out=None):
    rng = rng_for(name)
    x = uniform(rng, shape, lo, hi)

    def build(ins, o):
        return single_op(op, ins, [shape], o, shape)

    calibrated_case(name, mode, [x], build, out=out)


def reshape(name, mode, in_shape, new_shape):
    rng = rng_for(name)
    x = uniform(rng, in_shape)
    opts = schema.ReshapeOptionsT(newShape=list(new_shape))
    shape_t = np.array(new_shape, dtype=np.int32)

    def build(ins, out):
        return single_op(Op.RESHAPE, ins, [in_shape], out, new_shape, opts,
                         consts=[("shape", shape_t)])

    calibrated_case(name, mode, [x], build, out="same")


def pad(name, mode, in_shape, paddings):
    rng = rng_for(name)
    x = uniform(rng, in_shape)
    p = np.array(paddings, dtype=np.int32)
    out_shape = [d + int(lo) + int(hi) for d, (lo, hi) in zip(in_shape, paddings)]

    def build(ins, out):
        return single_op(Op.PAD, ins, [in_shape], out, out_shape, schema.PadOptionsT(),
                         consts=[("paddings", p)])

    # Quantized PAD fills with the zero point: same quantization in and out.
    calibrated_case(name, mode, [x], build, out="same")


def mean(name, mode, in_shape, keep_dims, same_quant):
    rng = rng_for(name)
    x = uniform(rng, in_shape)
    axis = np.array([1, 2], dtype=np.int32)
    if keep_dims:
        out_shape = [in_shape[0], 1, 1, in_shape[3]]
    else:
        out_shape = [in_shape[0], in_shape[3]]
    opts = schema.ReducerOptionsT(keepDims=keep_dims)

    def build(ins, out):
        return single_op(Op.MEAN, ins, [in_shape], out, out_shape, opts,
                         consts=[("axis", axis)])

    calibrated_case(name, mode, [x], build, out="same" if same_quant else None)


def concatenation(name, mode, shapes, axis, same_quant):
    rng = rng_for(name)
    xs = [uniform(rng, s, -1.0 - i, 2.0 + 2 * i) for i, s in enumerate(shapes)]
    out_shape = list(shapes[0])
    out_shape[axis] = sum(s[axis] for s in shapes)
    opts = schema.ConcatenationOptionsT(axis=axis)

    def build(ins, out):
        return single_op(Op.CONCATENATION, ins, shapes, out, out_shape, opts)

    calibrated_case(name, mode, xs, build, same_in=same_quant,
                    out="same" if same_quant else None)


def quantize_cases():
    # float32 -> int8
    name = "quantize_f32_int8"
    rng = rng_for(name)
    shape = [1, 4, 4, 8]
    x = uniform(rng, shape)
    q = range_spec(I8, x)
    model = single_op(Op.QUANTIZE, [FLOAT], [shape], q, shape, ver_spec=q)
    save_op_case(name, model, [x])

    # int8 -> int8 requantization
    name = "quantize_int8_int8"
    rng = rng_for(name)
    x = uniform(rng, shape)
    qi = range_spec(I8, x)
    qo = act_spec(I8, -2.5, 4.0)
    model = single_op(Op.QUANTIZE, [qi], [shape], qo, shape)
    save_op_case(name, model, [qi.quantize(x)])

    # int8 -> float32: bit exact (one correctly rounded multiplication).
    name = "dequantize_int8_f32"
    rng = rng_for(name)
    x = uniform(rng, shape)
    qi = range_spec(I8, x)
    model = single_op(Op.DEQUANTIZE, [qi], [shape], FLOAT, shape)
    save_op_case(name, model, [qi.quantize(x)], tolerance=0)


# --------------------------------------------------------------------------
# Data-movement cases: TRANSPOSE, SLICE, STRIDED_SLICE, GATHER, SPLIT, SPLIT_V
# --------------------------------------------------------------------------

# One quantization per element type: these operators move bytes, so the
# input and the outputs share it (as converters write them).
MOVE_SPECS = {
    "f32": FLOAT,
    "int8": Spec(I8, 0.0235, -7),
    "uint8": Spec("uint8", 0.0196, 131),
    "int16": Spec(I16, 0.000244, 0),
    "int32": Spec("int32"),
}

# LiteRT 2.3's BUILTIN_REF resolver registers STRIDED_SLICE versions 1 to 4
# only, all with the same kernel; op_version.cc would ask for 6 (ellipsis or
# new axis) or 8 (offset), which this resolver refuses.
STRIDED_SLICE_MAX_VERSION = 4


def move_data(rng, spec: Spec, shape) -> np.ndarray:
    """Random values of `spec`'s type: quantized floats, or plain integers."""
    if spec.dtype == F32 or spec.scale is not None:
        return spec.quantize(uniform(rng, shape, -2.0, 3.0))
    return rng.integers(-100000, 100000, size=shape, dtype=spec.dtype)


def move_case(name, spec: Spec, op, version, operands, outputs, options, expected):
    """Save a one-operator case of a data-movement operator.

    `operands` lists the operator inputs in order:
    - ("data", shape): a model input of `spec`, filled with random values;
    - ("const_data", shape): a constant of `spec` with random values;
    - ("const", array): a constant index tensor;
    - ("input", array): a model input holding index values.
    `outputs` are the output shapes; `expected(*values)` computes the outputs
    with NumPy from the operand values, to check the case itself.
    """
    rng = rng_for(name)
    b = ModelBuilder()
    op_inputs, model_inputs, feeds, values = [], [], [], []
    for i, (kind, val) in enumerate(operands):
        if kind in ("data", "const_data"):
            arr = move_data(rng, spec, val)
            if kind == "data":
                t = add_act(b, f"input_{len(model_inputs)}", spec, val)
                model_inputs.append(t)
                feeds.append(arr)
            else:
                t = b.add_tensor(f"const_{i}", arr.dtype, arr.shape, data=arr, scale=spec.scale,
                                 zero_point=spec.zero_point)
        elif kind == "const":
            arr = val
            t = b.add_tensor(f"const_{i}", arr.dtype, arr.shape, data=arr)
        elif kind == "input":
            arr = val
            t = b.add_tensor(f"input_{len(model_inputs)}", arr.dtype, arr.shape)
            model_inputs.append(t)
            feeds.append(arr)
        else:
            raise ValueError(kind)
        op_inputs.append(t)
        values.append(arr)
    outs = [add_act(b, f"output_{j}", spec, s) for j, s in enumerate(outputs)]
    b.add_operator(op, op_inputs, outs, options, version=version)
    model = b.build(model_inputs, outs)

    got = run(model, feeds)
    want = expected(*values)
    want = want if isinstance(want, (list, tuple)) else [want]
    for g, w in zip(got, want, strict=True):
        if g.shape != w.shape or not np.array_equal(g, w):
            raise AssertionError(f"{name}: LiteRT and NumPy disagree")
    save_op_case(name, model, feeds, tolerance=0)


def i32(values):
    return np.array(values, dtype=np.int32)


def i64(values):
    return np.array(values, dtype=np.int64)


def transpose(name, spec, shape, perm):
    p = np.array(perm)
    out = list(np.transpose(np.zeros(shape), p).shape)
    rank = len(shape)
    if rank > 5:
        ver = 6
    elif spec.dtype == I16:
        ver = 5
    elif rank > 4:
        ver = 4
    else:
        ver = 2 if spec.dtype == I8 else 1
    move_case(name, spec, Op.TRANSPOSE, ver, [("data", shape), ("const", i32(perm))], [out],
              schema.TransposeOptionsT(), lambda x, _: np.transpose(x, p))


def slice_(name, spec, shape, begin, size, index_type=np.int32):
    stop = [d if s == -1 else b + s for d, b, s in zip(shape, begin, size)]
    index = tuple(slice(b, e) for b, e in zip(begin, stop))
    out = [e - b for b, e in zip(begin, stop)]
    if len(shape) > 4:
        ver = 5
    elif spec.dtype == I16:
        ver = 4
    else:
        ver = 2 if spec.dtype == I8 else 1
    idx = np.array(begin, dtype=index_type), np.array(size, dtype=index_type)
    move_case(name, spec, Op.SLICE, ver,
              [("data", shape), ("const", idx[0]), ("const", idx[1])], [out],
              schema.SliceOptionsT(), lambda x, *_: x[index])


def strided_slice(name, spec, shape, begin, end, strides, index, *, begin_mask=0, end_mask=0,
                  ellipsis_mask=0, new_axis_mask=0, shrink_axis_mask=0, offset=False):
    """`index` is the equivalent NumPy index expression."""
    out = list(np.zeros(shape)[index].shape)
    if len(shape) > 4:
        ver = 4
    else:
        ver = 2 if spec.dtype == I8 else 1
    opts = schema.StridedSliceOptionsT(
        beginMask=begin_mask, endMask=end_mask, ellipsisMask=ellipsis_mask,
        newAxisMask=new_axis_mask, shrinkAxisMask=shrink_axis_mask, offset=offset)
    move_case(name, spec, Op.STRIDED_SLICE, min(ver, STRIDED_SLICE_MAX_VERSION),
              [("data", shape), ("const", i32(begin)), ("const", i32(end)),
               ("const", i32(strides))], [out], opts, lambda x, *_: x[index])


def gather_ref(params, indices, axis, batch_dims):
    """TensorFlow's `gather` with `batch_dims`."""
    if axis < 0:
        axis += params.ndim
    if batch_dims < 0:
        batch_dims += indices.ndim
    if batch_dims == 0:
        return np.take(params, indices, axis=axis)
    return np.stack([gather_ref(p, i, axis - 1, batch_dims - 1)
                     for p, i in zip(params, indices)])


def gather(name, spec, shape, indices, axis=0, batch_dims=0, const_params=False,
           const_indices=False):
    indices = np.asarray(indices)
    out = list(gather_ref(np.zeros(shape), indices, axis, batch_dims).shape)
    if indices.dtype == np.int16:
        ver = 6
    elif batch_dims != 0:
        ver = 5
    elif spec.dtype == I16:
        ver = 4
    else:
        ver = 2 if spec.dtype == I8 else 1
    operands = [("const_data" if const_params else "data", shape),
                ("const" if const_indices else "input", indices)]
    move_case(name, spec, Op.GATHER, ver, operands, [out],
              schema.GatherOptionsT(axis=axis, batchDims=batch_dims),
              lambda x, i: gather_ref(x, i, axis, batch_dims))


def split(name, spec, shape, axis, num):
    outs = [list(a.shape) for a in np.split(np.zeros(shape), num, axis=axis)]
    if spec.dtype == I16:
        ver = 4
    elif spec.dtype == "int32":
        ver = 3
    else:
        ver = 2 if spec.dtype == I8 else 1
    move_case(name, spec, Op.SPLIT, ver, [("const", i32([axis])), ("data", shape)], outs,
              schema.SplitOptionsT(numSplits=num),
              lambda _, x: np.split(x, num, axis=axis))


def split_v(name, spec, shape, sizes, axis, index_type=np.int32):
    dim = shape[axis]
    known = sum(s for s in sizes if s != -1)
    real = [dim - known if s == -1 else s for s in sizes]
    cuts = np.cumsum(real)[:-1]
    outs = [list(a.shape) for a in np.split(np.zeros(shape), cuts, axis=axis)]
    ver = 2 if spec.dtype == I8 else 1
    move_case(name, spec, Op.SPLIT_V, ver,
              [("data", shape), ("const", np.array(sizes, dtype=index_type)),
               ("const", i32([axis]))], outs,
              schema.SplitVOptionsT(numSplits=len(sizes)),
              lambda x, *_: np.split(x, cuts, axis=axis))


def movement_cases():
    S = MOVE_SPECS
    # TRANSPOSE
    for t in ("f32", "int8"):
        transpose(f"transpose_2d_{t}", S[t], [3, 5], [1, 0])
        transpose(f"transpose_nhwc_to_nchw_{t}", S[t], [1, 3, 4, 5], [0, 3, 1, 2])
    transpose("transpose_negative_perm_int16", S["int16"], [2, 3, 4], [-1, 0, 1])
    transpose("transpose_3d_uint8", S["uint8"], [2, 3, 4], [2, 0, 1])
    transpose("transpose_int32", S["int32"], [4, 2, 3], [1, 2, 0])
    transpose("transpose_5d_int8", S["int8"], [2, 3, 1, 2, 4], [4, 0, 3, 1, 2])
    transpose("transpose_6d_f32", S["f32"], [2, 1, 3, 2, 1, 2], [5, 3, 1, 0, 2, 4])

    # SLICE
    for t in ("f32", "int8"):
        slice_(f"slice_4d_{t}", S[t], [1, 4, 5, 3], [0, 1, 1, 0], [1, 2, 3, 3])
    slice_("slice_size_minus_one_int64_int8", S["int8"], [2, 6, 4], [1, 2, 1], [-1, 3, -1],
           index_type=np.int64)
    slice_("slice_2d_uint8", S["uint8"], [5, 7], [2, 3], [3, -1])
    slice_("slice_int32", S["int32"], [3, 4, 2], [1, 0, 1], [2, 4, 1])
    slice_("slice_6d_int16", S["int16"], [1, 2, 3, 2, 2, 3], [0, 1, 0, 1, 0, 1],
           [-1, 1, 2, 1, 2, 2])

    # STRIDED_SLICE
    for t in ("f32", "int8"):
        strided_slice(f"strided_slice_strides_{t}", S[t], [1, 6, 6, 4], [0, 1, 0, 0],
                      [1, 5, 6, 4], [1, 2, 3, 1], np.s_[0:1, 1:5:2, 0:6:3, 0:4])
    strided_slice("strided_slice_negative_strides_int8", S["int8"], [2, 5, 3], [-1, -1, 0],
                  [0, -6, 3], [-1, -2, 1], np.s_[::-1, 4::-2, 0:3], end_mask=0b001)
    strided_slice("strided_slice_masks_f32", S["f32"], [3, 4, 5], [2, 1, 3], [0, 3, 1],
                  [1, 1, -1], np.s_[:, 1:3, :1:-1], begin_mask=0b101, end_mask=0b001)
    strided_slice("strided_slice_shrink_int8", S["int8"], [2, 4, 3], [0, 2, 0], [2, 3, 3],
                  [1, 1, 1], np.s_[:, 2, :], shrink_axis_mask=0b010)
    strided_slice("strided_slice_shrink_negative_index_int16", S["int16"], [3, 4], [-1, 1],
                  [0, 4], [1, 1], np.s_[-1, 1:], shrink_axis_mask=0b01)
    strided_slice("strided_slice_ellipsis_new_axis_int16", S["int16"], [2, 3, 4], [0, 0, 1],
                  [0, 0, 3], [1, 1, 1], np.s_[..., None, 1:3], ellipsis_mask=0b001,
                  new_axis_mask=0b010)
    strided_slice("strided_slice_partial_spec_uint8", S["uint8"], [4, 3, 2], [1], [3], [1],
                  np.s_[1:3])
    strided_slice("strided_slice_offset_int8", S["int8"], [2, 4, 3], [0, 1, 1], [2, 2, 2],
                  [1, 1, 1], np.s_[0:2, 1:3, 1:3], offset=True)
    strided_slice("strided_slice_5d_f32", S["f32"], [2, 3, 2, 3, 4], [0, 0, 0, 1, 0],
                  [2, 3, 2, 3, 4], [1, 2, 1, 1, 2], np.s_[0:2, 0:3:2, 0:2, 1:3, 0:4:2])
    strided_slice("strided_slice_int32", S["int32"], [6, 4], [5, 0], [0, 4], [-2, 1],
                  np.s_[5:0:-2, 0:4])

    # GATHER
    for t in ("f32", "int8"):
        gather(f"gather_axis0_{t}", S[t], [5, 4], i32([4, 0, 2]), const_indices=True)
    gather("gather_axis1_int64_indices_int8", S["int8"], [2, 5, 3], i64([[4, 1], [0, 4]]),
           axis=1)
    gather("gather_negative_axis_int16", S["int16"], [3, 2, 6], i32([5, 0, 3, 3]), axis=-1)
    gather("gather_batch_dims_f32", S["f32"], [2, 4, 3], i32([[3, 0], [1, 1]]), axis=1,
           batch_dims=1)
    gather("gather_embedding_int8", S["int8"], [10, 4], i32([[7, 2, 9, 0, 0, 5]]),
           const_params=True)
    gather("gather_int16_indices_uint8", S["uint8"], [6, 3], np.array([5, 1, 1], np.int16))
    gather("gather_int32", S["int32"], [4, 3], i32([3, 1]), axis=0)
    gather("gather_scalar_index_f32", S["f32"], [3, 4], np.array(2, np.int32), axis=1)

    # SPLIT and SPLIT_V
    for t in ("f32", "int8"):
        split(f"split_axis3_{t}", S[t], [1, 4, 4, 6], 3, 3)
        split_v(f"split_v_{t}", S[t], [2, 7, 3], [2, -1, 1], 1)
    split("split_negative_axis_int16", S["int16"], [2, 6, 3], -2, 2)
    split("split_axis0_uint8", S["uint8"], [4, 3], 0, 4)
    split("split_int32", S["int32"], [2, 4], 1, 2)
    split_v("split_v_int64_sizes_int16", S["int16"], [2, 3, 6], [3, 1, 2], -1,
            index_type=np.int64)


# --------------------------------------------------------------------------
# Vision cases: ARG_MAX, ARG_MIN, RESIZE_NEAREST_NEIGHBOR, RESIZE_BILINEAR,
# TRANSPOSE_CONV
# --------------------------------------------------------------------------

# LiteRT 2.3 has no int16 ARG_MAX / ARG_MIN, and registers versions 1 and 2
# only in its reference resolver (bool inputs would be version 3).
ARG_SPECS = {t: MOVE_SPECS[t] for t in ("f32", "int8", "uint8", "int32")}


def arg_min_max(name, op, t, shape, axis, axis_type=np.int32, out_type=np.int32):
    """ARG_MAX / ARG_MIN over values drawn from a few levels, so that ties
    are frequent and the first-index rule is exercised."""
    spec = ARG_SPECS[t]
    rng = rng_for(name)
    x = rng.integers(-4, 5, size=shape).astype(np.dtype(spec.dtype))
    if spec.dtype == "uint8":
        x = (x.astype(np.int16) + 128).astype(np.uint8)
    out_shape = list(np.delete(np.array(shape), axis))
    b = ModelBuilder()
    xi = add_act(b, "input", spec, shape)
    ai = b.add_tensor("axis", axis_type, [1], data=np.array([axis], dtype=axis_type))
    y = b.add_tensor("output", out_type, out_shape)
    opts = (schema.ArgMaxOptionsT() if op == Op.ARG_MAX else schema.ArgMinOptionsT())
    opts.outputType = tensor_type(out_type)
    b.add_operator(op, [xi, ai], [y], opts, version=2 if spec.dtype == I8 else 1)
    model = b.build([xi], [y])
    got = run(model, [x])[0]
    want = (np.argmax if op == Op.ARG_MAX else np.argmin)(x, axis=axis).astype(out_type)
    if got.dtype != want.dtype or not np.array_equal(got, want):
        raise AssertionError(f"{name}: LiteRT and NumPy disagree")
    save_op_case(name, model, [x], tolerance=0)


def f32_round(x):
    """C's `round` (half away from zero) of a non-negative float32."""
    return int(np.floor(np.float64(x) + 0.5))


def nearest_index(v, in_size, out_size, align, half):
    """TFLite `GetNearestNeighbor`, in float32."""
    f = np.float32
    if align and out_size > 1:
        scale = f(in_size - 1) / f(out_size - 1)
    else:
        scale = f(in_size) / f(out_size)
    x = (f(v) + (f(0.5) if half else f(0.0))) * scale
    i = min(f32_round(x) if align else int(np.floor(x)), in_size - 1)
    return max(0, i) if half else i


def resize_nearest_ref(x, size, align, half):
    ys = [nearest_index(v, x.shape[1], size[0], align, half) for v in range(size[0])]
    xs = [nearest_index(v, x.shape[2], size[1], align, half) for v in range(size[1])]
    return x[:, ys][:, :, xs]


def resize_bilinear_ref(x, size, align, half):
    """TFLite `ResizeBilinearInteger` for integers (exact), `ResizeBilinear`
    without fused multiply-adds for float32 (checked with a tolerance)."""
    n, h, w, c = x.shape
    oh, ow = size
    out = np.zeros((n, oh, ow, c), dtype=np.float64 if x.dtype == np.float32 else np.int64)
    if x.dtype in (np.int8, np.int16):
        def scale(i, o):
            if align and o > 1:
                return ((1 << 10) * (i - 1) + (o - 1) // 2) // (o - 1)
            return ((1 << 10) * i + o // 2) // o

        def interp(v, s, size_in):
            scaled = v * s + s // 2 - (1 << 9) if half else v * s
            lo = max(int(np.trunc(scaled / 1024)), 0)
            hi = min(int(np.trunc((scaled + 1023) / 1024)), size_in - 1)
            return scaled, lo, hi

        sh, sw = scale(h, oh), scale(w, ow)
        xi = x.astype(np.int64)
        for yy in range(oh):
            iy, y0, y1 = interp(yy, sh, h)
            for xx in range(ow):
                ix, x0, x1 = interp(xx, sw, w)
                dy, dx = iy - 1024 * y0, ix - 1024 * x0
                acc = (xi[:, y0, x0] * (1024 - dy) * (1024 - dx) + xi[:, y1, x0] * dy * (1024 - dx)
                       + xi[:, y0, x1] * (1024 - dy) * dx + xi[:, y1, x1] * dy * dx)
                rnd = np.where(acc > 0, 1 << 19, -(1 << 19))
                out[:, yy, xx] = np.trunc((acc + rnd) / (1 << 20))
        return out.astype(x.dtype)
    f = np.float32
    hs = f(h - 1) / f(oh - 1) if align and oh > 1 else f(h) / f(oh)
    ws = f(w - 1) / f(ow - 1) if align and ow > 1 else f(w) / f(ow)

    def interp_f(v, s, size_in):
        scaled = (f(v) + f(0.5)) * s - f(0.5) if half else f(v) * s
        return scaled, max(int(np.floor(scaled)), 0), min(int(np.ceil(scaled)), size_in - 1)

    xf = x.astype(np.float64)
    for yy in range(oh):
        iy, y0, y1 = interp_f(yy, hs, h)
        for xx in range(ow):
            ix, x0, x1 = interp_f(xx, ws, w)
            dy, dx = float(iy) - y0, float(ix) - x0
            out[:, yy, xx] = (xf[:, y0, x0] * (1 - dy) * (1 - dx) + xf[:, y1, x0] * dy * (1 - dx)
                              + xf[:, y0, x1] * (1 - dy) * dx + xf[:, y1, x1] * dy * dx)
    return out


def resize(name, op, t, shape, size, align=False, half=False):
    """RESIZE_NEAREST_NEIGHBOR / RESIZE_BILINEAR with a constant size; the
    output keeps the input quantization, as converters write it."""
    spec = MOVE_SPECS[t]
    rng = rng_for(name)
    x = move_data(rng, spec, shape)
    out_shape = [shape[0], size[0], size[1], shape[3]]
    b = ModelBuilder()
    xi = add_act(b, "input", spec, shape)
    si = b.add_tensor("size", np.int32, [2], data=np.array(size, dtype=np.int32))
    y = add_act(b, "output", spec, out_shape)
    if op == Op.RESIZE_NEAREST_NEIGHBOR:
        opts = schema.ResizeNearestNeighborOptionsT(alignCorners=align, halfPixelCenters=half)
        if spec.dtype == I16:
            ver = 4
        elif half or align:
            ver = 3
        else:
            ver = 2 if spec.dtype == I8 else 1
    else:
        opts = schema.ResizeBilinearOptionsT(alignCorners=align, halfPixelCenters=half)
        if spec.dtype == I16:
            ver = 4
        elif half:
            ver = 3
        else:
            ver = 2 if spec.dtype == I8 else 1
    b.add_operator(op, [xi, si], [y], opts, version=ver)
    model = b.build([xi], [y])
    got = run(model, [x])[0]
    if op == Op.RESIZE_NEAREST_NEIGHBOR:
        ok = np.array_equal(got, resize_nearest_ref(x, size, align, half))
    else:
        want = resize_bilinear_ref(x, size, align, half)
        if spec.dtype in (I8, I16):
            ok = np.array_equal(got, want)
        elif spec.dtype == "uint8":
            # The reference rounds `value + 0.5` down: allow the float
            # rounding of a value close to a half.
            ok = np.abs(got.astype(np.float64) - (want + 0.5)).max() <= 1.0
        else:
            ok = np.allclose(got, want, rtol=1e-5, atol=1e-5)
    if not ok:
        raise AssertionError(f"{name}: LiteRT and NumPy disagree")
    # Nearest neighbor copies values: exact for floats too.
    save_op_case(name, model, [x], tolerance=0 if op == Op.RESIZE_NEAREST_NEIGHBOR else None)


def transpose_conv_size(out, k, stride, padding):
    """The input size TFLite expects for an output of size `out`
    (`ComputeOutSize` of the forward convolution)."""
    if padding == Pad.SAME:
        return (out + stride - 1) // stride
    return (out + stride - k) // stride


def transpose_conv(name, mode, in_shape, out_ch, k, stride, padding, out_hw, *, bias=True,
                   omitted_bias=False, act=Act.NONE, per_channel=True):
    rng = rng_for(name)
    n, h, w_, c = in_shape
    if transpose_conv_size(out_hw[0], k, stride, padding) != h or \
            transpose_conv_size(out_hw[1], k, stride, padding) != w_:
        raise ValueError(f"{name}: output {out_hw} does not match input {in_shape}")
    x = uniform(rng, in_shape)
    w = weights(rng, (out_ch, k, k, c), k * k * c, 0)
    b_ = rng.normal(0.0, 0.2, size=out_ch).astype(np.float32) if bias else None
    out_shape = [n, out_hw[0], out_hw[1], out_ch]
    opts = schema.TransposeConvOptionsT(padding=padding, strideW=stride, strideH=stride,
                                        fusedActivationFunction=act)

    def build(ins, out):
        b = ModelBuilder()
        si = b.add_tensor("output_shape", np.int32, [4], data=np.array(out_shape, np.int32))
        wi, ws = add_weights(b, "filter", w, ins[0], axis=0, per_channel=per_channel)
        xi = add_act(b, "input", ins[0], in_shape)
        bi = add_bias(b, "bias", b_, ins[0], ws)
        y = add_act(b, "output", out, out_shape)
        inputs = [si, wi, xi]
        if bias or omitted_bias:
            inputs.append(bi)
        if act != Act.NONE:
            ver = 4
        elif bias:
            ver = 3
        else:
            ver = 2 if ins[0].dtype == I8 else 1
        b.add_operator(Op.TRANSPOSE_CONV, inputs, [y], opts, version=ver)
        return b.build([xi], [y])

    calibrated_case(name, mode, [x], build)


# int16 LOGISTIC and TANH: TFLite's table lookup expects an output scale of
# 2^-15 and zero points 0. The input scale picks the path of the prepare step
# (`activations.cc`): a power of two that makes `input_left_shift` 0 (or 1 for
# TANH) uses the multiplier `3 << input_left_shift`; any other scale gets a
# multiplier in (16383.5, 32767] and a shift found by doubling, or, above
# 16383.5 / 12288, a larger multiplier and no shift.
SIGMOID_I16_OUT = Spec(I16, 1.0 / 32768.0, 0)


def sigmoid_int16(name, op, scale, shape=(4, 128)):
    """LOGISTIC / TANH on int16 with a fixed input scale: half of the inputs
    cover the whole int16 range (saturation), half the interval [-12, 12]
    where the functions vary, plus the extreme values."""
    rng = rng_for(name)
    n = int(np.prod(shape))
    wide = rng.integers(-32768, 32767, size=n // 2, endpoint=True)
    limit = min(32767, max(1, int(12.0 / scale)))
    narrow = rng.integers(-limit, limit, size=n - n // 2, endpoint=True)
    x = np.concatenate([wide, narrow])
    x[:8] = [-32768, -32767, -1, 0, 1, 2, 32766, 32767]
    x = x.astype(np.int16).reshape(shape)
    model = single_op(op, [Spec(I16, scale, 0)], [list(shape)], SIGMOID_I16_OUT, list(shape))
    save_op_case(name, model, [x])


def int16_activation_cases():
    for op, opname in ((Op.LOGISTIC, "logistic"), (Op.TANH, "tanh")):
        # Calibrated on [-6, 6]: a general scale, doubled up to the table scale.
        sigmoid_int16(f"{opname}_scale_6_int16", op, float(np.float32(6.0 / 32767.0)))
        # 2^-12: input_left_shift 0, the power-of-two multiplier 3.
        sigmoid_int16(f"{opname}_pot_2e-12_int16", op, 2.0 ** -12)
        # 2^-11: the power-of-two case of TANH, a general scale for LOGISTIC.
        sigmoid_int16(f"{opname}_pot_2e-11_int16", op, 2.0 ** -11)
        # 2^-8: a power of two outside the power-of-two case (shift 8).
        sigmoid_int16(f"{opname}_pot_2e-8_int16", op, 2.0 ** -8)
        # Scales above 16383.5 / 12288: no shift, multiplier 36864 and 61440;
        # nearly every input saturates.
        sigmoid_int16(f"{opname}_large_scale_int16", op, 3.0)
        sigmoid_int16(f"{opname}_largest_scale_int16", op, 5.0)
        # A tiny scale: a 24-bit shift, every output close to sigmoid(0).
        sigmoid_int16(f"{opname}_tiny_scale_int16", op, 1e-7)


def vision_cases():
    S = MOVE_SPECS
    NN, BL = Op.RESIZE_NEAREST_NEIGHBOR, Op.RESIZE_BILINEAR
    # ARG_MAX / ARG_MIN
    arg_min_max("arg_max_last_axis_f32", Op.ARG_MAX, "f32", [2, 3, 7], -1)
    arg_min_max("arg_max_channels_int8", Op.ARG_MAX, "int8", [1, 4, 4, 6], 3)
    arg_min_max("arg_max_axis0_int64_axis_int32", Op.ARG_MAX, "int32", [5, 6], 0,
                axis_type=np.int64)
    arg_min_max("arg_max_1d_uint8", Op.ARG_MAX, "uint8", [10], 0)
    arg_min_max("arg_min_axis1_int64_out_uint8", Op.ARG_MIN, "uint8", [3, 5, 4], 1,
                out_type=np.int64)
    arg_min_max("arg_min_negative_axis_int8", Op.ARG_MIN, "int8", [2, 3, 5], -2)
    arg_min_max("arg_min_last_axis_int64_f32", Op.ARG_MIN, "f32", [4, 9], 1,
                axis_type=np.int64, out_type=np.int64)

    # RESIZE_NEAREST_NEIGHBOR
    for t in ("f32", "int8"):
        resize(f"resize_nearest_up_{t}", NN, t, [1, 3, 4, 2], [6, 8])
    resize("resize_nearest_down_odd_int8", NN, "int8", [1, 7, 9, 3], [3, 4])
    resize("resize_nearest_align_corners_uint8", NN, "uint8", [2, 5, 4, 2], [7, 9], align=True)
    resize("resize_nearest_half_pixel_int16", NN, "int16", [1, 4, 5, 3], [9, 7], half=True)
    resize("resize_nearest_half_pixel_down_int8", NN, "int8", [1, 9, 6, 2], [4, 4], half=True)
    resize("resize_nearest_align_half_f32", NN, "f32", [1, 5, 4, 1], [3, 10], align=True,
           half=True)
    resize("resize_nearest_int32", NN, "int32", [1, 2, 3, 2], [5, 3])

    # RESIZE_BILINEAR
    for t in ("f32", "int8", "int16", "uint8"):
        resize(f"resize_bilinear_up_{t}", BL, t, [1, 3, 4, 2], [7, 9])
        resize(f"resize_bilinear_half_pixel_{t}", BL, t, [1, 5, 4, 3], [9, 10], half=True)
    for t in ("f32", "int8", "uint8"):
        resize(f"resize_bilinear_align_corners_{t}", BL, t, [2, 4, 5, 2], [7, 6], align=True)
    for t in ("f32", "int8"):
        resize(f"resize_bilinear_down_odd_{t}", BL, t, [1, 9, 7, 3], [4, 3])
    resize("resize_bilinear_half_pixel_down_int16", BL, "int16", [1, 8, 8, 2], [3, 5],
           half=True)
    resize("resize_bilinear_half_pixel_large_uint8", BL, "uint8", [1, 8, 8, 4], [23, 29],
           half=True)

    # TRANSPOSE_CONV
    for mode in (I8, F32):
        s = "_" + {I8: "int8", F32: "f32"}[mode]
        transpose_conv("transpose_conv_3x3_stride2_same" + s, mode, [1, 4, 4, 8], 6, 3, 2,
                       Pad.SAME, (8, 8))
        transpose_conv("transpose_conv_3x3_stride1_valid_no_bias" + s, mode, [1, 5, 5, 4], 8, 3,
                       1, Pad.VALID, (7, 7), bias=False)
        transpose_conv("transpose_conv_2x2_stride2_valid" + s, mode, [1, 3, 4, 6], 4, 2, 2,
                       Pad.VALID, (6, 8))
        transpose_conv("transpose_conv_3x3_stride2_same_odd" + s, mode, [1, 4, 5, 3], 5, 3, 2,
                       Pad.SAME, (7, 9))
        transpose_conv("transpose_conv_stride2_same_relu6" + s, mode, [1, 4, 4, 4], 4, 3, 2,
                       Pad.SAME, (8, 8), act=Act.RELU6)
        transpose_conv("transpose_conv_deep_stride2_same" + s, mode, [1, 3, 3, 24], 8, 3, 2,
                       Pad.SAME, (6, 6))
    transpose_conv("transpose_conv_deep_stride1_same_int8", I8, [1, 4, 4, 20], 6, 3, 1,
                   Pad.SAME, (4, 4))
    transpose_conv("transpose_conv_deep_stride2_valid_int8", I8, [1, 3, 4, 17], 5, 4, 2,
                   Pad.VALID, (8, 10))
    transpose_conv("transpose_conv_stride3_valid_int8", I8, [1, 3, 3, 4], 4, 2, 3, Pad.VALID,
                   (8, 8))
    transpose_conv("transpose_conv_valid_largest_output_int8", I8, [1, 4, 4, 3], 4, 3, 2,
                   Pad.VALID, (10, 10))
    transpose_conv("transpose_conv_2x2_stride2_same_odd_int8", I8, [1, 4, 4, 4], 4, 2, 2,
                   Pad.SAME, (7, 7))
    transpose_conv("transpose_conv_batch2_omitted_bias_int8", I8, [2, 3, 3, 4], 3, 3, 2,
                   Pad.SAME, (6, 6), bias=False, omitted_bias=True)
    transpose_conv("transpose_conv_per_tensor_int8", I8, [1, 3, 3, 5], 4, 3, 2, Pad.SAME,
                   (6, 6), per_channel=False)
    transpose_conv("transpose_conv_relu_f32", F32, [1, 3, 3, 2], 3, 4, 2, Pad.SAME, (5, 6),
                   act=Act.RELU)


# --------------------------------------------------------------------------
# Reductions, layout, PRELU, element-wise and comparison cases
# --------------------------------------------------------------------------


def to_uint8_spec(spec: Spec) -> Spec:
    """The uint8 quantization whose values are those of int8 `spec` plus 128."""
    return Spec("uint8", spec.scale, spec.zero_point + 128)


def reduce_out_shape(shape, axis, keep_dims):
    axes = {a % len(shape) for a in axis}
    if keep_dims:
        return [1 if i in axes else d for i, d in enumerate(shape)]
    return [d for i, d in enumerate(shape) if i not in axes]


def reduce_model(op, in_spec, shape, axis, axis_type, keep_dims, out_spec, version):
    b = ModelBuilder()
    xi = add_act(b, "input", in_spec, shape)
    ai = b.add_tensor("axis", axis_type, [len(axis)], data=np.array(axis, dtype=axis_type))
    y = add_act(b, "output", out_spec, reduce_out_shape(shape, axis, keep_dims))
    b.add_operator(op, [xi, ai], [y], schema.ReducerOptionsT(keepDims=keep_dims),
                   version=version)
    return b.build([xi], [y])


def reduce_min_max(name, op, t, shape, axis, keep_dims=False):
    """REDUCE_MAX / REDUCE_MIN: the output keeps the input quantization (TFLite
    requires it); checked against NumPy."""
    spec = MOVE_SPECS[t]
    x = move_data(rng_for(name), spec, shape)
    ver = {"f32": 1, "int32": 1, "uint8": 1, "int8": 2, "int16": 3}[t]
    model = reduce_model(op, spec, shape, axis, np.int32, keep_dims, spec, ver)
    axes = tuple(a % len(shape) for a in axis)
    want = (np.max if op == Op.REDUCE_MAX else np.min)(x, axis=axes, keepdims=keep_dims)
    got = run(model, [x])[0]
    if got.shape != want.shape or not np.array_equal(got, want):
        raise AssertionError(f"{name}: LiteRT and NumPy disagree")
    save_op_case(name, model, [x], tolerance=0)


def quantized_sum(name, t, shape, axis, keep_dims=False, out_scale=None):
    """Quantized SUM, its output range calibrated on the float sum (or
    `out_scale`, to saturate).

    Workaround (issue #27): LiteRT 2.3's reference SUM reads int8 (and int16)
    data as uint8 bytes (tflite/kernels/reduce.cc, `QuantizedMeanOrSum` calls
    the reference kernel with `GetTensorData<uint8_t>` for every type; fixed
    on LiteRT's main branch). Its uint8 path is right, and computes exactly
    what the int8 path should once the data and both zero points are shifted
    by 128: the int8 golden outputs come from the equivalent uint8 model,
    shifted back. Drop this (and `expected`) with a LiteRT release that
    passes `GetTensorData<T>`.
    """
    rng = rng_for(name)
    xf = uniform(rng, shape, -1.0, 3.0)
    axes = tuple(a % len(shape) for a in axis)
    yf = np.sum(xf, axis=axes, keepdims=keep_dims)
    in8, out8 = range_spec(I8, xf), range_spec(I8, yf)
    if out_scale is not None:
        out8 = Spec(I8, out_scale, out8.zero_point)
    in_u8, out_u8 = to_uint8_spec(in8), to_uint8_spec(out8)
    xu = in_u8.quantize(xf)
    model_u8 = reduce_model(Op.SUM, in_u8, shape, axis, np.int32, keep_dims, out_u8, 1)
    if t == "uint8":
        save_op_case(name, model_u8, [xu], tolerance=0)
        return
    yu = run(model_u8, [xu])[0]
    model = reduce_model(Op.SUM, in8, shape, axis, np.int32, keep_dims, out8, 2)
    x8 = (xu.astype(np.int16) - 128).astype(np.int8)
    y8 = (yu.astype(np.int16) - 128).astype(np.int8)
    save_op_case(name, model, [x8], tolerance=0, expected=[y8])


def int16_sum(name, shape, axis, keep_dims=False):
    """int16 SUM (zero points 0, as TFLite requires). LiteRT 2.3 reads int16
    data as uint8 bytes too (see `quantized_sum`); the golden outputs come from
    the uint8 model with zero points 128, whose values are those of the int16
    model plus 128. Inputs stay in int8 range and outputs must not saturate in
    uint8, so that both models compute the same sums and products."""
    rng = rng_for(name)
    xf = uniform(rng, shape, -1.0, 1.0)
    axes = tuple(a % len(shape) for a in axis)
    yf = np.sum(xf, axis=axes, keepdims=keep_dims)
    in_scale = float(np.float32(np.abs(xf).max() / 127.0))
    out_scale = float(np.float32(np.abs(yf).max() / 100.0))
    in_u8, out_u8 = Spec("uint8", in_scale, 128), Spec("uint8", out_scale, 128)
    xu = in_u8.quantize(xf)
    model_u8 = reduce_model(Op.SUM, in_u8, shape, axis, np.int32, keep_dims, out_u8, 1)
    yu = run(model_u8, [xu])[0]
    if yu.min() == 0 or yu.max() == 255:
        raise AssertionError(f"{name}: the uint8 sum saturates")
    in16, out16 = Spec(I16, in_scale, 0), Spec(I16, out_scale, 0)
    # LiteRT 2.3's BUILTIN_REF resolver registers SUM versions 1 and 2 only.
    model = reduce_model(Op.SUM, in16, shape, axis, np.int32, keep_dims, out16, 2)
    x16 = xu.astype(np.int16) - 128
    y16 = yu.astype(np.int16) - 128
    save_op_case(name, model, [x16], tolerance=0, expected=[y16])


def float_sum(name, t, shape, axis, keep_dims=False):
    spec = MOVE_SPECS[t]
    x = move_data(rng_for(name), spec, shape)
    model = reduce_model(Op.SUM, spec, shape, axis, np.int32, keep_dims, spec, 1)
    save_op_case(name, model, [x])


def reduce_cases():
    MAX, MIN = Op.REDUCE_MAX, Op.REDUCE_MIN
    # SUM
    float_sum("sum_axes_1_2_keep_dims_f32", "f32", [2, 3, 4, 5], [1, 2], keep_dims=True)
    float_sum("sum_negative_axis_f32", "f32", [3, 4, 5], [-1])
    float_sum("sum_all_axes_f32", "f32", [2, 3, 4], [0, 1, 2])
    float_sum("sum_duplicate_axes_int32", "int32", [4, 3, 5], [0, -3, 2])
    quantized_sum("sum_axes_1_2_keep_dims_int8", "int8", [1, 4, 4, 8], [1, 2], keep_dims=True)
    quantized_sum("sum_negative_axis_int8", "int8", [2, 3, 7], [-1])
    quantized_sum("sum_saturated_int8", "int8", [2, 6, 5], [1], out_scale=0.01)
    quantized_sum("sum_axis0_uint8", "uint8", [5, 3, 4], [0])
    quantized_sum("sum_axes_0_2_uint8", "uint8", [3, 4, 5], [0, 2], keep_dims=True)
    int16_sum("sum_axis1_int16", [3, 6, 4], [1])
    int16_sum("sum_all_axes_keep_dims_int16", [2, 3, 4], [0, 1, 2], keep_dims=True)
    # REDUCE_MAX / REDUCE_MIN
    for op, opname in ((MAX, "reduce_max"), (MIN, "reduce_min")):
        reduce_min_max(f"{opname}_axes_1_2_keep_dims_int8", op, "int8", [1, 4, 4, 6], [1, 2],
                       keep_dims=True)
        reduce_min_max(f"{opname}_negative_axis_f32", op, "f32", [2, 3, 7], [-1])
        reduce_min_max(f"{opname}_all_axes_f32", op, "f32", [3, 4, 2], [0, 1, 2])
        reduce_min_max(f"{opname}_axis0_uint8", op, "uint8", [5, 3, 4], [0])
        reduce_min_max(f"{opname}_axes_0_2_int16", op, "int16", [3, 4, 5], [0, -1])
        reduce_min_max(f"{opname}_axis1_int32", op, "int32", [4, 6, 3], [1], keep_dims=True)


LAYOUT_SPECS = {**MOVE_SPECS, "int64": Spec("int64")}


def pack(name, t, shape, n, axis):
    spec = LAYOUT_SPECS[t]
    ver = {"int8": 2, "int16": 3}.get(t, 1)
    out = list(np.stack([np.zeros(shape)] * n, axis=axis).shape)
    move_case(name, spec, Op.PACK, ver, [("data", shape)] * n, [out],
              schema.PackOptionsT(valuesCount=n, axis=axis),
              lambda *xs: np.stack(xs, axis=axis))


def unpack(name, t, shape, axis):
    spec = LAYOUT_SPECS[t]
    ver = {"int8": 2, "uint8": 2, "int16": 4}.get(t, 1)
    n = shape[axis]
    out = [d for i, d in enumerate(shape) if i != axis % len(shape)]
    move_case(name, spec, Op.UNPACK, ver, [("data", shape)], [out] * n,
              schema.UnpackOptionsT(num=n, axis=axis),
              lambda x: [np.take(x, i, axis=axis) for i in range(n)])


def space_to_depth_ref(x, bs):
    b, h, w, d = x.shape
    y = x.reshape(b, h // bs, bs, w // bs, bs, d).transpose(0, 1, 3, 2, 4, 5)
    return y.reshape(b, h // bs, w // bs, bs * bs * d)


def depth_to_space_ref(x, bs):
    b, h, w, d = x.shape
    y = x.reshape(b, h, w, bs, bs, d // (bs * bs)).transpose(0, 1, 3, 2, 4, 5)
    return y.reshape(b, h * bs, w * bs, d // (bs * bs))


def depth_space(name, op, t, shape, bs):
    spec = LAYOUT_SPECS[t]
    ref = space_to_depth_ref if op == Op.SPACE_TO_DEPTH else depth_to_space_ref
    out = list(ref(np.zeros(shape), bs).shape)
    options = (schema.SpaceToDepthOptionsT if op == Op.SPACE_TO_DEPTH
               else schema.DepthToSpaceOptionsT)()
    options.blockSize = bs
    # LiteRT 2.3's BUILTIN_REF resolver registers DEPTH_TO_SPACE version 1 only
    # (op_version.cc asks for 2 on int8), with the same kernel for every type.
    ver = 2 if t == "int8" and op == Op.SPACE_TO_DEPTH else 1
    move_case(name, spec, op, ver, [("data", shape)], [out], options, lambda x: ref(x, bs))


def as_4d(shape):
    """TFLite's 4D view of a rank 3 shape: [b, h, d] is [b, h, 1, d]."""
    return list(shape) if len(shape) == 4 else [shape[0], shape[1], 1, shape[2]]


def space_to_batch_ref(x, block, pads, pad_value):
    b, h, w, d = as_4d(x.shape)
    block = list(block) + [1] * (2 - len(block))
    pads = [list(p) for p in pads] + [[0, 0]] * (2 - len(pads))
    xp = np.pad(x.reshape(b, h, w, d), [(0, 0), *map(tuple, pads), (0, 0)],
                constant_values=pad_value)
    (bh, bw), (_, hp, wp, _) = block, xp.shape
    y = xp.reshape(b, hp // bh, bh, wp // bw, bw, d).transpose(2, 4, 0, 1, 3, 5)
    y = y.reshape(bh * bw * b, hp // bh, wp // bw, d)
    return y if x.ndim == 4 else y.reshape(y.shape[0], y.shape[1], d)


def batch_to_space_ref(x, block, crops):
    b, h, w, d = as_4d(x.shape)
    block = list(block) + [1] * (2 - len(block))
    crops = [list(c) for c in crops] + [[0, 0]] * (2 - len(crops))
    (bh, bw), ob = block, b // (block[0] * block[1])
    y = x.reshape(bh, bw, ob, h, w, d).transpose(2, 3, 0, 4, 1, 5)
    y = y.reshape(ob, h * bh, w * bw, d)
    y = y[:, crops[0][0]:h * bh - crops[0][1], crops[1][0]:w * bw - crops[1][1], :]
    return y if x.ndim == 4 else y.reshape(y.shape[0], y.shape[1], d)


def space_batch(name, op, t, shape, block, pads):
    """SPACE_TO_BATCH_ND (`pads` are paddings) or BATCH_TO_SPACE_ND (`pads` are
    crops). Quantized padding is the zero point, as in TFLite."""
    spec = LAYOUT_SPECS[t]
    ver = {"int8": 2, "uint8": 2, "int16": 4}.get(t, 3 if len(shape) == 3 else 1)
    if op == Op.SPACE_TO_BATCH_ND:
        pad_value = spec.zero_point if spec.zero_point is not None else 0
        ref = lambda x, *_: space_to_batch_ref(x, block, pads, pad_value)  # noqa: E731
        options = schema.SpaceToBatchNDOptionsT()
    else:
        ref = lambda x, *_: batch_to_space_ref(x, block, pads)  # noqa: E731
        options = schema.BatchToSpaceNDOptionsT()
    out = list(ref(np.zeros(shape, dtype=np.float32)).shape)
    move_case(name, spec, op, ver,
              [("data", shape), ("const", i32(block)), ("const", i32(pads))], [out],
              options, ref)


def layout_cases():
    # PACK
    pack("pack_axis0_f32", "f32", [2, 3], 3, 0)
    pack("pack_axis1_int8", "int8", [2, 3, 4], 2, 1)
    pack("pack_negative_axis_int16", "int16", [3, 2], 4, -1)
    pack("pack_scalars_uint8", "uint8", [], 5, 0)
    pack("pack_last_axis_int32", "int32", [2, 2, 3], 2, 3)
    pack("pack_int64", "int64", [4], 3, 1)
    # UNPACK
    unpack("unpack_axis0_f32", "f32", [3, 2, 4], 0)
    unpack("unpack_axis1_int8", "int8", [2, 4, 3], 1)
    unpack("unpack_negative_axis_int16", "int16", [2, 3, 5], -1)
    unpack("unpack_to_scalars_uint8", "uint8", [6], 0)
    unpack("unpack_int32", "int32", [2, 3], 1)
    # SPACE_TO_DEPTH, DEPTH_TO_SPACE
    S2D, D2S = Op.SPACE_TO_DEPTH, Op.DEPTH_TO_SPACE
    depth_space("space_to_depth_2_f32", S2D, "f32", [1, 4, 6, 3], 2)
    depth_space("space_to_depth_3_int8", S2D, "int8", [2, 6, 6, 2], 3)
    depth_space("space_to_depth_uint8", S2D, "uint8", [1, 2, 2, 1], 2)
    depth_space("space_to_depth_whole_int32", S2D, "int32", [1, 4, 4, 5], 4)
    depth_space("space_to_depth_int64", S2D, "int64", [2, 2, 4, 1], 2)
    depth_space("depth_to_space_2_f32", D2S, "f32", [1, 2, 3, 12], 2)
    depth_space("depth_to_space_3_int8", D2S, "int8", [2, 2, 2, 18], 3)
    depth_space("depth_to_space_uint8", D2S, "uint8", [1, 3, 1, 4], 2)
    depth_space("depth_to_space_whole_int32", D2S, "int32", [1, 1, 1, 16], 4)
    # SPACE_TO_BATCH_ND, BATCH_TO_SPACE_ND
    S2B, B2S = Op.SPACE_TO_BATCH_ND, Op.BATCH_TO_SPACE_ND
    space_batch("space_to_batch_nd_f32", S2B, "f32", [1, 4, 4, 3], [2, 2], [[0, 0], [0, 0]])
    space_batch("space_to_batch_nd_padded_int8", S2B, "int8", [2, 5, 3, 2], [2, 2],
                [[1, 0], [0, 1]])
    space_batch("space_to_batch_nd_rank3_uint8", S2B, "uint8", [2, 5, 3], [3], [[1, 0]])
    space_batch("space_to_batch_nd_int16", S2B, "int16", [1, 3, 4, 2], [3, 2],
                [[0, 0], [1, 1]])
    space_batch("space_to_batch_nd_padding_only_f32", S2B, "f32", [1, 2, 2, 1], [1, 1],
                [[1, 1], [0, 2]])
    space_batch("batch_to_space_nd_f32", B2S, "f32", [4, 2, 2, 3], [2, 2], [[0, 0], [0, 0]])
    space_batch("batch_to_space_nd_cropped_int8", B2S, "int8", [8, 3, 2, 2], [2, 2],
                [[1, 0], [0, 1]])
    space_batch("batch_to_space_nd_rank3_uint8", B2S, "uint8", [6, 2, 3], [3], [[1, 0]])
    space_batch("batch_to_space_nd_int16", B2S, "int16", [6, 1, 3, 2], [3, 2],
                [[0, 0], [1, 1]])
    space_batch("batch_to_space_nd_large_crops_f32", B2S, "f32", [4, 3, 3, 1], [2, 2],
                [[2, 1], [1, 2]])


# TensorFlow Lite Micro's fixed-point requantization with double rounding
# (`TFLITE_SINGLE_ROUNDING=0`), to check that LiteRT's outputs are also TFLM's
# in this mode where their preparation differs.


def quantize_multiplier(real: float) -> tuple[int, int]:
    """TFLite `QuantizeMultiplier` (`real` is a Python float, i.e. a double)."""
    if real == 0.0:
        return 0, 0
    mantissa, shift = math.frexp(real)
    q = int(math.floor(abs(mantissa) * (1 << 31) + 0.5)) * (1 if mantissa > 0 else -1)
    if q == 1 << 31:
        q //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return q, shift


def multiply_by_quantized_multiplier(x: int, multiplier: int, shift: int) -> int:
    """TFLite `MultiplyByQuantizedMultiplier` without `TFLITE_SINGLE_ROUNDING`."""
    a = x * (1 << max(shift, 0))
    a = (a + (1 << 31)) % (1 << 32) - (1 << 31)  # int32 wrap-around
    if a == multiplier == -(1 << 31):
        high = (1 << 31) - 1
    else:
        ab = a * multiplier
        n = ab + ((1 << 30) if ab >= 0 else 1 - (1 << 30))
        high = (abs(n) >> 31) * (1 if n >= 0 else -1)  # C division truncates
    exponent = max(-shift, 0)
    mask = (1 << exponent) - 1
    remainder = high & mask
    threshold = (mask >> 1) + (1 if high < 0 else 0)
    return (high >> exponent) + (1 if remainder > threshold else 0)


def tflm_prelu(x, alpha, xs: Spec, as_: Spec, ys: Spec):
    """TensorFlow Lite Micro's quantized PRELU (multipliers in double)."""
    m1 = quantize_multiplier(float(xs.scale) / float(ys.scale))
    m2 = quantize_multiplier(float(xs.scale) * float(as_.scale) / float(ys.scale))
    info = np.iinfo(ys.dtype)
    alpha = np.broadcast_to(alpha, x.shape)
    out = np.empty(x.shape, dtype=ys.dtype)
    for i in np.ndindex(x.shape):
        v = int(x[i]) - xs.zero_point
        if v >= 0:
            r = multiply_by_quantized_multiplier(v, *m1)
        else:
            r = multiply_by_quantized_multiplier(v * (int(alpha[i]) - as_.zero_point), *m2)
        out[i] = min(max(r + ys.zero_point, info.min), info.max)
    return out


def prelu(name, mode, shape, alpha_shape, const_alpha=True, out_range=None):
    """PRELU. Quantized cases are checked against TensorFlow Lite Micro's
    formula: LiteRT computes the multiplier ratios in float, TFLM in double,
    which may round a multiplier differently (a case where the outputs differ
    would be refused here)."""
    rng = rng_for(name)
    x = uniform(rng, shape, -3.0, 2.0)
    a = uniform(rng, alpha_shape, -0.3, 0.6)
    yf = np.where(x >= 0, x, x * a)
    if out_range is not None:
        yf = np.array(out_range, dtype=np.float32)
    if mode == F32:
        xs = as_ = ys = FLOAT
    elif mode == "uint8":
        xs, as_, ys = (to_uint8_spec(range_spec(I8, v)) for v in (x, a, yf))
    else:
        xs, ys = range_spec(mode, x), range_spec(mode, yf)
        as_ = range_spec(I8, a)
    xq, aq = xs.quantize(x), as_.quantize(a)
    b = ModelBuilder()
    xi = add_act(b, "input", xs, shape)
    if const_alpha:
        ai = b.add_tensor("alpha", aq.dtype, alpha_shape, data=aq, scale=as_.scale,
                          zero_point=as_.zero_point)
        inputs, feeds = [xi], [xq]
    else:
        ai = add_act(b, "alpha", as_, alpha_shape)
        inputs, feeds = [xi, ai], [xq, aq]
    y = add_act(b, "output", ys, shape)
    # LiteRT 2.3's BUILTIN_REF resolver registers PRELU version 1 only, with
    # the same kernel for every type.
    b.add_operator(Op.PRELU, [xi, ai], [y], version=1)
    model = b.build(inputs, [y])
    if mode != F32:
        got = run(model, feeds)[0]
        if not np.array_equal(got, tflm_prelu(xq, aq, xs, as_, ys)):
            raise AssertionError(f"{name}: LiteRT and TensorFlow Lite Micro disagree")
    save_op_case(name, model, feeds)


def prelu_cases():
    prelu("prelu_channel_alpha_f32", F32, [1, 4, 4, 3], [3])
    prelu("prelu_same_shape_alpha_input_f32", F32, [2, 5], [2, 5], const_alpha=False)
    prelu("prelu_channel_alpha_int8", I8, [1, 4, 4, 3], [1, 1, 3])
    prelu("prelu_alpha_input_int8", I8, [2, 3, 4], [3, 4], const_alpha=False)
    prelu("prelu_saturated_int8", I8, [2, 8], [8], out_range=[-0.2, 0.3])
    prelu("prelu_uint8", "uint8", [2, 6], [6])
    prelu("prelu_int16", I16, [1, 3, 3, 2], [2])


def same_multiplier(name, litert_real: float, tflm_real: float):
    """Fail unless LiteRT's and TensorFlow Lite Micro's ratios give the same
    `QuantizeMultiplier`: where the rest of the kernel is the same code, the
    case then holds for both."""
    if quantize_multiplier(litert_real) != quantize_multiplier(tflm_real):
        raise AssertionError(f"{name}: LiteRT and TFLM multipliers differ")


def unary_case(name, op, spec_in, spec_out, x, ver=1, tolerance=None):
    """A one-operator unary case on the quantized (or raw) values `x`."""
    b = ModelBuilder()
    xi = add_act(b, "input", spec_in, list(x.shape))
    y = add_act(b, "output", spec_out, list(x.shape))
    b.add_operator(op, [xi], [y], version=ver)
    save_op_case(name, b.build([xi], [y]), [x], tolerance)


def float_unary(name, op, shape, lo, hi, special=(), tolerance=None):
    x = uniform(rng_for(name), shape, lo, hi)
    x.flat[:len(special)] = special
    unary_case(name, op, FLOAT, FLOAT, x, tolerance=tolerance)


def float_unary_wide(name, op, shape, special, tolerance):
    """A float unary case whose magnitudes span 1 to 1e38, with random signs."""
    rng = rng_for(name)
    x = (rng.choice([-1.0, 1.0], size=shape) * 10.0 ** rng.uniform(0.0, 38.0, size=shape))
    x = x.astype(np.float32)
    x.flat[:len(special)] = special
    unary_case(name, op, FLOAT, FLOAT, x, tolerance=tolerance)


def abs_q(name, dtype, shape, s_in, z_in, s_out, z_out):
    f32 = np.float32
    same_multiplier(name, float(f32(s_in) / f32(s_out)), s_in / s_out)
    xs, ys = Spec(dtype, s_in, z_in), Spec(dtype, s_out, z_out)
    x = xs.quantize(uniform(rng_for(name), shape, -2.0, 1.5))
    unary_case(name, Op.ABS, xs, ys, x, ver={I8: 2, I16: 3}[dtype])


def rsqrt_q(name, shape, s_in, z_in, s_out, z_out):
    """int8 RSQRT on non-negative values (TFLite fails on negative ones), one
    of them exactly zero (the output is then 127)."""
    f32 = np.float32
    same_multiplier(name, 1.0 / float(np.sqrt(f32(s_in)) * f32(s_out)),
                    1.0 / (math.sqrt(s_in) * s_out))
    xs, ys = Spec(I8, s_in, z_in), Spec(I8, s_out, z_out)
    x = xs.quantize(uniform(rng_for(name), shape, 0.0, 3.0))
    x.flat[0] = z_in
    unary_case(name, Op.RSQRT, xs, ys, x, ver=2)


def unary_cases():
    float_unary("abs_f32", Op.ABS, [2, 3, 4], -3.0, 3.0, [-0.0, np.inf, -np.inf])
    float_unary("neg_f32", Op.NEG, [3, 5], -3.0, 3.0, [0.0, -0.0])
    float_unary("sqrt_f32", Op.SQRT, [2, 7], 0.0, 9.0, [0.0, 1.0, 4.0])
    float_unary("rsqrt_f32", Op.RSQRT, [2, 7], 0.01, 9.0, [1.0, 4.0, 0.25])
    float_unary("exp_f32", Op.EXP, [4, 6], -10.0, 10.0, [0.0, -100.0, 1.0])
    float_unary("log_f32", Op.LOG, [4, 6], 0.001, 100.0, [1.0, np.e, 0.0])
    # LiteRT calls the C library's `sinf` and `cosf`: nanoglia ports glibc's, so the outputs must
    # match bit for bit. Zeros, tiny and subnormal values take the early return below 2^-12;
    # pi / 2 and -pi take the fast reduction (0.75 to 120); values around 120 cross into the
    # large-argument reduction. The random values (-10 to 10) cover the rest, also the range
    # 2^-12 to 0.75, where no reduction happens.
    trig = [0.0, -0.0, 1e-5, -1e-40, np.pi / 2, -np.pi, 100.0, 119.99999, 120.0, -120.00001]
    float_unary("sin_f32", Op.SIN, [4, 6], -10.0, 10.0, trig, tolerance=0)
    float_unary("cos_f32", Op.COS, [4, 6], -10.0, 10.0, trig, tolerance=0)
    huge = [np.finfo(np.float32).max, -np.finfo(np.float32).max, 8388608.0, -1e30, 3.0e9]
    float_unary_wide("sin_large_f32", Op.SIN, [4, 6], huge, tolerance=0)
    float_unary_wide("cos_large_f32", Op.COS, [4, 6], huge, tolerance=0)
    rng = rng_for("abs_int32")
    unary_case("abs_int32", Op.ABS, Spec("int32"), Spec("int32"),
               rng.integers(-100000, 100000, size=[3, 4], dtype=np.int32))
    rng = rng_for("abs_raw_int16")
    unary_case("abs_raw_int16", Op.ABS, Spec(I16), Spec(I16),
               rng.integers(-30000, 30000, size=[10], dtype=np.int16))
    rng = rng_for("neg_int32")
    unary_case("neg_int32", Op.NEG, Spec("int32"), Spec("int32"),
               rng.integers(-100000, 100000, size=[2, 5], dtype=np.int32))
    rng = rng_for("neg_int64")
    unary_case("neg_int64", Op.NEG, Spec("int64"), Spec("int64"),
               rng.integers(-10**12, 10**12, size=[7], dtype=np.int64))
    # Scales whose ratios f32 and f64 compute alike (see `same_multiplier`).
    abs_q("abs_rescaled_int8", I8, [2, 4, 5], 3 / 256, -10, 1 / 64, -128)
    abs_q("abs_same_scale_int8", I8, [3, 6], 0.02, 5, 0.02, -128)
    abs_q("abs_int16", I16, [4, 5], 5 / 4096, 0, 1 / 256, 0)
    rsqrt_q("rsqrt_int8", [3, 7], 9 / 1024, -128, 5 / 128, -128)
    rsqrt_q("rsqrt_offset_int8", [2, 9], 1 / 64, -100, 3 / 128, -120)


def binary_case(name, op, specs, out_spec, values, options, ver=1):
    """A one-operator case with two model inputs `values` (already of the
    specs' types) and an output of their broadcast shape."""
    b = ModelBuilder()
    ins = [add_act(b, f"input_{i}", s, list(v.shape)) for i, (s, v) in
           enumerate(zip(specs, values))]
    out_shape = list(np.broadcast_shapes(*(v.shape for v in values)))
    y = add_act(b, "output", out_spec, out_shape)
    b.add_operator(op, ins, [y], options, version=ver)
    save_op_case(name, b.build(ins, [y]), list(values))


def div_f32(name, shape_a, shape_b, act=Act.NONE, zeros=False):
    """f32 DIV; with `zeros`, some denominators are 0 (TFLite clamps the
    infinities to the activation range, here the largest finite floats) and
    one numerator too (0 / 0 is NaN)."""
    rng = rng_for(name)
    a = uniform(rng, shape_a, -3.0, 3.0)
    b = uniform(rng, shape_b, 0.5, 2.0) * rng.choice([-1, 1], size=shape_b).astype(np.float32)
    if zeros:
        b.flat[0] = 0.0
        a.flat[0] = 0.0
    binary_case(name, Op.DIV, [FLOAT, FLOAT], FLOAT, [a, b],
                schema.DivOptionsT(fusedActivationFunction=act))


def div_int32(name, shape_a, shape_b, act=Act.NONE):
    rng = rng_for(name)
    a = rng.integers(-1000, 1000, size=shape_a, dtype=np.int32)
    b = rng.integers(1, 50, size=shape_b, dtype=np.int32) * rng.choice([-1, 1], size=shape_b)
    i32_ = Spec("int32")
    binary_case(name, Op.DIV, [i32_, i32_], i32_, [a, b.astype(np.int32)],
                schema.DivOptionsT(fusedActivationFunction=act), ver=2)


def squared_difference(name, mode, shape_a, shape_b):
    rng = rng_for(name)
    opts = schema.SquaredDifferenceOptionsT()
    if mode == "int32":
        i32_ = Spec("int32")
        a = rng.integers(-1000, 1000, size=shape_a, dtype=np.int32)
        b = rng.integers(-1000, 1000, size=shape_b, dtype=np.int32)
        binary_case(name, Op.SQUARED_DIFFERENCE, [i32_, i32_], i32_, [a, b], opts)
        return
    a = uniform(rng, shape_a, -1.0, 3.0)
    b = uniform(rng, shape_b, -2.0, 1.5)
    if mode == F32:
        binary_case(name, Op.SQUARED_DIFFERENCE, [FLOAT, FLOAT], FLOAT, [a, b], opts)
        return
    sa, sb = range_spec(mode, a), range_spec(mode, b)
    sy = range_spec(mode, np.square(a - b))
    binary_case(name, Op.SQUARED_DIFFERENCE, [sa, sb], sy, [sa.quantize(a), sb.quantize(b)],
                opts, ver=2)


def binary_cases():
    div_f32("div_broadcast_f32", [2, 3, 4], [4])
    div_f32("div_by_zero_f32", [3, 5], [3, 5], zeros=True)
    div_f32("div_relu6_f32", [2, 1, 5], [3, 1], act=Act.RELU6)
    div_int32("div_int32", [2, 6], [6])
    div_int32("div_relu_int32", [3, 4], [3, 4], act=Act.RELU)
    squared_difference("squared_difference_broadcast_f32", F32, [2, 3, 4], [3, 1])
    squared_difference("squared_difference_int32", "int32", [5], [5])
    squared_difference("squared_difference_broadcast_int8", I8, [1, 4, 4, 3], [3])
    squared_difference("squared_difference_int8", I8, [2, 8], [2, 8])


def checked_case(name, op, specs, out_specs, values, out_shapes, options, expected, ver=1):
    """A one-operator case whose LiteRT outputs must equal `expected` (NumPy),
    when it is not None."""
    b = ModelBuilder()
    ins = [add_act(b, f"input_{i}", s, list(v.shape)) for i, (s, v) in
           enumerate(zip(specs, values))]
    outs = [add_act(b, f"output_{i}", s, shp) for i, (s, shp) in
            enumerate(zip(out_specs, out_shapes))]
    b.add_operator(op, ins, outs, options, version=ver)
    model = b.build(ins, outs)
    if expected is not None:
        got = run(model, list(values))
        for g, w in zip(got, expected, strict=True):
            if g.shape != w.shape or not np.array_equal(g, w):
                raise AssertionError(f"{name}: LiteRT and NumPy disagree")
    save_op_case(name, model, list(values), tolerance=0)


COMPARISONS = {
    Op.EQUAL: ("equal", np.equal, schema.EqualOptionsT),
    Op.NOT_EQUAL: ("not_equal", np.not_equal, schema.NotEqualOptionsT),
    Op.LESS: ("less", np.less, schema.LessOptionsT),
    Op.LESS_EQUAL: ("less_equal", np.less_equal, schema.LessEqualOptionsT),
    Op.GREATER: ("greater", np.greater, schema.GreaterOptionsT),
    Op.GREATER_EQUAL: ("greater_equal", np.greater_equal, schema.GreaterEqualOptionsT),
}


def levels(rng, shape, dtype, step=0.5):
    """Values on a few levels, so that ties are frequent."""
    return (rng.integers(-3, 4, size=shape) * step).astype(dtype)


def comparison(name, op, t, shape_a, shape_b, specs=None):
    """A comparison. Quantized inputs (`specs`) hold the same real levels at
    different scales; their results are TFLite's rescaled comparison, which
    LiteRT computes (not checked against NumPy)."""
    rng = rng_for(name)
    fn, options = COMPARISONS[op][1], COMPARISONS[op][2]()
    out_shape = list(np.broadcast_shapes(tuple(shape_a), tuple(shape_b)))
    if specs is not None:
        a = specs[0].quantize(levels(rng, shape_a, np.float32, 0.3))
        b = specs[1].quantize(levels(rng, shape_b, np.float32, 0.3))
        checked_case(name, op, specs, [Spec("bool")], [a, b], [out_shape], options, None,
                     ver=2)
        return
    if t == "bool":
        a = rng.integers(0, 2, size=shape_a).astype(np.bool_)
        b = rng.integers(0, 2, size=shape_b).astype(np.bool_)
    else:
        a, b = levels(rng, shape_a, t), levels(rng, shape_b, t)
    spec = Spec(np.dtype(t).name)
    checked_case(name, op, [spec, spec], [Spec("bool")], [a, b], [out_shape], options,
                 [fn(a, b)])


def select_v2(name, t, shape_c, shape_x, shape_y):
    rng = rng_for(name)
    spec = LAYOUT_SPECS[t]
    c = rng.integers(0, 2, size=shape_c).astype(np.bool_)
    x, y = move_data(rng, spec, shape_x), move_data(rng, spec, shape_y)
    out_shape = list(np.broadcast_shapes(tuple(shape_c), tuple(shape_x), tuple(shape_y)))
    checked_case(name, Op.SELECT_V2, [Spec("bool"), spec, spec], [spec], [c, x, y],
                 [out_shape], schema.SelectV2OptionsT(), [np.where(c, x, y)])


def cast(name, x, to, expected=True):
    """CAST of `x` to dtype `to`; checked against NumPy's conversion unless
    `expected` is False (float values out of the integer range, which TFLite
    saturates)."""
    to = np.dtype(to)
    options = schema.CastOptionsT()
    options.inDataType = tensor_type(x.dtype)
    options.outDataType = tensor_type(to)
    want = None
    if expected:
        want = [x.astype(to) if x.dtype != np.float32 or to.kind != "i" else np.trunc(x).astype(to)]
    checked_case(name, Op.CAST, [Spec(x.dtype.name)], [Spec(to.name)], [x], [list(x.shape)],
                 options, want)


def logic_cases():
    for op, (opname, _, _) in COMPARISONS.items():
        comparison(f"{opname}_broadcast_f32", op, np.float32, [2, 3, 4], [4])
        comparison(f"{opname}_int8", op, I8, [3, 5], [3, 5],
                   specs=[Spec(I8, 0.05, -3), Spec(I8, 0.1, 10)])
    comparison("equal_int32", Op.EQUAL, np.int32, [4, 3], [4, 1])
    comparison("less_int64", Op.LESS, np.int64, [2, 6], [6])
    comparison("greater_equal_int32", Op.GREATER_EQUAL, np.int32, [3, 1, 2], [4, 1])
    comparison("equal_bool", Op.EQUAL, "bool", [2, 5], [5])
    comparison("not_equal_bool", Op.NOT_EQUAL, "bool", [3, 4], [3, 4])
    comparison("less_broadcast_uint8", Op.LESS, "uint8", [2, 3, 4], [3, 1],
               specs=[Spec("uint8", 0.02, 128), Spec("uint8", 0.07, 100)])
    comparison("greater_broadcast_int8", Op.GREATER, I8, [2, 3, 4], [4],
                specs=[Spec(I8, 0.031, 0), Spec(I8, 0.017, -50)])

    select_v2("select_v2_broadcast_f32", "f32", [2, 1, 4], [3, 1], [1])
    select_v2("select_v2_int8", "int8", [3, 5], [3, 5], [3, 5])
    select_v2("select_v2_scalar_condition_int16", "int16", [], [2, 3], [2, 3])
    select_v2("select_v2_int32", "int32", [4, 1], [1, 3], [4, 3])

    rng = rng_for("cast")
    floats = uniform(rng, [3, 8], -300.0, 300.0)
    floats.flat[:4] = [0.0, -0.0, -1.5, 2.5]
    cast("cast_f32_to_int32", floats, np.int32)
    cast("cast_f32_to_int8_saturated", floats, np.int8, expected=False)
    cast("cast_f32_to_bool", floats, np.bool_)
    cast("cast_f32_to_uint8_saturated", floats, np.uint8, expected=False)
    ints = rng.integers(-2**31, 2**31, size=[20], dtype=np.int64).astype(np.int32)
    cast("cast_int32_to_f32", ints, np.float32)
    cast("cast_int32_to_int8", ints, np.int8)
    cast("cast_int32_to_uint32", ints, np.uint32)
    cast("cast_int32_to_bool", np.array([0, 1, -1, 7, 0], dtype=np.int32), np.bool_)
    cast("cast_int64_to_int32", rng.integers(-2**40, 2**40, size=[9], dtype=np.int64),
         np.int32)
    cast("cast_int8_to_f32", rng.integers(-128, 128, size=[2, 5], dtype=np.int8), np.float32)
    cast("cast_uint8_to_int32", rng.integers(0, 256, size=[7], dtype=np.uint8), np.int32)
    cast("cast_int16_to_int32", rng.integers(-2**15, 2**15, size=[7], dtype=np.int16),
         np.int32)
    cast("cast_uint32_to_f32", rng.integers(0, 2**32, size=[8], dtype=np.uint32),
         np.float32)
    cast("cast_bool_to_f32", rng.integers(0, 2, size=[6]).astype(np.bool_), np.float32)
    cast("cast_bool_to_int32", rng.integers(0, 2, size=[6]).astype(np.bool_), np.int32)


# --------------------------------------------------------------------------
# Transformer operators: BATCH_MATMUL, GELU, L2_NORMALIZATION (float32)
# --------------------------------------------------------------------------


def batch_matmul(name, lhs_shape, rhs_shape, adj_x=False, adj_y=False, const_rhs=False):
    """f32 BATCH_MATMUL of random inputs, the right-hand side a model input or a constant."""
    rng = rng_for(name)
    lhs = uniform(rng, lhs_shape, -2.0, 2.0)
    rhs = uniform(rng, rhs_shape, -2.0, 2.0)
    a = np.swapaxes(lhs, -1, -2) if adj_x else lhs
    b = np.swapaxes(rhs, -1, -2) if adj_y else rhs
    out_shape = list(np.matmul(a, b).shape)
    m = ModelBuilder()
    li = add_act(m, "lhs", FLOAT, lhs_shape)
    if const_rhs:
        ri = m.add_tensor("rhs", np.float32, rhs_shape, data=rhs)
    else:
        ri = add_act(m, "rhs", FLOAT, rhs_shape)
    y = add_act(m, "output", FLOAT, out_shape)
    m.add_operator(Op.BATCH_MATMUL, [li, ri], [y],
                   schema.BatchMatMulOptionsT(adjX=adj_x, adjY=adj_y), version=1)
    inputs = [li] if const_rhs else [li, ri]
    save_op_case(name, m.build(inputs, [y]), [lhs] if const_rhs else [lhs, rhs], tolerance=0)


def gelu_values(rng, shape):
    """Values of every magnitude: around zero, in the transition (|x| < 12), large, tiny and
    subnormal, signed zeros and infinities."""
    size = int(np.prod(shape))
    x = np.concatenate([
        uniform(rng, [size], -12.0, 12.0),
        uniform(rng, [size], -1.5, 1.5),
        (rng.choice([-1, 1], size=size) * 10.0 ** rng.uniform(-40, 30, size)).astype(np.float32),
    ])
    rng.shuffle(x)
    x = x[:size]
    special = [0.0, -0.0, 1.0, -1.0, 1e-30, -1e-42, 100.0, -100.0, 5.0, -5.0, 11.5, -11.5,
               np.inf, -np.inf]
    x[:min(size, len(special))] = special[:size]
    return x.reshape(shape).astype(np.float32)


def gelu(name, shape, approximate, special=True):
    rng = rng_for(name)
    x = gelu_values(rng, shape) if special else uniform(rng, shape, -4.0, 4.0)
    b = ModelBuilder()
    xi = add_act(b, "input", FLOAT, shape)
    y = add_act(b, "output", FLOAT, shape)
    b.add_operator(Op.GELU, [xi], [y], schema.GeluOptionsT(approximate=approximate), version=1)
    save_op_case(name, b.build([xi], [y]), [x], tolerance=0)


def gelu_exact_scalar_tail(name):
    """Exact GELU on inputs for which Eigen's packet `erfc` (the first four) and its scalar
    `erfc` (the last three, after the last packet of four) round differently: the kernel must
    follow the same split."""
    bits = [0xC0C9EB83, 0xC0E19997, 0xC1087AE0, 0xC1261479, 0xC0C9EB83, 0xC0E19997, 0xC1087AE0]
    x = np.array(bits, dtype=np.uint32).view(np.float32)
    b = ModelBuilder()
    xi = add_act(b, "input", FLOAT, [7])
    y = add_act(b, "output", FLOAT, [7])
    b.add_operator(Op.GELU, [xi], [y], schema.GeluOptionsT(approximate=False), version=1)
    save_op_case(name, b.build([xi], [y]), [x], tolerance=0)


def l2_normalization(name, shape, zero_rows=(), tiny_rows=()):
    """f32 L2_NORMALIZATION along the last axis; `zero_rows` are all zero (divided by the
    epsilon) and `tiny_rows` have a norm below the epsilon."""
    rng = rng_for(name)
    x = uniform(rng, shape, -3.0, 3.0).reshape(-1, shape[-1])
    for r in zero_rows:
        x[r] = 0.0
    for r in tiny_rows:
        x[r] *= np.float32(1e-7)
    x = x.reshape(shape)
    b = ModelBuilder()
    xi = add_act(b, "input", FLOAT, shape)
    y = add_act(b, "output", FLOAT, shape)
    b.add_operator(Op.L2_NORMALIZATION, [xi], [y],
                   schema.L2NormOptionsT(fusedActivationFunction=Act.NONE), version=1)
    save_op_case(name, b.build([xi], [y]), [x], tolerance=0)


def transformer_cases():
    # BATCH_MATMUL: ranks 2 to 5, broadcast batch dimensions, adjoints, constant right-hand
    # sides (TFLite merges the batch of the left-hand side into its rows when the right-hand
    # side has a batch of one and adj_x is off).
    batch_matmul("batch_matmul_rank2_f32", [3, 5], [5, 4])
    batch_matmul("batch_matmul_rank3_f32", [2, 3, 5], [2, 5, 4])
    batch_matmul("batch_matmul_rank4_broadcast_f32", [2, 1, 3, 6], [1, 4, 6, 5])
    batch_matmul("batch_matmul_rank5_broadcast_f32", [2, 1, 2, 3, 4], [1, 3, 1, 4, 2])
    batch_matmul("batch_matmul_rank3_by_rank2_f32", [4, 3, 5], [5, 2])
    batch_matmul("batch_matmul_rank2_by_rank4_f32", [3, 5], [2, 3, 5, 4])
    batch_matmul("batch_matmul_lhs_broadcast_f32", [1, 3, 4], [3, 4, 2])
    batch_matmul("batch_matmul_adj_x_f32", [2, 5, 3], [2, 5, 4], adj_x=True)
    batch_matmul("batch_matmul_adj_y_f32", [2, 3, 5], [2, 4, 5], adj_y=True)
    batch_matmul("batch_matmul_adj_x_adj_y_broadcast_f32", [3, 1, 6, 4], [1, 2, 7, 6],
                 adj_x=True, adj_y=True)
    batch_matmul("batch_matmul_adj_x_rhs_batch1_f32", [2, 4, 3], [1, 4, 5], adj_x=True)
    batch_matmul("batch_matmul_deep_f32", [1, 8, 96], [1, 96, 16])
    # Depths past a multiple of eight: LiteRT's AArch64 build rounds the products of the first
    # multiple of eight terms and fuses the multiply-add of the others.
    batch_matmul("batch_matmul_depth13_f32", [2, 3, 13], [2, 13, 5])
    batch_matmul("batch_matmul_depth21_adj_x_adj_y_f32", [2, 21, 3], [4, 21], adj_x=True,
                 adj_y=True)
    batch_matmul("batch_matmul_const_rhs_f32", [2, 4, 6], [6, 7], const_rhs=True)
    batch_matmul("batch_matmul_const_rhs_batch1_f32", [2, 3, 4, 6], [1, 6, 7], const_rhs=True)
    # adj_y with eight columns and more: the kernel sums eight outputs side by side, then the
    # remaining ones one at a time.
    batch_matmul("batch_matmul_adj_y_wide_f32", [2, 3, 21], [2, 11, 21], adj_y=True)
    batch_matmul("batch_matmul_adj_x_adj_y_wide_f32", [9, 4], [16, 9], adj_x=True, adj_y=True)
    batch_matmul("batch_matmul_const_rhs_adj_y_f32", [5, 8], [3, 8], adj_y=True,
                 const_rhs=True)
    batch_matmul("batch_matmul_const_rhs_batched_f32", [3, 2, 5], [3, 5, 4], const_rhs=True)

    # GELU: both variants, every magnitude, lengths with and without a tail after the last
    # group of four (Eigen computes the tail with scalar code).
    for approximate, variant in ((True, "approximate"), (False, "exact")):
        gelu(f"gelu_{variant}_f32", [4, 64], approximate)
        gelu(f"gelu_{variant}_tail_f32", [3, 5, 7], approximate)
        gelu(f"gelu_{variant}_4d_f32", [1, 2, 3, 7], approximate)
        gelu(f"gelu_{variant}_short_f32", [3], approximate)
        gelu(f"gelu_{variant}_moderate_f32", [2, 30], approximate, special=False)
    gelu_exact_scalar_tail("gelu_exact_scalar_tail_f32")

    # L2_NORMALIZATION: ranks 1 to 4, all-zero vectors, norms below the epsilon, and vectors
    # past a multiple of eight (see BATCH_MATMUL).
    l2_normalization("l2_normalization_1d_f32", [16])
    l2_normalization("l2_normalization_2d_f32", [4, 10], zero_rows=[1], tiny_rows=[3])
    l2_normalization("l2_normalization_3d_f32", [2, 3, 8], zero_rows=[4])
    l2_normalization("l2_normalization_4d_f32", [1, 2, 3, 5], tiny_rows=[0])
    l2_normalization("l2_normalization_zero_1d_f32", [7], zero_rows=[0])
    l2_normalization("l2_normalization_long_f32", [3, 4, 29])


# --------------------------------------------------------------------------
# Hybrid FULLY_CONNECTED: float32 activations, int8 weights
# --------------------------------------------------------------------------
#
# LiteRT quantizes each input row to int8 on the fly, accumulates the products in int32 and
# computes `output += float(dot) * scale`. A NEON build (AArch64) can fuse that multiply and add,
# an x86 build cannot, so a result could differ in its last bit between the two. The cases below
# avoid that: every scaling factor and weight scale is a power of two, so the product is exact
# and fusing it changes nothing. No value is near a rounding tie, where the NEON quantization
# (round, then add the zero point) could differ from the portable one. The data is therefore the
# same on every architecture (issue #27).


def hybrid_weights(rng, units, depth, per_channel):
    """Int8 weights and their float32 scales, all powers of two (per channel along axis 0).

    The weights are in [-127, 127]. With a weight of -128, LiteRT's x86 SIMD dot product
    (`_mm_sign_epi8(weight, input)`) wraps its negation, so the product has the wrong sign;
    nanoglia follows the portable C code. The clip can go when LiteRT no longer negates the
    weight: https://github.com/google-ai-edge/LiteRT/pull/8426 (not merged) does that.
    """
    w = weights(rng, (units, depth), depth, 0)
    absmax = np.abs(w).max(axis=1) if per_channel else np.array([np.abs(w).max()])
    scale = (2.0 ** np.ceil(np.log2(absmax / 127.0))).astype(np.float32)
    q = np.clip(np.round(w / scale.reshape(-1, 1)), -127, 127).astype(np.int8)
    return q, scale


def hybrid_inputs(rng, batches, depth, asymmetric, zero_rows=()):
    """Float inputs whose rows quantize with a power-of-two scaling factor.

    Symmetric: the largest magnitude of a row is `127 * 2**e`. Asymmetric: the row spans
    `[-c * 2**e, (255 - c) * 2**e]`, with the two ends present. Every value is `(k + f) * 2**e`
    with an integer `k` and `|f| <= 0.45`, so that no value is near a rounding tie.
    """
    rows = []
    for b in range(batches):
        e = int(rng.integers(-5, 1))
        step = 2.0**e
        c = int(rng.integers(0, 256)) if asymmetric else 127
        lowest, highest = -c, (255 - c if asymmetric else 127)
        k = rng.integers(lowest + 1, highest, size=depth)
        f = rng.uniform(-0.45, 0.45, size=depth)
        x = ((k + f) * step).astype(np.float32)
        ends = rng.permutation(depth)[:2]
        if asymmetric:
            x[ends[0]], x[ends[1]] = lowest * step, highest * step
        else:
            x[ends[0]] = (highest if rng.integers(0, 2) else lowest) * step
        rows.append(np.zeros(depth, np.float32) if b in zero_rows else x)
    return np.stack(rows)


def round_half_away(t):
    """C's `round`: halves go away from zero (NumPy's `round` goes to even)."""
    whole = np.trunc(t)
    return np.where(np.abs(t - whole) >= 0.5, whole + np.sign(t), whole)


def check_no_tie(t):
    """No quantized value is near a rounding tie, where LiteRT's NEON build (round, then add the
    zero point) and its portable code could round differently."""
    if np.any(np.abs(np.abs(t - np.trunc(t)) - 0.5) < 1e-3):
        raise AssertionError("a value is near a rounding tie")


def hybrid_reference(x, q, weight_scale, bias, asymmetric, low, high):
    """NumPy model of LiteRT's `EvalHybridDense`, in the same float32 operations."""
    out = np.zeros((x.shape[0], q.shape[0]), np.float32)
    base = np.zeros(q.shape[0], np.float32) if bias is None else bias
    if not x.any():
        return np.clip(np.broadcast_to(base, out.shape), low, high).astype(np.float32)
    for b, row in enumerate(x):
        if asymmetric:
            lo, hi = float(min(0.0, row.min())), float(max(0.0, row.max()))
            if lo == hi:
                factor, offset, qrow = np.float32(1), 0, np.zeros(row.size, np.int64)
            else:
                scale = (hi - lo) / 255.0
                zp = (-128 - lo / scale if 128 + abs(lo / scale) < 127 + abs(hi / scale)
                      else 127 - hi / scale)
                offset = -128 if zp <= -128 else 127 if zp >= 127 else int(round_half_away(zp))
                factor = np.float32(scale)
                inverse = np.float32(1) / factor
                check_no_tie(row * inverse)
                t = np.float32(offset) + row * inverse
                qrow = np.clip(round_half_away(t), -128, 127)
        else:
            largest = max(abs(row.min()), abs(row.max()))
            if largest == 0:
                factor, offset, qrow = np.float32(1), 0, np.zeros(row.size, np.int64)
            else:
                factor = np.float32(largest / np.float32(127))
                t = row * (np.float32(127) / largest)
                check_no_tie(t)
                qrow = np.clip(round_half_away(t), -127, 127)
                offset = 0
        qrow = qrow.astype(np.int64)
        dot = q.astype(np.int64) @ qrow - q.astype(np.int64).sum(axis=1) * offset
        scale = (factor * weight_scale).astype(np.float32)
        out[b] = base + dot.astype(np.float32) * scale
    return np.clip(out, low, high).astype(np.float32)


def fully_connected_hybrid(name, in_shape, units, *, per_channel=True, use_bias=True,
                           asymmetric=False, keep_num_dims=False, act=Act.NONE,
                           in_features=None, zero_rows=()):
    """FULLY_CONNECTED with float32 input and output and int8 weights."""
    rng = rng_for(name)
    in_features = in_features or in_shape[-1]
    batches = int(np.prod(in_shape)) // in_features
    q, scale = hybrid_weights(rng, units, in_features, per_channel)
    bias = rng.normal(0.0, 0.2, size=units).astype(np.float32) if use_bias else None
    x = hybrid_inputs(rng, batches, in_features, asymmetric, zero_rows).reshape(in_shape)
    out_shape = list(in_shape[:-1]) + [units] if keep_num_dims else [batches, units]
    bounds = {Act.NONE: (-np.inf, np.inf), Act.RELU: (0.0, np.inf), Act.RELU6: (0.0, 6.0),
              Act.RELU_N1_TO_1: (-1.0, 1.0)}[act]

    b = ModelBuilder()
    xi = add_act(b, "input", FLOAT, in_shape)
    wi = b.add_tensor("weights", np.int8, q.shape, data=q, scale=scale,
                      zero_point=[0] * scale.size)
    bi = -1 if bias is None else b.add_tensor("bias", np.float32, bias.shape, data=bias)
    y = add_act(b, "output", FLOAT, out_shape)
    opts = schema.FullyConnectedOptionsT(fusedActivationFunction=act, keepNumDims=keep_num_dims,
                                         asymmetricQuantizeInputs=asymmetric)
    # The operator version the TensorFlow Lite converter writes for these options.
    op_version = 6 if bias is None else 5 if keep_num_dims else 9 if asymmetric else 3
    b.add_operator(Op.FULLY_CONNECTED, [xi, wi, bi], [y], opts, version=op_version)
    model = b.build([xi], [y])

    expected = hybrid_reference(x.reshape(batches, in_features), q, scale, bias, asymmetric,
                                *bounds).reshape(out_shape)
    got = run(model, [x])[0]
    if not np.array_equal(got.view(np.uint32), expected.view(np.uint32)):
        raise AssertionError(f"{name}: LiteRT differs from the NumPy model")
    save_op_case(name, model, [x], tolerance=0)


def hybrid_cases():
    for asymmetric, s in ((False, ""), (True, "_asymmetric")):
        fully_connected_hybrid("fully_connected_hybrid_per_channel" + s, [2, 16], 8,
                               asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_per_tensor" + s, [2, 16], 8,
                               per_channel=False, asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_no_bias" + s, [2, 16], 8,
                               use_bias=False, asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_keep_num_dims" + s, [1, 3, 16], 8,
                               keep_num_dims=True, asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_4d_input" + s, [1, 2, 2, 8], 10,
                               in_features=32, asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_relu" + s, [3, 12], 6, act=Act.RELU,
                               asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_relu6" + s, [3, 12], 6, act=Act.RELU6,
                               asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_relu_n1_to_1" + s, [3, 12], 6,
                               act=Act.RELU_N1_TO_1, asymmetric=asymmetric)
        # One row, as in a language model that decodes one token at a time, and a deep one.
        fully_connected_hybrid("fully_connected_hybrid_single_row" + s, [1, 64], 172,
                               keep_num_dims=True, use_bias=False, asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_deep" + s, [5, 509], 33,
                               asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_per_tensor_batches" + s, [9, 40], 7,
                               per_channel=False, asymmetric=asymmetric)
        # A zero row quantizes with a scaling factor of 1; a zero input skips the products.
        fully_connected_hybrid("fully_connected_hybrid_zero_row" + s, [3, 16], 8,
                               zero_rows=[1], asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_zero_input" + s, [2, 16], 8,
                               zero_rows=[0, 1], asymmetric=asymmetric)
        fully_connected_hybrid("fully_connected_hybrid_zero_input_relu" + s, [2, 16], 8,
                               zero_rows=[0, 1], act=Act.RELU, asymmetric=asymmetric)


# --------------------------------------------------------------------------
# EMBEDDING_LOOKUP: row copies and the hybrid (dequantizing) lookup
# --------------------------------------------------------------------------
#
# Out-of-range indices make LiteRT's Invoke fail, so no golden case has one: the unit tests of
# `nanoglia-kernels` check them. LiteRT reads the int8 and uint8 tables of the hybrid lookup
# through `int8_t` pointers, so the uint8 cases hold values above 127 that come out negative.


def embedding_lookup(name, table, indices, *, scale=None, per_row=False, hybrid=False,
                     version=1):
    """EMBEDDING_LOOKUP of `table`, quantized with `scale` (one per row if `per_row`).

    Without `hybrid`, the output has the type and the quantization of the table (a row copy).
    """
    quantized = scale is not None
    scales = np.atleast_1d(np.asarray(scale, np.float32)) if quantized else None
    zero_point = 0 if hybrid else (-7 if quantized else None)
    b = ModelBuilder()
    li = b.add_tensor("lookup", np.int32, indices.shape)
    vi = b.add_tensor("value", table.dtype, table.shape, data=table, scale=scales,
                      zero_point=zero_point)
    out_shape = [indices.size, *table.shape[1:]]
    if hybrid:
        yi = b.add_tensor("output", np.float32, out_shape)
    else:
        yi = b.add_tensor("output", table.dtype, out_shape, scale=scales, zero_point=zero_point)
    b.add_operator(Op.EMBEDDING_LOOKUP, [li, vi], [yi], version=version)
    model = b.build([li], [yi])

    if hybrid:
        # `value * scaling_factor` in float32, the value read as `int8_t`.
        factors = scales[indices] if per_row else scales[0]
        if per_row:
            factors = factors.reshape(-1, *[1] * (table.ndim - 1))
        expected = table.view(np.int8)[indices].astype(np.float32) * factors
        expected = expected.astype(np.float32)
    else:
        expected = table[indices]
    got = run(model, [indices])[0]
    if got.dtype != expected.dtype or not np.array_equal(got.view(np.uint8),
                                                          expected.view(np.uint8)):
        raise AssertionError(f"{name}: LiteRT differs from the NumPy model")
    save_op_case(name, model, [indices], tolerance=0)


def embedding_lookup_cases():
    rng = rng_for("embedding_lookup")
    # Repeated indices, the first and the last row.
    indices = i32([0, 9, 3, 3, 9, 0, 5])
    table = rng.normal(0.0, 1.0, size=(10, 6)).astype(np.float32)
    embedding_lookup("embedding_lookup_f32", table, indices)
    embedding_lookup("embedding_lookup_f32_rank3", table.reshape(10, 2, 3), indices)
    embedding_lookup("embedding_lookup_f32_single_index", table, i32([4]))
    embedding_lookup("embedding_lookup_int32",
                     rng.integers(-100000, 100000, size=(7, 3), dtype=np.int32),
                     i32([6, 0, 6, 2]))
    q = rng.integers(-128, 128, size=(10, 6), dtype=np.int8)
    # A row copy leaves the quantization of the table alone.
    embedding_lookup("embedding_lookup_int8", q, indices, scale=0.0235, version=2)
    embedding_lookup("embedding_lookup_hybrid_int8_per_tensor", q, indices, scale=0.0173,
                     hybrid=True, version=2)
    embedding_lookup("embedding_lookup_hybrid_int8_per_tensor_rank3", q.reshape(10, 2, 3),
                     indices, scale=0.0173, hybrid=True, version=2)
    row_scales = rng.uniform(0.001, 0.05, size=10).astype(np.float32)
    embedding_lookup("embedding_lookup_hybrid_int8_per_row", q, indices, scale=row_scales,
                     per_row=True, hybrid=True, version=3)
    embedding_lookup("embedding_lookup_hybrid_int8_per_row_rank3", q.reshape(10, 2, 3), indices,
                     scale=row_scales, per_row=True, hybrid=True, version=3)
    u = rng.integers(0, 256, size=(10, 6), dtype=np.uint8)
    embedding_lookup("embedding_lookup_hybrid_uint8_per_tensor", u, indices, scale=0.0173,
                     hybrid=True)
    embedding_lookup("embedding_lookup_hybrid_uint8_per_row", u, indices, scale=row_scales,
                     per_row=True, hybrid=True, version=3)


# --------------------------------------------------------------------------
# BROADCAST_TO: the input repeated along its axes of one element
# --------------------------------------------------------------------------
#
# LiteRT's kernel copies bytes, so the type only changes the element size. The reference resolver
# of LiteRT 2.3 registers versions 2 to 4 and refuses version 1. The version does not change the
# kernel: the cases write 2, and 3 for int16 data.


def broadcast_to(name, spec, shape, wanted, shape_type=np.int32):
    """BROADCAST_TO of a model input of `spec` and `shape` to the constant shape `wanted`."""
    ver = 3 if spec.dtype == I16 else 2
    move_case(name, spec, Op.BROADCAST_TO, ver,
              [("data", shape), ("const", np.array(wanted, dtype=shape_type))], [wanted],
              None, lambda x, _: np.broadcast_to(x, wanted))


def broadcast_to_cases():
    S = MOVE_SPECS
    # The repetition of the key and value heads of grouped-query attention.
    broadcast_to("broadcast_to_attention_heads_f32", S["f32"], [1, 4, 1, 8, 8], [1, 4, 2, 8, 8])
    broadcast_to("broadcast_to_attention_heads_int8", S["int8"], [1, 4, 1, 8, 8],
                 [1, 4, 2, 8, 8])
    # The rank grows: the new axes are the outer ones.
    broadcast_to("broadcast_to_rank_increase_f32", S["f32"], [3], [2, 3])
    broadcast_to("broadcast_to_rank_increase_by_three_int8", S["int8"], [2, 3], [4, 2, 2, 3])
    broadcast_to("broadcast_to_several_axes_f32", S["f32"], [2, 1, 3, 1], [2, 4, 3, 5])
    broadcast_to("broadcast_to_last_axis_f32", S["f32"], [3, 4, 1], [3, 4, 6])
    broadcast_to("broadcast_to_first_axis_int8", S["int8"], [1, 5, 4], [3, 5, 4])
    broadcast_to("broadcast_to_6d_f32", S["f32"], [1, 2, 1, 3, 1, 2], [2, 2, 3, 3, 4, 2])
    # Elements of 1, 2, 4 and 8 bytes.
    broadcast_to("broadcast_to_int32", S["int32"], [1, 3, 1], [2, 3, 4])
    broadcast_to("broadcast_to_int16", S["int16"], [2, 1, 2], [2, 3, 2])
    broadcast_to("broadcast_to_uint8", S["uint8"], [1, 4], [3, 4])
    broadcast_to("broadcast_to_int64", Spec("int64"), [2, 1, 2], [2, 2, 2])
    # An int64 shape, a scalar input, and shapes that change nothing.
    broadcast_to("broadcast_to_int64_shape_f32", S["f32"], [2, 1], [2, 5], shape_type=np.int64)
    broadcast_to("broadcast_to_scalar_f32", S["f32"], [], [2, 3])
    broadcast_to("broadcast_to_same_shape_int8", S["int8"], [2, 3, 4], [2, 3, 4])
    broadcast_to("broadcast_to_empty_output_f32", S["f32"], [1, 3], [0, 3])


# --------------------------------------------------------------------------
# DYNAMIC_UPDATE_SLICE: the input with an update written at start indices read at run time
# --------------------------------------------------------------------------
#
# LiteRT's kernel copies bytes, so the type only changes the element size. The start indices are
# a model input, so that LiteRT does not fold them. It clamps each of them to
# [0, input dimension - update dimension].


def dynamic_update_slice_ref(x, u, start):
    """The input `x` with `u` written at the start indices `start`, clamped as LiteRT does."""
    room = np.array(x.shape) - np.array(u.shape)
    first = np.clip(np.asarray(start, dtype=np.int64), 0, room)
    out = x.copy()
    out[tuple(slice(int(f), int(f) + d) for f, d in zip(first, u.shape))] = u
    return out


def dynamic_update_slice(name, spec, shape, update_shape, start, index_type=np.int32):
    """DYNAMIC_UPDATE_SLICE of a model input of `shape` by a model input of `update_shape`."""
    move_case(name, spec, Op.DYNAMIC_UPDATE_SLICE, 1,
              [("data", shape), ("data", update_shape),
               ("input", np.array(start, dtype=index_type))], [shape], None,
              dynamic_update_slice_ref)


def dynamic_update_slice_cases():
    S = MOVE_SPECS
    # The update of the key and value cache of a decoding step: one position of the cache.
    dynamic_update_slice("dynamic_update_slice_kv_cache_f32", S["f32"], [1, 128, 4, 8],
                         [1, 1, 4, 8], [0, 37, 0, 0])
    dynamic_update_slice("dynamic_update_slice_kv_cache_last_position_int8", S["int8"],
                         [1, 128, 4, 8], [1, 1, 4, 8], [0, 127, 0, 0])
    dynamic_update_slice("dynamic_update_slice_first_position_f32", S["f32"], [1, 16, 2, 4],
                         [1, 1, 2, 4], [0, 0, 0, 0])
    # A block in the middle, and a block that ends at the last row and column.
    dynamic_update_slice("dynamic_update_slice_middle_f32", S["f32"], [3, 4, 5], [2, 2, 3],
                         [1, 1, 2])
    dynamic_update_slice("dynamic_update_slice_at_the_end_int8", S["int8"], [4, 6], [2, 3],
                         [2, 3])
    # Start indices below zero or past the last position clamp, with the two index types.
    dynamic_update_slice("dynamic_update_slice_clamped_f32", S["f32"], [2, 6, 5], [1, 3, 2],
                         [-4, 100, 9])
    dynamic_update_slice("dynamic_update_slice_clamped_int64_indices_int16", S["int16"], [4, 5],
                         [2, 3], [-(2**40), 2**40], index_type=np.int64)
    dynamic_update_slice("dynamic_update_slice_clamped_int32_extremes_uint8", S["uint8"], [5, 4],
                         [3, 2], [np.iinfo(np.int32).min, np.iinfo(np.int32).max])
    # The update is as large as the input: it replaces it.
    dynamic_update_slice("dynamic_update_slice_whole_input_int32", S["int32"], [2, 3], [2, 3],
                         [1, 1])
    # Elements of 1, 2, 4 and 8 bytes, rank 1 and rank 6.
    dynamic_update_slice("dynamic_update_slice_rank1_int32", S["int32"], [9], [4], [3])
    dynamic_update_slice("dynamic_update_slice_6d_int16", S["int16"], [1, 2, 3, 2, 2, 3],
                         [1, 1, 2, 1, 2, 3], [0, 1, 1, 1, 0, 0])
    dynamic_update_slice("dynamic_update_slice_int64", Spec("int64"), [3, 4], [1, 2], [2, 1])


# The epsilon of the `odml.rms_norm` case: the constant of its decomposition and the attribute
# of its composite operators.
RMS_NORM_EPSILON = 1e-6


def rms_norm_decomposition(b: ModelBuilder, shape) -> int:
    """Add the decomposition of an `odml.rms_norm` composite, `x * RSQRT(MEAN(x * x) + eps)
    * w` over the last axis of `shape`, as a subgraph of `b`, and return its index."""
    index = b.add_subgraph("rms_norm")
    rows = list(shape[:-1]) + [1]
    x = add_act(b, "x", FLOAT, shape)
    w = add_act(b, "w", FLOAT, shape[-1:])
    axis = b.add_tensor("axis", np.int32, [1], data=np.array([len(shape) - 1], np.int32))
    eps = b.add_tensor("eps", np.float32, [1], data=np.array([RMS_NORM_EPSILON], np.float32))
    names = ("square", "mean", "mean_eps", "rsqrt", "normalized", "y")
    square, mean_, mean_eps, rsqrt, normalized, y = (
        add_act(b, name, FLOAT, rows if name in ("mean", "mean_eps", "rsqrt") else shape)
        for name in names
    )
    b.add_operator(Op.MUL, [x, x], [square], schema.MulOptionsT())
    b.add_operator(Op.MEAN, [square, axis], [mean_], schema.ReducerOptionsT(keepDims=True))
    b.add_operator(Op.ADD, [mean_, eps], [mean_eps], schema.AddOptionsT())
    b.add_operator(Op.RSQRT, [mean_eps], [rsqrt])
    b.add_operator(Op.MUL, [x, rsqrt], [normalized], schema.MulOptionsT())
    b.add_operator(Op.MUL, [normalized, w], [y], schema.MulOptionsT())
    b.set_io([x, w], [y])
    return index


def composite_cases():
    """`STABLEHLO_COMPOSITE` operators, which LiteRT runs by running their decomposition
    subgraph: two calls of one `odml.rms_norm`, its weight a constant of subgraph `main`."""
    name = "composite_rms_norm_f32"
    shape = [1, 3, 8]
    rng = rng_for(name)
    b = ModelBuilder()
    x = add_act(b, "input", FLOAT, shape)
    w = b.add_tensor("weight", np.float32, shape[-1:], data=uniform(rng, shape[-1:], 0.5, 1.5))
    h = add_act(b, "hidden", FLOAT, shape)
    y = add_act(b, "output", FLOAT, shape)
    # The decomposition is the subgraph after `main`.
    options = composite_options("odml.rms_norm", 1, {"epsilon": RMS_NORM_EPSILON})
    b.add_operator(Op.STABLEHLO_COMPOSITE, [x, w], [h], options_2=options)
    b.add_operator(Op.STABLEHLO_COMPOSITE, [h, w], [y], options_2=options)
    assert rms_norm_decomposition(b, shape) == 1
    # Bit for bit: nanoglia runs the same float32 kernels in the same order.
    save_op_case(name, b.build([x], [y]), [uniform(rng, shape, -2.0, 2.0)], tolerance=0)


def sdpa_decomposition(b: ModelBuilder, q_len, heads, kv_heads, kv_len, head_size, batch=1,
                       mask_shape=None, key_scale_after_transpose=False,
                       other_constants=False) -> int:
    """Add the decomposition of an `odml.scaled_dot_product_attention` composite as a subgraph
    of `b`, and return its index.

    `batch` and `mask_shape` (by default `[1, 1, q_len, kv_len]`) give shapes that litert-torch
    does not write for a language model: several batches multiply the first axis of every
    shape, and a mask of another rank changes the shape of the masked scores, as `ADD`
    broadcasts them. `key_scale_after_transpose` moves the `MUL` of the key after its
    `TRANSPOSE` `[0, 1, 3, 2]`: a decomposition that computes the same values in another
    dataflow than the one litert-torch writes. `other_constants` writes the shape of
    `BROADCAST_TO` as int64 and `sqrt(scale)` with the shape `[1]`, two forms that the
    operators accept and that litert-torch does not write.

    The inputs are the query `[1, q_len, heads, head_size]`, the key and the value `[1,
    kv_len, kv_heads, head_size]` and the mask `[1, 1, q_len, kv_len]`; the output has the
    shape of the query. The key and the value repeat each head `heads // kv_heads` times
    (grouped-query attention); a query of `heads` heads attends the key and the value over
    `kv_len` positions.

    The operators, their order, their operands, their options, the role of their constants and
    the order of their tensors are those of two decompositions that litert-torch 0.10.0 wrote
    (the version that `tools/llm-export` pins). The shapes come from the arguments of this
    function, not from the exports:

    - Decode (query length 1): 19 operators, the decomposition of subgraph 2 of
      `testdata/language-model/model.tflite` (read with `nanoglia check --states auto` and the
      flatbuffer schema). The key and value get a TRANSPOSE `[0, 2, 1, 3]`, a RESHAPE to `[1,
      kv_heads, 1, kv_len, head_size]` and a BROADCAST_TO to `[1, kv_heads, groups, kv_len,
      head_size]`; q and k are multiplied by the scalar constant `sqrt(scale)` (tensor first,
      constant second); k gets a TRANSPOSE `[0, 1, 3, 2]`; q, k and v are reshaped to three
      dimensions for BATCH_MATMUL; the scores `[heads, q_len, kv_len]` plus the mask make four
      dimensions; SOFTMAX; BATCH_MATMUL; RESHAPE. With one query the converter writes no TRANSPOSE
      of the query and none of the output.
    - Prefill (query length 5, 4 heads, 2 key/value heads, head size 8, key length 32, the
      configuration of `testdata/language-model` plus `prefill_seq_len=[5]`): 21 operators, read
      from an export on x86_64 Linux that is not committed. Two operators are added to the 19
      above. The query gets a MUL by `sqrt(scale)` and then a TRANSPOSE `[0, 2, 1, 3]` to `[1,
      heads, q_len, head_size]` (the MUL comes first), before the MUL of the key. The RESHAPE
      that ends the decode decomposition gives `[1, heads, q_len, head_size]` and is followed by
      a TRANSPOSE `[0, 2, 1, 3]` of the output.

    Constants are shared as in the exports: one permutation `[0, 2, 1, 3]` for the key and the
    value, and also for the query and the output in prefill, one shape for the key and the value, and one scalar for
    the two MUL operators. Each call of the composite in a converted model has a subgraph of its
    own; `sdpa_case` with `calls=2` shares one subgraph between two calls instead, which is a
    valid graph that covers the sharing of a subgraph.
    """
    index = b.add_subgraph("odml.scaled_dot_product_attention.impl")
    groups = heads // kv_heads
    prefill = q_len > 1
    n = batch
    bh = batch * heads
    mask_shape = mask_shape or [1, 1, q_len, kv_len]
    q = add_act(b, "q", FLOAT, [n, q_len, heads, head_size])
    k = add_act(b, "k", FLOAT, [n, kv_len, kv_heads, head_size])
    v = add_act(b, "v", FLOAT, [n, kv_len, kv_heads, head_size])
    mask = add_act(b, "mask", FLOAT, mask_shape)

    def constant(name, values):
        return b.add_tensor(name, np.int32, [len(values)], data=np.array(values, np.int32))

    # The constants are created in the order of the two exports. The prefill export has the
    # permutation first; the decode export has it after the shapes.
    heads_first = constant("perm_heads_first", [0, 2, 1, 3]) if prefill else None
    # sqrt(scale) in float32: the value of the constant in the model of `testdata/language-model`
    # (bytes `f0 37 18 3f` for head size 8). For another head size it is computed here as the
    # float32 square root of the float32 scale.
    root_scale = np.float32(np.sqrt(sdpa_scale(head_size)))
    scale_shape = [1] if other_constants else []
    scale = b.add_tensor("sqrt_scale", np.float32, scale_shape,
                         data=np.full(scale_shape, root_scale, np.float32))
    context_shape = constant(
        "context_shape", [n, heads, q_len, head_size] if prefill else [n, q_len, heads, head_size])
    v_batch_shape = constant("v_batch_shape", [bh, kv_len, head_size])
    scores_shape = constant("scores_shape", [bh, q_len, kv_len])
    k_batch_shape = constant("k_batch_shape", [bh, head_size, kv_len])
    q_batch_shape = constant("q_batch_shape", [bh, q_len, head_size])
    swap_axes = constant("perm_swap_axes", [0, 1, 3, 2])
    wide_shape = constant("wide_shape", [n, heads, kv_len, head_size])
    grouped_shape = constant("grouped_shape", [n, kv_heads, 1, kv_len, head_size])
    if not prefill:
        heads_first = constant("perm_heads_first", [0, 2, 1, 3])
    repeated = [n, kv_heads, groups, kv_len, head_size]
    if other_constants:
        repeated_shape = b.add_tensor("repeated_shape", np.int64, [len(repeated)],
                                      data=np.array(repeated, np.int64))
    else:
        repeated_shape = constant("repeated_shape", repeated)

    def act(name, shape):
        return add_act(b, name, FLOAT, shape)

    query_shape = [n, q_len, heads, head_size]
    k_heads_first = act("k_heads_first", [n, kv_heads, kv_len, head_size])
    v_heads_first = act("v_heads_first", [n, kv_heads, kv_len, head_size])
    k_grouped = act("k_grouped", [n, kv_heads, 1, kv_len, head_size])
    k_repeated = act("k_repeated", [n, kv_heads, groups, kv_len, head_size])
    k_wide = act("k_wide", [n, heads, kv_len, head_size])
    v_grouped = act("v_grouped", [n, kv_heads, 1, kv_len, head_size])
    v_repeated = act("v_repeated", [n, kv_heads, groups, kv_len, head_size])
    q_scaled = act("q_scaled", query_shape)
    q_heads_first = act("q_heads_first", [n, heads, q_len, head_size]) if prefill else None
    k_scaled = act("k_scaled", [n, heads, head_size, kv_len] if key_scale_after_transpose
                   else [n, heads, kv_len, head_size])
    k_transposed = act("k_transposed", [n, heads, head_size, kv_len])
    q_batch = act("q_batch", [bh, q_len, head_size])
    k_batch = act("k_batch", [bh, head_size, kv_len])
    scores = act("scores", [bh, q_len, kv_len])
    # `ADD` broadcasts the scores and the mask.
    masked_shape = list(np.broadcast_shapes((bh, q_len, kv_len), tuple(mask_shape)))
    masked = act("masked_scores", masked_shape)
    probabilities = act("probabilities", masked_shape)
    probabilities_batch = act("probabilities_batch", [bh, q_len, kv_len])
    v_batch = act("v_batch", [bh, kv_len, head_size])
    context = act("context", [bh, q_len, head_size])
    context_wide = act("context_heads_first", [n, heads, q_len, head_size]) if prefill else None
    out = act("output", query_shape)

    def transpose(x, perm, y):
        b.add_operator(Op.TRANSPOSE, [x, perm], [y])

    def reshape(x, shape, y):
        b.add_operator(Op.RESHAPE, [x, shape], [y])

    def broadcast(x, shape, y):
        b.add_operator(Op.BROADCAST_TO, [x, shape], [y], version=2)

    transpose(k, heads_first, k_heads_first)
    transpose(v, heads_first, v_heads_first)
    reshape(k_heads_first, grouped_shape, k_grouped)
    broadcast(k_grouped, repeated_shape, k_repeated)
    reshape(k_repeated, wide_shape, k_wide)
    reshape(v_heads_first, grouped_shape, v_grouped)
    broadcast(v_grouped, repeated_shape, v_repeated)
    b.add_operator(Op.MUL, [q, scale], [q_scaled], schema.MulOptionsT())
    if prefill:
        transpose(q_scaled, heads_first, q_heads_first)
    q_matrix = q_heads_first if prefill else q_scaled
    if key_scale_after_transpose:
        transpose(k_wide, swap_axes, k_scaled)
        b.add_operator(Op.MUL, [k_scaled, scale], [k_transposed], schema.MulOptionsT())
    else:
        b.add_operator(Op.MUL, [k_wide, scale], [k_scaled], schema.MulOptionsT())
        transpose(k_scaled, swap_axes, k_transposed)
    reshape(q_matrix, q_batch_shape, q_batch)
    reshape(k_transposed, k_batch_shape, k_batch)
    b.add_operator(Op.BATCH_MATMUL, [q_batch, k_batch], [scores], schema.BatchMatMulOptionsT())
    b.add_operator(Op.ADD, [scores, mask], [masked], schema.AddOptionsT())
    b.add_operator(Op.SOFTMAX, [masked], [probabilities], schema.SoftmaxOptionsT(beta=1.0))
    reshape(probabilities, scores_shape, probabilities_batch)
    reshape(v_repeated, v_batch_shape, v_batch)
    b.add_operator(Op.BATCH_MATMUL, [probabilities_batch, v_batch], [context],
                   schema.BatchMatMulOptionsT())
    if prefill:
        reshape(context, context_shape, context_wide)
        transpose(context_wide, heads_first, out)
    else:
        reshape(context, context_shape, out)
    b.set_io([q, k, v, mask], [out])
    return index


def sdpa_scale(head_size) -> np.float32:
    """The `scale` attribute of the composite: `1 / sqrt(head_size)` as a float32."""
    return np.float32(1.0 / math.sqrt(head_size))


def sdpa_mask(q_len, kv_len, visible):
    """An additive mask `[1, 1, q_len, kv_len]`: query `i` sees the first `visible + i` keys
    (bias 0.0, or -0.75 for keys 1 and 6) and not the others (-inf). Key 3 is hidden from every
    query. `visible` is at least 7."""
    mask = np.zeros([1, 1, q_len, kv_len], np.float32)
    for i in range(q_len):
        mask[0, 0, i, visible + i:] = -np.inf
    # A hidden position among the visible ones, and two finite biases.
    mask[0, 0, :, 3] = -np.inf
    mask[0, 0, :, [1, 6]] = -0.75
    return mask


def sdpa_case(name, q_len, heads, kv_heads, kv_len, head_size, mask, calls=1, batch=1,
              nested=False, key_scale_after_transpose=False, other_constants=False):
    """A model of `calls` chained `odml.scaled_dot_product_attention` composites that share
    one decomposition subgraph and one mask. Each call has its own key and value inputs and
    takes the output of the previous call as its query. litert-torch writes one decomposition
    subgraph for each call; with `calls > 1` the case covers the sharing of a subgraph by
    several calls. The composite has `version` 0 and the attribute `scale`, as litert-torch
    writes them. Compared bit for bit: nanoglia runs the same float32 kernels in the same
    order.

    With `nested`, the calls are in the decomposition of one composite `odml.attention_block`
    of subgraph `main`. `batch`, `key_scale_after_transpose` and `other_constants` go to
    `sdpa_decomposition`; the mask has the shape of the array that `mask` returns."""
    rng = rng_for(name)
    mask_value = mask()
    b = ModelBuilder()
    query_shape = [batch, q_len, heads, head_size]
    cache_shape = [batch, kv_len, kv_heads, head_size]

    def chain(q, caches, m, attention):
        """The chained calls, in the subgraph being built; `attention` is the decomposition."""
        options = composite_options("odml.scaled_dot_product_attention", attention,
                                    {"scale": float(sdpa_scale(head_size))}, version=0)
        x = q
        for i, (k, v) in enumerate(caches):
            y = add_act(b, f"attention_{i}" if i < calls - 1 else "output", FLOAT, query_shape)
            b.add_operator(Op.STABLEHLO_COMPOSITE, [x, k, v, m], [y], options_2=options)
            x = y
        return x

    def parameters():
        q = add_act(b, "query", FLOAT, query_shape)
        caches = [(add_act(b, f"key_{i}", FLOAT, cache_shape),
                   add_act(b, f"value_{i}", FLOAT, cache_shape)) for i in range(calls)]
        return q, caches, add_act(b, "mask", FLOAT, list(mask_value.shape))

    q, caches, m = parameters()
    graph_inputs = [q] + [t for kv in caches for t in kv] + [m]
    if nested:
        x = add_act(b, "output", FLOAT, query_shape)
        b.add_operator(Op.STABLEHLO_COMPOSITE, graph_inputs, [x],
                       options_2=composite_options("odml.attention_block", 1, {}))
        assert b.add_subgraph("odml.attention_block.impl") == 1
        block_q, block_caches, block_m = parameters()
        block_out = chain(block_q, block_caches, block_m, 2)
        b.set_io([block_q] + [t for kv in block_caches for t in kv] + [block_m], [block_out])
    else:
        x = chain(q, caches, m, 1)
    attention = sdpa_decomposition(b, q_len, heads, kv_heads, kv_len, head_size, batch,
                                   list(mask_value.shape), key_scale_after_transpose,
                                   other_constants)
    assert attention == (2 if nested else 1)
    inputs = [uniform(rng, query_shape, -2.0, 2.0)]
    for _ in caches:
        inputs += [uniform(rng, cache_shape, -2.0, 2.0) for _ in range(2)]
    inputs.append(mask_value)
    model = b.build(graph_inputs, [x])
    save_op_case(name, model, inputs, tolerance=0)
    return model, inputs


def sdpa_cases():
    """`odml.scaled_dot_product_attention` composites, with the decompositions litert-torch
    0.10.0 writes (see `sdpa_decomposition`): 19 operators for decode, 21 for prefill. Key
    length 11 is not a multiple of 8: the remainder loops of a kernel run."""
    # Decode: one query of 4 heads over a key and a value of 2 heads, two calls that share one
    # decomposition subgraph. The mask hides the positions not yet written and a position
    # before them.
    sdpa_case("composite_sdpa_decode_gqa_f32", 1, 4, 2, 11, 8,
              lambda: sdpa_mask(1, 11, 8), calls=2)
    # Prefill: five queries (a length that is neither the 4 heads nor the 2 key and value heads)
    # and a head size that is not a multiple of 8; the first sees 7 keys, each next one more,
    # and the last sees all 11.
    sdpa_case("composite_sdpa_prefill_f32", 5, 4, 2, 11, 13,
              lambda: sdpa_mask(5, 11, 7))
    # Decode with every key masked. LiteRT clamps -inf to the lowest float32 in ADD, so
    # SOFTMAX sees equal scores: the row is uniform, the output the mean of the values, not NaN.
    model, inputs = sdpa_case("composite_sdpa_all_masked_f32", 1, 4, 2, 11, 8,
                              lambda: np.full([1, 1, 1, 11], -np.inf, np.float32))
    out = run(model, inputs)[0]
    values = inputs[2].mean(axis=1)  # [1, kv_heads, head_size]
    assert np.isfinite(out).all()
    assert np.allclose(out[0, 0], np.repeat(values[0], 2, axis=0), rtol=1e-5, atol=1e-6)
    # Shapes that the export of a language model does not write: two batches with a mask of
    # rank 2, shared by the batches and the heads.
    sdpa_case("composite_sdpa_batched_f32", 3, 4, 2, 11, 8,
              lambda: sdpa_mask(3, 11, 8)[0, 0], batch=2)
    # As many key and value heads as query heads (multi-head attention), several queries.
    sdpa_case("composite_sdpa_multi_head_f32", 5, 4, 4, 11, 8, lambda: sdpa_mask(5, 11, 7))
    # Two attentions in the decomposition of another composite, `odml.attention_block`.
    sdpa_case("composite_sdpa_nested_f32", 1, 4, 2, 11, 8, lambda: sdpa_mask(1, 11, 8),
              calls=2, nested=True)
    # The MUL of the key after its TRANSPOSE: the same values from another dataflow. The name
    # does not start with `composite_sdpa_`: no fused kernel may run it.
    sdpa_case("composite_attention_unrecognized_f32", 1, 4, 2, 11, 8,
              lambda: sdpa_mask(1, 11, 8), key_scale_after_transpose=True)
    # An int64 shape of BROADCAST_TO, a `sqrt(scale)` of shape `[1]`, and a mask of rank 3 that
    # gives each head its own row: head `h` sees the first `7 + h` keys.
    sdpa_case("composite_sdpa_other_constants_f32", 1, 4, 2, 11, 8,
              lambda: np.concatenate([sdpa_mask(1, 11, 7 + h)[0] for h in range(4)]),
              other_constants=True)
    # A mask of rank 1, one row for every query and head.
    sdpa_case("composite_sdpa_vector_mask_f32", 5, 4, 2, 11, 13,
              lambda: sdpa_mask(1, 11, 8)[0, 0, 0])


# --------------------------------------------------------------------------
# RESHAPE to a scalar: the shape input is a constant tensor without elements
# --------------------------------------------------------------------------
#
# A model exported from PyTorch with litert-torch writes this shape input: an int32 tensor of
# shape [0] whose buffer has a data vector of zero bytes. LiteRT loads the model and the output
# is a scalar.


def reshape_scalar_cases():
    x = uniform(rng_for("reshape_scalar_empty_shape_f32"), [1])
    opts = schema.ReshapeOptionsT(newShape=[])
    shape_t = np.zeros([0], dtype=np.int32)
    model = single_op(Op.RESHAPE, [FLOAT], [[1]], FLOAT, [], opts, consts=[("shape", shape_t)])
    save_op_case("reshape_scalar_empty_shape_f32", model, [x])


def extra_cases():
    reshape_scalar_cases()
    reduce_cases()
    layout_cases()
    prelu_cases()
    unary_cases()
    binary_cases()
    logic_cases()
    transformer_cases()
    hybrid_cases()
    embedding_lookup_cases()
    broadcast_to_cases()
    dynamic_update_slice_cases()
    composite_cases()
    sdpa_cases()


def op_cases():
    for mode in (I8, F32, I16):
        s = "_" + {I8: "int8", F32: "f32", I16: "int16"}[mode]
        # DEPTHWISE_CONV_2D
        depthwise_conv2d("depthwise_conv2d_m1_same" + s, mode, [1, 8, 8, 8], 1)
        depthwise_conv2d("depthwise_conv2d_m2_valid" + s, mode, [1, 7, 7, 4], 2,
                         padding=Pad.VALID)
        depthwise_conv2d("depthwise_conv2d_stride2_same_relu6" + s, mode, [1, 9, 9, 8], 1,
                         stride=2, act=Act.RELU6)
        depthwise_conv2d("depthwise_conv2d_stride2_valid" + s, mode, [1, 8, 8, 8], 1,
                         stride=2, padding=Pad.VALID)
        depthwise_conv2d("depthwise_conv2d_m2_dilation2" + s, mode, [1, 8, 8, 3], 2,
                         dilation=2)
        # Pooling
        pool2d("average_pool2d_2x2_stride2_valid" + s, mode, Op.AVERAGE_POOL_2D,
               [1, 8, 8, 4], 2, 2, Pad.VALID)
        pool2d("average_pool2d_3x3_stride1_same" + s, mode, Op.AVERAGE_POOL_2D,
               [1, 6, 6, 4], 3, 1, Pad.SAME)
        pool2d("average_pool2d_3x3_stride2_same" + s, mode, Op.AVERAGE_POOL_2D,
               [2, 7, 7, 3], 3, 2, Pad.SAME)
        pool2d("max_pool2d_2x2_stride2_valid" + s, mode, Op.MAX_POOL_2D,
               [1, 8, 8, 4], 2, 2, Pad.VALID)
        pool2d("max_pool2d_3x3_stride1_same" + s, mode, Op.MAX_POOL_2D,
               [1, 6, 6, 4], 3, 1, Pad.SAME)
        pool2d("max_pool2d_3x3_stride2_same" + s, mode, Op.MAX_POOL_2D,
               [2, 7, 7, 3], 3, 2, Pad.SAME)
    for mode in (I8, F32):
        s = "_" + {I8: "int8", F32: "f32"}[mode]
        # CONV_2D
        conv2d("conv2d_1x1" + s, mode, [1, 6, 6, 8], 16, 1, padding=Pad.VALID)
        conv2d("conv2d_3x3_same" + s, mode, [1, 8, 8, 4], 8, 3)
        conv2d("conv2d_3x3_stride2_valid" + s, mode, [1, 9, 9, 4], 8, 3, stride=2,
               padding=Pad.VALID)
        conv2d("conv2d_3x3_dilation2" + s, mode, [1, 9, 9, 3], 4, 3, dilation=2)
        conv2d("conv2d_relu" + s, mode, [1, 7, 7, 4], 8, 3, act=Act.RELU)
        conv2d("conv2d_relu6" + s, mode, [1, 7, 7, 4], 8, 3, stride=2, act=Act.RELU6)
        conv2d("conv2d_batch2" + s, mode, [2, 5, 5, 3], 6, 3)
        # FULLY_CONNECTED
        fully_connected("fully_connected_per_tensor" + s, mode, [2, 16], 8, per_channel=False)
        fully_connected("fully_connected_per_channel" + s, mode, [2, 16], 8)
        fully_connected("fully_connected_no_bias" + s, mode, [2, 16], 8, use_bias=False)
        fully_connected("fully_connected_keep_num_dims" + s, mode, [1, 3, 16], 8,
                        keep_num_dims=True)
        fully_connected("fully_connected_4d_input" + s, mode, [1, 2, 2, 8], 10, in_features=32)
        fully_connected("fully_connected_relu" + s, mode, [3, 12], 6, act=Act.RELU)
        # SOFTMAX
        softmax("softmax_2d" + s, mode, [2, 10])
        softmax("softmax_4d" + s, mode, [1, 2, 3, 10])
        softmax("softmax_2d_beta2" + s, mode, [3, 7], beta=2.0)
        # ADD / SUB / MUL
        for op, opname in ((Op.ADD, "add"), (Op.SUB, "sub"), (Op.MUL, "mul")):
            binary(f"{opname}" + s, mode, op, [1, 4, 4, 8], [1, 4, 4, 8])
            binary(f"{opname}_relu" + s, mode, op, [1, 4, 4, 8], [1, 4, 4, 8], act=Act.RELU)
            binary(f"{opname}_broadcast" + s, mode, op, [1, 4, 4, 8], [1, 1, 1, 8])
            binary(f"{opname}_broadcast_relu6" + s, mode, op, [1, 1, 4, 8], [1, 3, 1, 8],
                   act=Act.RELU6)
        # MAXIMUM / MINIMUM
        binary("maximum" + s, mode, Op.MAXIMUM, [1, 4, 4, 8], [1, 4, 4, 8])
        binary("maximum_broadcast" + s, mode, Op.MAXIMUM, [1, 4, 4, 8], [1, 1, 1, 8])
        binary("minimum" + s, mode, Op.MINIMUM, [1, 4, 4, 8], [1, 4, 4, 8])
        binary("minimum_broadcast" + s, mode, Op.MINIMUM, [1, 4, 4, 8], [1, 1, 1, 8])
        # RESHAPE / PAD / MEAN
        reshape("reshape" + s, mode, [1, 2, 2, 8], [1, 32])
        pad("pad" + s, mode, [1, 4, 4, 3], [[0, 0], [1, 2], [2, 1], [0, 0]])
        mean("mean_keep_dims" + s, mode, [1, 4, 4, 8], True, same_quant=True)
        mean("mean" + s, mode, [1, 4, 4, 8], False, same_quant=False)
        # Activations
        logistic_out = Spec(I8, 1.0 / 256.0, -128) if mode == I8 else None
        tanh_out = Spec(I8, 1.0 / 128.0, 0) if mode == I8 else None
        unary("logistic" + s, mode, Op.LOGISTIC, [1, 4, 4, 8], -6.0, 5.0, out=logistic_out)
        unary("tanh" + s, mode, Op.TANH, [1, 4, 4, 8], -3.0, 2.5, out=tanh_out)
        unary("relu" + s, mode, Op.RELU, [1, 4, 4, 8])
        unary("relu6" + s, mode, Op.RELU6, [1, 4, 4, 8], -3.0, 8.0)
        # CONCATENATION
        concatenation("concatenation_same_quant" + s, mode, [[1, 2, 2, 3], [1, 2, 2, 5]], 3,
                      same_quant=True)
        concatenation("concatenation_axis1" + s, mode,
                      [[1, 2, 3, 4], [1, 1, 3, 4], [1, 3, 3, 4]], 1, same_quant=True)
    # Not generated: int8 CONCATENATION with different input and output
    # quantization. The reference kernel rejects it (concatenation.cc requires
    # equal scales and zero points for int8 and int16), as does TFLite Micro.

    quantize_cases()

    # 16x8 quantization: int16 activations (zero point 0), int8 weights, int64 bias.
    conv2d("conv2d_3x3_same_int16", I16, [1, 8, 8, 4], 8, 3)
    fully_connected("fully_connected_per_channel_int16", I16, [2, 16], 8)
    softmax("softmax_2d_int16", I16, [2, 10])
    binary("add_int16", I16, Op.ADD, [1, 4, 4, 8], [1, 4, 4, 8])
    binary("add_broadcast_int16", I16, Op.ADD, [1, 4, 4, 8], [1, 1, 1, 8])
    depthwise_conv2d("depthwise_conv2d_m3_stride2_relu_int16", I16, [2, 9, 8, 3], 3,
                     stride=2, act=Act.RELU)
    depthwise_conv2d("depthwise_conv2d_per_tensor_int16", I16, [1, 6, 7, 5], 1,
                     per_channel=False)
    depthwise_conv2d("depthwise_conv2d_5x5_dilation2_valid_int16", I16, [1, 12, 11, 4], 1, k=5,
                     padding=Pad.VALID, dilation=2)
    pool2d("average_pool2d_3x3_same_relu6_int16", I16, Op.AVERAGE_POOL_2D,
           [1, 5, 7, 6], 3, 1, Pad.SAME, act=Act.RELU6)
    pool2d("average_pool2d_global_int16", I16, Op.AVERAGE_POOL_2D, [1, 5, 5, 16], 5, 1,
           Pad.VALID)
    pool2d("max_pool2d_relu_int16", I16, Op.MAX_POOL_2D, [1, 6, 6, 4], 2, 2, Pad.SAME,
           act=Act.RELU)
    pool2d("max_pool2d_4x4_stride3_valid_relu_n1_to_1_int16", I16, Op.MAX_POOL_2D,
           [1, 10, 9, 3], 4, 3, Pad.VALID, act=Act.RELU_N1_TO_1)
    int16_activation_cases()


# --------------------------------------------------------------------------
# MLPerf Tiny
# --------------------------------------------------------------------------


def mlperf_cases():
    for model in MLPERF_MODELS:
        model_path = MLPERF_DIR / f"{model}.tflite"
        rng = rng_for(model)
        details = make_interpreter(model_path=model_path).get_input_details()
        for sample in range(MLPERF_SAMPLES):
            inputs = []
            for d in details:
                info = np.iinfo(d["dtype"])
                inputs.append(
                    rng.integers(info.min, info.max, size=d["shape"], dtype=d["dtype"],
                                 endpoint=True)
                )
            write_case(GOLDEN_DIR / model / f"sample_{sample}", model_path, inputs, 0)


def main():
    for d in (OPS_DIR, GOLDEN_DIR):
        if d.exists():
            shutil.rmtree(d)
    op_cases()
    movement_cases()
    vision_cases()
    extra_cases()
    mlperf_cases()
    print(f"{len(CASES)} op cases in {OPS_DIR.relative_to(REPO)}")
    print(f"{len(MLPERF_MODELS)} x {MLPERF_SAMPLES} MLPerf Tiny cases in "
          f"{GOLDEN_DIR.relative_to(REPO)}")


if __name__ == "__main__":
    main()
