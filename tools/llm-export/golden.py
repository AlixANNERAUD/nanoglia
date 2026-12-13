"""Write the golden data of a model written by export.py, with LiteRT's reference kernels.

Runs greedy decoding with LiteRT 2.3's reference kernels (`BUILTIN_REF`): the first step feeds
`--first-token` at position 0 with empty caches, each next step feeds the token with the largest
logit of the step before and the caches it returned. Writes into the output directory:

- `step_<k>/`: a golden case in the format of `testdata/` (see its README) for step
  `--case-step`, a position above 0 with caches that the steps before filled: its inputs are
  those LiteRT received, its outputs those LiteRT computed, with tolerance 0;
- `greedy.json`: the first token, the number of steps and the token chosen at each step;
- `greedy_logits.bin`: the logits of every step, little-endian float32, one row per step.

`crates/nanoglia/tests/language_model.rs` runs the same steps with nanoglia and compares every
logit bit for bit.

    uv run python -I golden.py MODEL.tflite OUTPUT_DIRECTORY
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType

REPO = Path(__file__).resolve().parents[2]


def check_weights(model: bytes) -> None:
    """Fail on an int8 constant of -128.

    LiteRT 2.3's x86 hybrid dot product gives the wrong sign for a weight of -128 (issue #73), so
    its outputs would not be a reference. The symmetric quantization of the converter writes
    weights in [-127, 127]: this checks it.
    """
    tables = schema.ModelT.InitFromPackedBuf(model, 0)
    for subgraph in tables.subgraphs:
        for tensor in subgraph.tensors:
            data = tables.buffers[tensor.buffer].data
            if tensor.type == schema.TensorType.INT8 and data is not None and len(data):
                if np.asarray(data, dtype=np.uint8).view(np.int8).min() == -128:
                    raise RuntimeError(f"tensor {tensor.name} holds -128 (issue #73)")


def tensor_json(name: str, array: np.ndarray) -> dict:
    return {"name": name, "dtype": array.dtype.name, "shape": list(array.shape),
            "scale": 0.0, "zero_point": 0}


def write_case(directory: Path, model: Path, inputs: list[tuple[str, np.ndarray]],
               outputs: list[tuple[str, np.ndarray]]) -> None:
    directory.mkdir(parents=True)
    for i, (_, array) in enumerate(inputs):
        (directory / f"input_{i}.bin").write_bytes(array.astype(array.dtype.newbyteorder("<")).tobytes())
    for i, (_, array) in enumerate(outputs):
        (directory / f"output_{i}.bin").write_bytes(array.astype(array.dtype.newbyteorder("<")).tobytes())
    case = {
        # Relative to the repository root; absolute for a model outside it.
        "model": (model.relative_to(REPO) if model.is_relative_to(REPO) else model).as_posix(),
        "inputs": [tensor_json(name, array) for name, array in inputs],
        "outputs": [tensor_json(name, array) for name, array in outputs],
        "tolerance": 0,
    }
    (directory / "case.json").write_text(json.dumps(case, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", type=Path, help="a model written by export.py")
    parser.add_argument("output", type=Path, help="the directory to write")
    parser.add_argument("--steps", type=int, default=16, help="greedy steps (default 16)")
    parser.add_argument("--case-step", type=int, default=5,
                        help="the step of the golden case (default 5)")
    parser.add_argument("--first-token", type=int, default=1)
    arguments = parser.parse_args()
    model = arguments.model.resolve()
    check_weights(model.read_bytes())
    description = json.loads(model.with_suffix(".json").read_text())
    length = description["kv_cache_length"]
    if not 0 < arguments.case_step < arguments.steps <= length:
        parser.error("need 0 < --case-step < --steps <= the cache length")

    interpreter = Interpreter(model_path=str(model),
                              experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
                              num_threads=1)
    interpreter.allocate_tensors()
    run = interpreter.get_signature_runner("decode")
    details = run.get_input_details()
    caches = [t["name"] for t in description["inputs"] if t["name"].startswith("kv_cache_")]
    state = {name: np.zeros(details[name]["shape"], dtype=details[name]["dtype"]) for name in caches}

    output = arguments.output.resolve()
    case_directory = output / f"step_{arguments.case_step}"
    if case_directory.exists():
        shutil.rmtree(case_directory)
    token, tokens, logits = arguments.first_token, [], []
    for step in range(arguments.steps):
        mask = np.zeros((1, 1, 1, length), dtype=np.float32)
        mask[..., step + 1:] = -np.inf
        inputs = {"tokens": np.array([[token]], dtype=np.int32),
                  "input_pos": np.array([step], dtype=np.int32), "mask": mask, **state}
        results = run(**inputs)
        if step == arguments.case_step:
            # In the order of the subgraph, which the golden cases and nanoglia's indices follow.
            write_case(case_directory, model,
                       [(t["name"], inputs[t["name"]]) for t in description["inputs"]],
                       [(t["name"], np.asarray(results[t["name"]])) for t in description["outputs"]])
        state = {name: np.array(results[name]) for name in caches}
        row = np.array(results["logits"], dtype=np.float32).reshape(-1)
        token = int(row.argmax())
        tokens.append(token)
        logits.append(row)

    np.stack(logits).astype("<f4").tofile(output / "greedy_logits.bin")
    record = {"first_token": arguments.first_token, "steps": arguments.steps, "tokens": tokens}
    (output / "greedy.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{output}: tokens {tokens}, golden case {case_directory.name}")


if __name__ == "__main__":
    main()
