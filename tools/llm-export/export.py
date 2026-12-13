"""Export a small decoder-only language model to a LiteRT model that nanoglia runs.

The model is a Llama-style transformer: RMS normalization, grouped-query attention with rotary
position embeddings, a SwiGLU feed-forward block, and an output layer that shares the weights of
the token embedding when the checkpoint does. Its weights come from one of:

- a llama2.c checkpoint (`--checkpoint`, the `.pt` format of llama2.c's `train.py`, such as
  stories260K.pt);
- random weights (`--random`), drawn from a seeded generator for the dimensions given.

litert-torch's generative converter writes a model with one signature, `decode`, that computes
one token:

- inputs: `tokens` (int32 [1, 1]), `input_pos` (int32 [1], the position of the token),
  `mask` (float32 [1, 1, 1, cache length]: 0 for the positions up to `input_pos`, -inf after),
  and two caches per layer, `kv_cache_k_<layer>` and `kv_cache_v_<layer>`
  (float32 [1, cache length, key and value heads, head size]);
- outputs: `logits` (float32 [1, 1, vocabulary]) and the caches with the row of `input_pos`
  written.

The weights of the linear layers and of the embedding are quantized to int8 per channel
(dynamic int8: the activations stay float32). The attention mask is an input
(`mask_as_input`): without it, the converter builds the mask inside the model with operators that
nanoglia does not run. There is no prefill signature: the application feeds the prompt one
token at a time.

Next to the model, the script writes a JSON file (same name, `.json` suffix) that describes the
inputs and outputs, in the order of nanoglia's input and output indices.

litert-converter, a dependency of litert-torch, ships x86_64 Linux and macOS arm64 wheels only:

    uv run python -I export.py --checkpoint stories260K.pt --output model.tflite
    uv run python -I export.py --random --seed 0 --cache-length 32 --output model.tflite
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from ai_edge_litert.interpreter import Interpreter
from litert_torch.generative.layers import model_config
from litert_torch.generative.utilities import converter, export_config, loader, model_builder

# The names of the tensors in a llama2.c checkpoint.
NAMES = loader.ModelLoader.TensorNames(
    embedding="tok_embeddings",
    lm_head="output",
    final_norm="norm",
    attn_query_proj="layers.{}.attention.wq",
    attn_key_proj="layers.{}.attention.wk",
    attn_value_proj="layers.{}.attention.wv",
    attn_output_proj="layers.{}.attention.wo",
    pre_attn_norm="layers.{}.attention_norm",
    post_attn_norm="layers.{}.ffn_norm",
    ff_gate_proj="layers.{}.feed_forward.w1",
    ff_down_proj="layers.{}.feed_forward.w2",
    ff_up_proj="layers.{}.feed_forward.w3",
)


@dataclass
class Dimensions:
    dim: int
    layers: int
    heads: int
    key_value_heads: int
    vocabulary: int
    hidden: int
    max_sequence_length: int
    norm_epsilon: float = 1e-5

    @property
    def head_size(self) -> int:
        return self.dim // self.heads


def read_checkpoint(path: Path) -> tuple[Dimensions, dict[str, torch.Tensor]]:
    """The dimensions and the weights of a llama2.c checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    arguments = checkpoint["model_args"]
    # A checkpoint saved from a compiled model prefixes every name.
    state = {name.removeprefix("_orig_mod."): weight for name, weight in checkpoint["model"].items()}
    dimensions = Dimensions(
        dim=arguments["dim"],
        layers=arguments["n_layers"],
        heads=arguments["n_heads"],
        key_value_heads=arguments.get("n_kv_heads") or arguments["n_heads"],
        vocabulary=arguments["vocab_size"],
        hidden=state["layers.0.feed_forward.w1.weight"].shape[0],
        max_sequence_length=arguments["max_seq_len"],
        norm_epsilon=arguments.get("norm_eps", 1e-5),
    )
    return dimensions, state


def random_weights(dimensions: Dimensions, seed: int) -> dict[str, torch.Tensor]:
    """Weights in the layout of a llama2.c checkpoint, drawn from a seeded generator.

    Each matrix has a standard deviation of 1 / sqrt(columns), so that the activations keep their
    scale through the layers; the scales of the RMS normalizations are close to 1.
    """
    generator = torch.Generator().manual_seed(seed)

    def matrix(rows: int, columns: int) -> torch.Tensor:
        return torch.randn(rows, columns, generator=generator) / columns**0.5

    def scale() -> torch.Tensor:
        return 1 + 0.1 * torch.randn(dimensions.dim, generator=generator)

    dim, hidden = dimensions.dim, dimensions.hidden
    query_rows = dimensions.heads * dimensions.head_size
    key_value_rows = dimensions.key_value_heads * dimensions.head_size
    state = {"tok_embeddings.weight": matrix(dimensions.vocabulary, dim)}
    for layer in range(dimensions.layers):
        state |= {
            f"layers.{layer}.attention_norm.weight": scale(),
            f"layers.{layer}.attention.wq.weight": matrix(query_rows, dim),
            f"layers.{layer}.attention.wk.weight": matrix(key_value_rows, dim),
            f"layers.{layer}.attention.wv.weight": matrix(key_value_rows, dim),
            f"layers.{layer}.attention.wo.weight": matrix(dim, query_rows),
            f"layers.{layer}.ffn_norm.weight": scale(),
            f"layers.{layer}.feed_forward.w1.weight": matrix(hidden, dim),
            f"layers.{layer}.feed_forward.w2.weight": matrix(dim, hidden),
            f"layers.{layer}.feed_forward.w3.weight": matrix(hidden, dim),
        }
    state["norm.weight"] = scale()
    # An output layer of its own: with the weights of the embedding (as llama2.c does), random
    # weights give each token its own largest logit, and greedy decoding repeats the first token.
    state["output.weight"] = matrix(dimensions.vocabulary, dimensions.dim)
    return state


def build(dimensions: Dimensions, state: dict[str, torch.Tensor]) -> torch.nn.Module:
    """litert-torch's decoder-only model with the weights of `state`."""
    norm = model_config.NormalizationConfig(
        type=model_config.NormalizationType.RMS_NORM, epsilon=dimensions.norm_epsilon
    )
    config = model_config.ModelConfig(
        vocab_size=dimensions.vocabulary,
        num_layers=dimensions.layers,
        max_seq_len=dimensions.max_sequence_length,
        embedding_dim=dimensions.dim,
        block_configs=model_config.TransformerBlockConfig(
            attn_config=model_config.AttentionConfig(
                num_heads=dimensions.heads,
                head_dim=dimensions.head_size,
                num_query_groups=dimensions.key_value_heads,
                rotary_base=10000,
                rotary_percentage=1.0,
            ),
            ff_config=model_config.FeedForwardConfig(
                type=model_config.FeedForwardType.GATED,
                activation=model_config.ActivationConfig(model_config.ActivationType.SILU),
                intermediate_size=dimensions.hidden,
            ),
            pre_attention_norm_config=norm,
            post_attention_norm_config=norm,
        ),
        final_norm_config=norm,
        lm_head_share_weight_with_embedding=torch.equal(
            state["output.weight"], state["tok_embeddings.weight"]
        ),
    )
    state = dict(state)
    for layer in range(dimensions.layers):
        for name in (NAMES.attn_query_proj, NAMES.attn_key_proj):
            key = name.format(layer) + ".weight"
            # llama2.c rotates adjacent pairs of each head (0 and 1, 2 and 3, ...); litert-torch
            # rotates its two halves (0 and size / 2, ...): reorder the rows of the projection.
            pairs = state[key].reshape(-1, dimensions.head_size // 2, 2, dimensions.dim)
            state[key] = pairs.transpose(1, 2).reshape(-1, dimensions.dim)
    # The mask is an input: the model keeps no mask of its own.
    model = model_builder.DecoderOnlyModel(config, mask_cache_size=0)
    loader.ModelLoader("", NAMES, lambda _: state).load(model, strict=True)
    return model.eval()


def describe(model_path: Path, dimensions: Dimensions, cache_length: int) -> dict:
    """The inputs and outputs of the model, in the order of nanoglia's indices."""
    interpreter = Interpreter(model_path=str(model_path))
    signature = interpreter.get_signature_runner("decode")

    def tensors(signature_details: dict, subgraph_details: list[dict]) -> list[dict]:
        # nanoglia numbers the inputs and outputs in the order of the subgraph, not of the
        # signature: give both the name of the signature and the index.
        names = {detail["index"]: name for name, detail in signature_details.items()}
        if set(names) != {detail["index"] for detail in subgraph_details}:
            raise RuntimeError("the decode signature is not the first subgraph")
        return [
            {
                "index": position,
                "name": names[detail["index"]],
                "dtype": np.dtype(detail["dtype"]).name,
                "shape": [int(x) for x in detail["shape"]],
            }
            for position, detail in enumerate(subgraph_details)
        ]

    return {
        "signature": "decode",
        "configuration": asdict(dimensions) | {"head_size": dimensions.head_size},
        "cache_length": cache_length,
        "mask": {"visible": 0.0, "masked": "-inf"},
        "inputs": tensors(signature.get_input_details(), interpreter.get_input_details()),
        "outputs": tensors(signature.get_output_details(), interpreter.get_output_details()),
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="llama2.c checkpoint (.pt)")
    source.add_argument("--random", action="store_true", help="random weights")
    parser.add_argument("--output", type=Path, required=True, help="the .tflite file to write")
    parser.add_argument("--cache-length", type=int, default=128,
                        help="positions in the key and value caches (default 128)")
    random_options = parser.add_argument_group("random weights")
    random_options.add_argument("--seed", type=int, default=0)
    random_options.add_argument("--dim", type=int, default=32, help="embedding size")
    random_options.add_argument("--layers", type=int, default=2)
    random_options.add_argument("--heads", type=int, default=4, help="query heads")
    random_options.add_argument("--key-value-heads", type=int, default=2,
                                help="key and value heads")
    random_options.add_argument("--vocabulary", type=int, default=128)
    random_options.add_argument("--hidden", type=int, default=96, help="feed-forward size")
    arguments = parser.parse_args()

    length = arguments.cache_length
    if arguments.checkpoint is not None:
        dimensions, state = read_checkpoint(arguments.checkpoint)
    else:
        dimensions = Dimensions(
            dim=arguments.dim,
            layers=arguments.layers,
            heads=arguments.heads,
            key_value_heads=arguments.key_value_heads,
            vocabulary=arguments.vocabulary,
            hidden=arguments.hidden,
            max_sequence_length=length,
        )
    if length < 1 or min(dimensions.dim, dimensions.layers, dimensions.heads,
                         dimensions.key_value_heads, dimensions.vocabulary,
                         dimensions.hidden) < 1:
        parser.error("the dimensions and the cache length must be at least 1")
    if dimensions.dim % dimensions.heads or dimensions.heads % dimensions.key_value_heads:
        parser.error("the embedding size must be a multiple of the query heads, and the query "
                     "heads a multiple of the key and value heads")
    if dimensions.head_size % 2:
        parser.error("the head size (embedding size / query heads) must be even for rotary "
                     "embeddings")
    if arguments.random:
        state = random_weights(dimensions, arguments.seed)
    if length > dimensions.max_sequence_length:
        parser.error(f"--cache-length {length} is above the maximum sequence length "
                     f"{dimensions.max_sequence_length} of the model")
    torch.set_num_threads(1)
    model = build(dimensions, state)

    output = arguments.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    written = converter.convert_to_tflite(
        model,
        str(output.parent),
        output.stem,
        prefill_seq_len=[],  # decode only
        kv_cache_max_len=length,
        quantize="dynamic_int8",
        export_config=export_config.ExportConfig(mask_as_input=True),
    )
    Path(written).replace(output)
    description = describe(output, dimensions, length)
    output.with_suffix(".json").write_text(json.dumps(description, indent=2) + "\n")
    print(f"{output}: {output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
