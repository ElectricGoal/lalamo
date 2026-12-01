import math
from collections.abc import Mapping

import jax
from einops import rearrange
from jax import numpy as jnp
from jaxtyping import Array

from lalamo.modules.linear import Linear
from lalamo.modules.mlp import UngatedMLP
from lalamo.modules.normalization import Normalization
from lalamo.modules.token_mixers.attention import Attention
from lalamo.modules.vision import (
    CLIPEncoder,
    Conv2d,
    DeepEncoder,
    PerView,
    SAMEncoder,
    SAMLayer,
    VisionEncoder,
    VisionLayer,
)
from lalamo.utils.parameter_path import ParameterPath
from lalamo.utils.surgery import load_as_at

from .huggingface import load_linear

__all__ = ["load_deepseek_ocr_vision_encoder", "load_qwen3_5_vision_encoder"]


def _load_layer_norm(module: Normalization, weights_dict: Mapping[str, Array], path: ParameterPath) -> Normalization:
    return load_as_at(
        lambda m: (m.scales, m.biases),
        module,
        (weights_dict[path / "weight"], weights_dict[path / "bias"]),
    )


def _load_mlp(
    module: UngatedMLP,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
) -> UngatedMLP:
    up_projection = load_linear(module.up_projection, weights_dict, path / "linear_fc1")
    down_projection = load_linear(
        module.down_projection,
        weights_dict,
        path / "linear_fc2",
    )
    return load_as_at(lambda m: (m.up_projection, m.down_projection), module, (up_projection, down_projection))


def _load_attention(
    module: Attention,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
) -> Attention:
    # HF's fused qkv rows are already ordered [q heads, k heads, v heads], matching our output_dims split.
    qkvg_projection = load_linear(module.qkvg_projection, weights_dict, path / "qkv")
    out_projection = load_linear(module.out_projection, weights_dict, path / "proj")
    return load_as_at(lambda m: (m.qkvg_projection, m.out_projection), module, (qkvg_projection, out_projection))


def _load_layer(
    module: VisionLayer,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
) -> VisionLayer:
    return load_as_at(
        lambda m: (m.pre_attention_norm, m.attention, m.pre_mlp_norm, m.mlp),
        module,
        (
            _load_layer_norm(module.pre_attention_norm, weights_dict, path / "norm1"),
            _load_attention(module.attention, weights_dict, path / "attn"),
            _load_layer_norm(module.pre_mlp_norm, weights_dict, path / "norm2"),
            _load_mlp(module.mlp, weights_dict, path / "mlp"),
        ),
    )


def _load_patch_embedding(
    module: Linear,
    weights_dict: Mapping[str, Array],
    path: ParameterPath,
) -> Linear:
    # MLX stores Conv3d kernels as (out, t, h, w, c); patches use HF's (c, t, h, w) order.
    weights = weights_dict[path / "weight"]
    if path.startswith("vision_tower."):
        weights = rearrange(weights, "out t h w c -> out c t h w")
    flattened_weights: dict[str, Array] = {
        path / "weight": rearrange(weights, "out c t h w -> out (c t h w)"),
        path / "bias": weights_dict[path / "bias"],
    }
    return load_linear(module, flattened_weights, path)


def load_qwen3_5_vision_encoder(
    module: VisionEncoder,
    weights_dict: Mapping[str, Array],
) -> VisionEncoder:
    path = ParameterPath("model.visual")
    if "vision_tower.patch_embed.proj.weight" in weights_dict:
        path = ParameterPath("vision_tower")
    return load_as_at(
        lambda m: (m.patch_embedding, m.position_embedding.table, m.layers, m.merger_norm, m.merger_mlp),
        module,
        (
            _load_patch_embedding(module.patch_embedding, weights_dict, path / "patch_embed.proj"),
            weights_dict[path / "pos_embed.weight"],
            tuple(
                _load_layer(layer, weights_dict, path / "blocks" / index) for index, layer in enumerate(module.layers)
            ),
            _load_layer_norm(module.merger_norm, weights_dict, path / "merger.norm"),
            _load_mlp(module.merger_mlp, weights_dict, path / "merger"),
        ),
    )


def _load_conv(module: Conv2d, weights_dict: Mapping[str, Array], path: ParameterPath) -> Conv2d:
    if module.biases is None:
        return load_as_at(lambda m: (m.weights,), module, (weights_dict[path / "weight"],))
    return load_as_at(
        lambda m: (m.weights, m.biases),
        module,
        (weights_dict[path / "weight"], weights_dict[path / "bias"]),
    )


def _resized(table: Array, template: Array, method: str) -> Array:
    """Resample a learned table to the template's shape in float32, as HF does on every forward pass."""
    if table.shape == template.shape:
        return table
    # torch's bicubic antialias and align_corners=False linear modes, verified against F.interpolate.
    return jax.image.resize(table.astype(jnp.float32), template.shape, method=method, antialias=method == "cubic")


def _load_sam_layer(module: SAMLayer, weights_dict: Mapping[str, Array], path: ParameterPath) -> SAMLayer:
    def relative_positions(templates: PerView[Array], name: str) -> PerView[Array]:
        return PerView.build(
            lambda view_kind: _resized(weights_dict[path / "attn" / name], templates[view_kind], "linear"),
        )

    return load_as_at(
        lambda m: (
            m.pre_attention_norm,
            m.attention,
            m.relative_positions_height,
            m.relative_positions_width,
            m.pre_mlp_norm,
            m.mlp.up_projection,
            m.mlp.down_projection,
        ),
        module,
        (
            _load_layer_norm(module.pre_attention_norm, weights_dict, path / "norm1"),
            _load_attention(module.attention, weights_dict, path / "attn"),
            relative_positions(module.relative_positions_height, "rel_pos_h"),
            relative_positions(module.relative_positions_width, "rel_pos_w"),
            _load_layer_norm(module.pre_mlp_norm, weights_dict, path / "norm2"),
            load_linear(module.mlp.up_projection, weights_dict, path / "mlp" / "lin1"),
            load_linear(module.mlp.down_projection, weights_dict, path / "mlp" / "lin2"),
        ),
    )


def _load_sam(module: SAMEncoder, weights_dict: Mapping[str, Array], path: ParameterPath) -> SAMEncoder:
    position_table = rearrange(weights_dict[path / "pos_embed"], "1 rows cols channels -> rows cols channels")
    return load_as_at(
        lambda m: (
            m.patch_embedding,
            m.position_embeddings,
            m.layers,
            m.neck_projection,
            m.neck_projection_norm,
            m.neck_conv,
            m.neck_conv_norm,
            m.downsamples,
        ),
        module,
        (
            _load_conv(module.patch_embedding, weights_dict, path / "patch_embed.proj"),
            PerView.build(
                lambda view_kind: _resized(position_table, module.position_embeddings[view_kind], "cubic"),
            ),
            tuple(
                _load_sam_layer(layer, weights_dict, path / "blocks" / index)
                for index, layer in enumerate(module.layers)
            ),
            _load_conv(module.neck_projection, weights_dict, path / "neck.0"),
            _load_layer_norm(module.neck_projection_norm, weights_dict, path / "neck.1"),
            _load_conv(module.neck_conv, weights_dict, path / "neck.2"),
            _load_layer_norm(module.neck_conv_norm, weights_dict, path / "neck.3"),
            tuple(
                _load_conv(downsample, weights_dict, path / f"net_{index}")
                for index, downsample in enumerate(module.downsamples, start=2)
            ),
        ),
    )


def _load_clip_layer(module: VisionLayer, weights_dict: Mapping[str, Array], path: ParameterPath) -> VisionLayer:
    attention = load_as_at(
        lambda m: (m.qkvg_projection, m.out_projection),
        module.attention,
        (
            load_linear(module.attention.qkvg_projection, weights_dict, path / "self_attn.qkv_proj"),
            load_linear(module.attention.out_projection, weights_dict, path / "self_attn.out_proj"),
        ),
    )
    return load_as_at(
        lambda m: (m.pre_attention_norm, m.attention, m.pre_mlp_norm, m.mlp.up_projection, m.mlp.down_projection),
        module,
        (
            _load_layer_norm(module.pre_attention_norm, weights_dict, path / "layer_norm1"),
            attention,
            _load_layer_norm(module.pre_mlp_norm, weights_dict, path / "layer_norm2"),
            load_linear(module.mlp.up_projection, weights_dict, path / "mlp.fc1"),
            load_linear(module.mlp.down_projection, weights_dict, path / "mlp.fc2"),
        ),
    )


def _clip_position_table(table: Array, template: Array) -> Array:
    class_position, patch_positions = jnp.split(table, [1])
    _, channels = template.shape
    source_side = math.isqrt(patch_positions.shape[0])
    target_side = math.isqrt(template.shape[0] - 1)
    patch_grid = rearrange(patch_positions, "(rows cols) channels -> rows cols channels", rows=source_side)
    resized = _resized(patch_grid, jnp.zeros((target_side, target_side, channels)), "cubic")
    return jnp.concatenate(
        [class_position, rearrange(resized, "rows cols channels -> (rows cols) channels").astype(table.dtype)],
    )


def _load_clip(module: CLIPEncoder, weights_dict: Mapping[str, Array], path: ParameterPath) -> CLIPEncoder:
    # CLIP's own patch embedding is unused: SAM features replace its patch tokens.
    position_table = weights_dict[path / "embeddings.position_embedding.weight"]
    return load_as_at(
        lambda m: (m.class_embedding, m.position_embeddings, m.pre_norm, m.layers),
        module,
        (
            weights_dict[path / "embeddings.class_embedding"],
            PerView.build(
                lambda view_kind: _clip_position_table(position_table, module.position_embeddings[view_kind]),
            ),
            _load_layer_norm(module.pre_norm, weights_dict, path / "pre_layrnorm"),
            tuple(
                _load_clip_layer(layer, weights_dict, path / "transformer.layers" / index)
                for index, layer in enumerate(module.layers)
            ),
        ),
    )


def load_deepseek_ocr_vision_encoder(module: DeepEncoder, weights_dict: Mapping[str, Array]) -> DeepEncoder:
    path = ParameterPath("model")
    return load_as_at(
        lambda m: (m.sam, m.clip, m.projector, m.image_newline, m.view_separator),
        module,
        (
            _load_sam(module.sam, weights_dict, path / "sam_model"),
            _load_clip(module.clip, weights_dict, path / "vision_model"),
            load_linear(module.projector, weights_dict, path / "projector.layers"),
            weights_dict[path / "image_newline"],
            weights_dict[path / "view_seperator"],
        ),
    )
