from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import equinox as eqx
import jax
import numpy as np
from einops import einsum, rearrange
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoConfig, LalamoModule
from lalamo.modules.mlp import UngatedMLP, UngatedMLPConfig
from lalamo.modules.normalization import Normalization, NormalizationConfig
from lalamo.modules.token_mixer import MixerForwardPassConfig
from lalamo.modules.token_mixers.attention import Attention, AttentionConfig, attention_kernel
from lalamo.modules.utils import call_vmapped, call_vmapped_twice

from .conv2d import Conv2d, Conv2dConfig
from .views import PerView, ViewKind
from .vision_layer import require_plain_attention

__all__ = [
    "SAMEncoder",
    "SAMEncoderConfig",
    "SAMLayer",
    "SAMLayerConfig",
]


@dataclass(frozen=True)
class SAMLayerConfig(LalamoConfig):
    """SAM ViT block: attention inside square windows (or over the whole grid) with decomposed relative positions."""

    pre_attention_norm_config: NormalizationConfig
    attention_config: AttentionConfig
    pre_mlp_norm_config: NormalizationConfig
    mlp_config: UngatedMLPConfig
    window_size: int | None

    def __post_init__(self) -> None:
        require_plain_attention(self.attention_config)

    def attention_extent(self, grid_side: int) -> int:
        if self.window_size is None:
            return grid_side
        return self.window_size

    def init(self, initializer: Initializer, model_dim: int, hidden_dim: int, grid_sides: PerView[int]) -> "SAMLayer":
        def relative_positions() -> PerView[Array]:
            return PerView.build(
                lambda view_kind: initializer.zeros(
                    (2 * self.attention_extent(grid_sides[view_kind]) - 1, self.attention_config.head_dim),
                ),
            )

        return SAMLayer(
            config=self,
            sharding_config=initializer.sharding_config,
            pre_attention_norm=self.pre_attention_norm_config.init(initializer, model_dim),
            attention=self.attention_config.init(initializer, model_dim),
            relative_positions_height=relative_positions(),
            relative_positions_width=relative_positions(),
            pre_mlp_norm=self.pre_mlp_norm_config.init(initializer, model_dim),
            mlp=self.mlp_config.init(initializer, model_dim, hidden_dim, model_dim),
        )


def _relative_position_bias(
    queries: Float[Array, "windows tokens heads head_channels"],
    height_table: Float[Array, "distances head_channels"],
    width_table: Float[Array, "distances head_channels"],
    extent: int,
) -> Float[Array, "windows heads tokens tokens"]:
    # HF's add_decomposed_rel_pos: the bias uses unscaled queries and is added to the scaled logits.
    offsets = np.arange(extent)[:, None] - np.arange(extent)[None, :] + extent - 1
    grid_queries = rearrange(
        queries,
        "windows (query_row query_col) heads channels -> windows heads query_row query_col channels",
        query_row=extent,
    )
    row_bias = einsum(
        grid_queries,
        height_table[offsets].astype(queries.dtype),
        "windows heads query_row query_col channels, query_row key_row channels"
        " -> windows heads query_row query_col key_row",
    )
    col_bias = einsum(
        grid_queries,
        width_table[offsets].astype(queries.dtype),
        "windows heads query_row query_col channels, query_col key_col channels"
        " -> windows heads query_row query_col key_col",
    )
    return rearrange(
        row_bias[..., :, None] + col_bias[..., None, :],
        "windows heads query_row query_col key_row key_col -> windows heads (query_row query_col) (key_row key_col)",
    )


class SAMLayer(LalamoModule[SAMLayerConfig]):
    pre_attention_norm: Normalization
    attention: Attention
    relative_positions_height: PerView[Float[Array, "distances head_channels"]]
    relative_positions_width: PerView[Float[Array, "distances head_channels"]]
    pre_mlp_norm: Normalization
    mlp: UngatedMLP

    def _attend(
        self,
        inputs: Float[Array, "height width channels"],
        view_kind: ViewKind,
        forward_pass_config: MixerForwardPassConfig,
        keychain: Keychain,
    ) -> Float[Array, "height width channels"]:
        height, width, _ = inputs.shape
        if height != width:
            raise ValueError(f"SAM expects a square patch grid, got {height}x{width}.")
        extent = self.config.attention_extent(height)
        num_distances, _ = self.relative_positions_height[view_kind].shape
        if num_distances != 2 * extent - 1:
            raise ValueError(f"A {height}x{width} grid does not match the {view_kind} view's relative positions.")
        padding = -height % extent
        # HF pads the normalized tokens with zeros; padded keys and values stay visible to every query.
        windows = rearrange(
            jnp.pad(inputs, ((0, padding), (0, padding), (0, 0))),
            "(rows window_row) (cols window_col) channels -> (rows cols window_row window_col) channels",
            window_row=extent,
            window_col=extent,
        )
        projection_keychain, out_keychain = keychain.split()
        queries, keys, values, _, _ = self.attention.project_heads(
            windows,
            None,
            forward_pass_config,
            keychain=projection_keychain,
        )
        assert keys is not None and values is not None
        queries, keys, values = (
            rearrange(heads, "(windows tokens) heads channels -> windows tokens heads channels", tokens=extent**2)
            for heads in (queries, keys, values)
        )
        bias = _relative_position_bias(
            queries,
            self.relative_positions_height[view_kind],
            self.relative_positions_width[view_kind],
            extent,
        )
        attended = jax.vmap(
            partial(
                attention_kernel,
                mask=jnp.ones((extent**2, extent**2), dtype=jnp.bool),
                scale=None,
                logit_soft_cap=None,
                forward_pass_config=forward_pass_config,
            ),
        )(queries, keys, values, bias=bias)
        (projected,) = call_vmapped(
            self.attention.out_projection,
            rearrange(attended, "windows tokens heads channels -> (windows tokens) (heads channels)"),
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=out_keychain,
        )
        padded_side = height + padding
        return rearrange(
            projected,
            "(rows cols window_row window_col) channels -> (rows window_row) (cols window_col) channels",
            rows=padded_side // extent,
            window_row=extent,
            window_col=extent,
        )[:height, :width]

    def __call__(
        self,
        inputs: Float[Array, "height width channels"],
        view_kind: ViewKind,
        forward_pass_config: MixerForwardPassConfig,
        *,
        keychain: Keychain,
    ) -> Float[Array, "height width channels"]:
        attention_keychain, mlp_keychain = keychain.split()
        pre_attention_norm = call_vmapped_twice(self.pre_attention_norm, inputs)
        mlp_inputs = inputs + self._attend(pre_attention_norm, view_kind, forward_pass_config, attention_keychain)
        mlp = call_vmapped_twice(
            self.mlp,
            call_vmapped_twice(self.pre_mlp_norm, mlp_inputs),
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=mlp_keychain,
        )
        return mlp_inputs + mlp


@dataclass(frozen=True)
class SAMEncoderConfig(LalamoConfig):
    """SAM ViT-B image encoder with its neck and the two stride-2 convolutions DeepSeek-OCR appends."""

    patch_embedding_config: Conv2dConfig
    layer_configs: tuple[SAMLayerConfig, ...]
    neck_projection_config: Conv2dConfig
    neck_conv_config: Conv2dConfig
    neck_norm_config: NormalizationConfig
    downsample_configs: tuple[Conv2dConfig, ...]
    in_channels: int
    model_dim: int
    hidden_dim: int
    neck_dim: int
    downsample_dims: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.downsample_configs) != len(self.downsample_dims):
            raise ValueError("Each downsampling convolution needs an output width.")

    @property
    def output_dim(self) -> int:
        *_, result = (self.neck_dim, *self.downsample_dims)
        return result

    def patch_grid_side(self, image_side: int) -> int:
        return self.patch_embedding_config.output_size(image_side)

    def output_side(self, image_side: int) -> int:
        side = self.patch_grid_side(image_side)
        for downsample_config in self.downsample_configs:
            side = downsample_config.output_size(side)
        return side

    def init(self, initializer: Initializer, image_sides: PerView[int]) -> "SAMEncoder":
        grid_sides = PerView.build(lambda view_kind: self.patch_grid_side(image_sides[view_kind]))
        return SAMEncoder(
            config=self,
            sharding_config=initializer.sharding_config,
            patch_embedding=self.patch_embedding_config.init(initializer, self.in_channels, self.model_dim),
            position_embeddings=PerView.build(
                lambda view_kind: initializer.zeros((grid_sides[view_kind], grid_sides[view_kind], self.model_dim)),
            ),
            layers=tuple(
                layer_config.init(initializer, self.model_dim, self.hidden_dim, grid_sides)
                for layer_config in self.layer_configs
            ),
            neck_projection=self.neck_projection_config.init(initializer, self.model_dim, self.neck_dim),
            neck_projection_norm=self.neck_norm_config.init(initializer, self.neck_dim),
            neck_conv=self.neck_conv_config.init(initializer, self.neck_dim, self.neck_dim),
            neck_conv_norm=self.neck_norm_config.init(initializer, self.neck_dim),
            downsamples=tuple(
                downsample_config.init(initializer, in_dim, out_dim)
                for downsample_config, (in_dim, out_dim) in zip(
                    self.downsample_configs,
                    pairwise((self.neck_dim, *self.downsample_dims)),
                    strict=True,
                )
            ),
        )


class SAMEncoder(LalamoModule[SAMEncoderConfig]):
    patch_embedding: Conv2d
    position_embeddings: PerView[Float[Array, "rows cols channels"]]
    layers: tuple[SAMLayer, ...]
    neck_projection: Conv2d
    neck_projection_norm: Normalization
    neck_conv: Conv2d
    neck_conv_norm: Normalization
    downsamples: tuple[Conv2d, ...]

    @eqx.filter_jit
    def __call__(
        self,
        pixels: Float[Array, "height width in_channels"],
        view_kind: ViewKind,
        forward_pass_config: MixerForwardPassConfig,
        *,
        keychain: Keychain,
    ) -> Float[Array, "out_height out_width out_channels"]:
        patches = self.patch_embedding(pixels)
        hidden_states = patches + self.position_embeddings[view_kind].astype(patches.dtype)
        for layer, layer_keychain in zip(self.layers, keychain.split(len(self.layers)), strict=True):
            hidden_states = layer(hidden_states, view_kind, forward_pass_config, keychain=layer_keychain)
        hidden_states = call_vmapped_twice(self.neck_projection_norm, self.neck_projection(hidden_states))
        hidden_states = call_vmapped_twice(self.neck_conv_norm, self.neck_conv(hidden_states))
        for downsample in self.downsamples:
            hidden_states = downsample(hidden_states)
        return hidden_states
