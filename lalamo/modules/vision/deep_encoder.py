from dataclasses import dataclass, replace

import equinox as eqx
from einops import rearrange
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.module import Keychain
from lalamo.modules.linear import Linear, LinearConfig
from lalamo.modules.token_mixer import AttentionImplementation, MixerForwardPassConfig
from lalamo.modules.utils import call_vmapped
from lalamo.utils.sharding import ShardingConfig

from .clip_encoder import CLIPEncoder, CLIPEncoderConfig
from .sam_encoder import SAMEncoder, SAMEncoderConfig
from .views import DeepSeekOCRViews, PerView, TileGrid, ViewKind
from .vision import VisionEncoderBase, VisionEncoderConfigBase

__all__ = [
    "DeepEncoder",
    "DeepEncoderConfig",
]


@dataclass(frozen=True)
class DeepEncoderConfig(VisionEncoderConfigBase):
    """DeepSeek-OCR's DeepEncoder: SAM features feed CLIP, and both are concatenated and linearly projected."""

    sam_config: SAMEncoderConfig
    clip_config: CLIPEncoderConfig
    projector_config: LinearConfig
    global_view_size: int
    tile_size: int
    output_dim: int

    def __post_init__(self) -> None:
        if self.sam_config.output_dim != self.clip_config.model_dim:
            raise ValueError("SAM features must have CLIP's width to serve as its patch tokens.")

    def image_side(self, view_kind: ViewKind) -> int:
        match view_kind:
            case ViewKind.GLOBAL:
                return self.global_view_size
            case ViewKind.TILE:
                return self.tile_size

    def token_grid_side(self, view_kind: ViewKind) -> int:
        return self.sam_config.output_side(self.image_side(view_kind))

    def num_image_tokens(self, tile_grid: TileGrid | None) -> int:
        """Length of the embedding sequence, including one newline per row and the trailing view separator."""
        global_side = self.token_grid_side(ViewKind.GLOBAL)
        global_tokens = global_side * (global_side + 1) + 1
        if tile_grid is None:
            return global_tokens
        tile_side = self.token_grid_side(ViewKind.TILE)
        return global_tokens + tile_side * tile_grid.height_in_tiles * (tile_side * tile_grid.width_in_tiles + 1)

    def init(self, initializer: Initializer) -> "DeepEncoder":
        initializer = replace(initializer, sharding_config=ShardingConfig(mesh=initializer.sharding_config.mesh))
        return DeepEncoder(
            config=self,
            sharding_config=initializer.sharding_config,
            sam=self.sam_config.init(initializer, PerView.build(self.image_side)),
            clip=self.clip_config.init(initializer, PerView.build(self.token_grid_side)),
            projector=self.projector_config.init(
                initializer,
                self.clip_config.model_dim + self.sam_config.output_dim,
                (self.output_dim,),
                has_biases=True,
            ),
            image_newline=initializer.zeros((self.output_dim,)),
            view_separator=initializer.zeros((self.output_dim,)),
        )


class DeepEncoder(VisionEncoderBase[DeepEncoderConfig]):
    sam: SAMEncoder
    clip: CLIPEncoder
    projector: Linear
    image_newline: Float[Array, " channels"]
    view_separator: Float[Array, " channels"]

    @eqx.filter_jit
    def encode_view(
        self,
        pixels: Float[Array, "height width in_channels"],
        view_kind: ViewKind,
        forward_pass_config: MixerForwardPassConfig = MixerForwardPassConfig(
            attention_implementation=AttentionImplementation.XLA,
        ),
        *,
        keychain: Keychain,
    ) -> Float[Array, "tokens out_channels"]:
        """Projected features of one view, row-major over its token grid."""
        sam_keychain, clip_keychain, projector_keychain = keychain.split(3)
        sam_features = rearrange(
            self.sam(pixels, view_kind, forward_pass_config, keychain=sam_keychain),
            "rows cols channels -> (rows cols) channels",
        )
        _, clip_features = jnp.split(
            self.clip(sam_features, view_kind, forward_pass_config, keychain=clip_keychain),
            [1],
        )
        (outputs,) = call_vmapped(
            self.projector,
            jnp.concatenate([clip_features, sam_features], axis=-1),
            forward_pass_config=forward_pass_config.matmul_config,
            keychain=projector_keychain,
        )
        return outputs

    def _append_newlines(self, features: Float[Array, "rows cols channels"]) -> Float[Array, "tokens channels"]:
        rows, _, channels = features.shape
        newlines = jnp.broadcast_to(self.image_newline.astype(features.dtype), (rows, 1, channels))
        return rearrange(jnp.concatenate([features, newlines], axis=1), "rows cols channels -> (rows cols) channels")

    def __call__(
        self,
        views: DeepSeekOCRViews,
        forward_pass_config: MixerForwardPassConfig = MixerForwardPassConfig(
            attention_implementation=AttentionImplementation.XLA,
        ),
        *,
        keychain: Keychain,
    ) -> Float[Array, "image_tokens out_channels"]:
        """Embeddings for every image token: stitched tiles (if any), the global view, then the view separator."""
        global_keychain, *tile_keychains = keychain.split(1 + len(views.tiles))
        global_features = self._append_newlines(
            rearrange(
                self.encode_view(
                    jnp.asarray(views.global_view),
                    ViewKind.GLOBAL,
                    forward_pass_config,
                    keychain=global_keychain,
                ),
                "(rows cols) channels -> rows cols channels",
                rows=self.config.token_grid_side(ViewKind.GLOBAL),
            ),
        )
        separator = self.view_separator[None].astype(global_features.dtype)
        if views.tile_grid is None:
            return jnp.concatenate([global_features, separator])

        tile_features = jnp.stack(
            [
                self.encode_view(jnp.asarray(tile), ViewKind.TILE, forward_pass_config, keychain=tile_keychain)
                for tile, tile_keychain in zip(views.tiles, tile_keychains, strict=True)
            ],
        )
        stitched_features = rearrange(
            tile_features,
            "(tile_row tile_col) (rows cols) channels -> (tile_row rows) (tile_col cols) channels",
            tile_row=views.tile_grid.height_in_tiles,
            rows=self.config.token_grid_side(ViewKind.TILE),
        )
        return jnp.concatenate([self._append_newlines(stitched_features), global_features, separator])
