from dataclasses import dataclass

import equinox as eqx
from jax import numpy as jnp
from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.module import Keychain, LalamoConfig, LalamoModule
from lalamo.modules.normalization import Normalization, NormalizationConfig
from lalamo.modules.token_mixer import MixerForwardPassConfig
from lalamo.modules.utils import call_vmapped

from .views import PerView, ViewKind
from .vision_layer import VisionLayer, VisionLayerConfig

__all__ = [
    "CLIPEncoder",
    "CLIPEncoderConfig",
]


@dataclass(frozen=True)
class CLIPEncoderConfig(LalamoConfig):
    """CLIP-L ViT whose patch tokens are SAM features: a class token, learned positions, and pre-norm blocks."""

    pre_norm_config: NormalizationConfig
    layer_configs: tuple[VisionLayerConfig, ...]
    model_dim: int
    hidden_dim: int

    def init(self, initializer: Initializer, token_grid_sides: PerView[int]) -> "CLIPEncoder":
        return CLIPEncoder(
            config=self,
            sharding_config=initializer.sharding_config,
            class_embedding=initializer.zeros((self.model_dim,)),
            position_embeddings=PerView.build(
                lambda view_kind: initializer.zeros((1 + token_grid_sides[view_kind] ** 2, self.model_dim)),
            ),
            pre_norm=self.pre_norm_config.init(initializer, self.model_dim),
            layers=tuple(
                layer_config.init(initializer, self.model_dim, self.hidden_dim) for layer_config in self.layer_configs
            ),
        )


class CLIPEncoder(LalamoModule[CLIPEncoderConfig]):
    class_embedding: Float[Array, " channels"]
    position_embeddings: PerView[Float[Array, "positions channels"]]
    pre_norm: Normalization
    layers: tuple[VisionLayer, ...]

    @eqx.filter_jit
    def __call__(
        self,
        patch_tokens: Float[Array, "patches channels"],
        view_kind: ViewKind,
        forward_pass_config: MixerForwardPassConfig,
        *,
        keychain: Keychain,
    ) -> Float[Array, "class_and_patches channels"]:
        embeddings = jnp.concatenate([self.class_embedding[None].astype(patch_tokens.dtype), patch_tokens])
        hidden_states = call_vmapped(
            self.pre_norm,
            embeddings + self.position_embeddings[view_kind].astype(embeddings.dtype),
        )
        num_tokens, _ = hidden_states.shape
        for layer, layer_keychain in zip(self.layers, keychain.split(len(self.layers)), strict=True):
            hidden_states = layer(
                hidden_states,
                None,
                (num_tokens,),
                forward_pass_config,
                keychain=layer_keychain,
            ).outputs
        return hidden_states
