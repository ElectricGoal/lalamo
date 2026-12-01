"""Comparison of lalamo's DeepEncoder against DeepSeek-OCR's own deepencoder.py, in float32, on the real weights."""

import gc
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import torch
from einops import rearrange
from jaxtyping import Array
from PIL import Image, ImageOps
from safetensors import safe_open

from lalamo.initializer import EmptyInitializer
from lalamo.model_import.loaders.vision import load_deepseek_ocr_vision_encoder
from lalamo.model_import.model_configs.huggingface.deepseek_ocr import HFDeepseekOCRConfig
from lalamo.model_import.origins import FileSpec, HuggingFaceOrigin, hf_resolve_weights
from lalamo.module import Keychain
from lalamo.modules.token_mixer import AttentionImplementation, MixerForwardPassConfig
from lalamo.modules.vision import DeepEncoder, DeepEncoderConfig, DeepSeekOCRPreprocessingConfig, ViewKind
from lalamo.weight_matrix import MatmulConfig
from tests.tracer.tracer import _tracer_sharding_config, configure_precision_for_tests
from tests.tracer.tracer_vision import _match, synthetic_image
from tests.unit.modules.vision.common import to_jax, to_torch
from tests.unit.modules.vision.deepseek_ocr_reference import (
    DEEPSEEK_OCR_REPO,
    deepencoder_module,
    preprocessing_functions,
)

__all__ = ["run_deepseek_ocr_vision_tracer"]


@dataclass(frozen=True)
class _ReferenceEncoder:
    sam: torch.nn.Module
    clip: torch.nn.Module
    projector: torch.nn.Module
    image_newline: torch.Tensor
    view_separator: torch.Tensor

    def features(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """SAM, CLIP and projected features of a batch of views, as DeepseekOCRModel.forward computes them."""
        sam_features = self.sam(pixels)
        clip_features = self.clip(pixels, sam_features)
        fused = torch.cat((clip_features[:, 1:], sam_features.flatten(2).permute(0, 2, 1)), dim=-1)
        return sam_features, clip_features, self.projector(fused)

    def image_embeddings(self, image: Image.Image) -> torch.Tensor:
        """DeepseekOCRForCausalLM.infer's preprocessing followed by DeepseekOCRModel.forward's layout."""

        def to_pixels(view: Image.Image) -> torch.Tensor:
            # torchvision's ToTensor followed by Normalize(0.5, 0.5).
            return (torch.from_numpy(np.asarray(view)).permute(2, 0, 1).float().div(255) - 0.5) / 0.5

        tiles, (width_crop_num, height_crop_num) = preprocessing_functions().dynamic_preprocess(image)
        global_view = ImageOps.pad(image, (1024, 1024), color=(127, 127, 127))
        *_, global_features = self.features(to_pixels(global_view)[None])
        *_, local_features = self.features(torch.stack([to_pixels(tile) for tile in tiles]))

        _, hw, n_dim = global_features.shape
        h = w = int(hw**0.5)
        _, hw2, n_dim2 = local_features.shape
        h2 = w2 = int(hw2**0.5)
        global_features = global_features.view(h, w, n_dim)
        global_features = torch.cat([global_features, self.image_newline[None, None, :].expand(h, 1, n_dim)], dim=1)
        global_features = global_features.view(-1, n_dim)
        local_features = (
            local_features.view(height_crop_num, width_crop_num, h2, w2, n_dim2)
            .permute(0, 2, 1, 3, 4)
            .reshape(height_crop_num * h2, width_crop_num * w2, n_dim2)
        )
        local_features = torch.cat(
            [local_features, self.image_newline[None, None, :].expand(height_crop_num * h2, 1, n_dim2)],
            dim=1,
        )
        local_features = local_features.view(-1, n_dim2)
        return torch.cat([local_features, global_features, self.view_separator[None, :]], dim=0)


def _load_vision_weights() -> dict[str, torch.Tensor]:
    prefixes = ("model.sam_model.", "model.vision_model.", "model.projector.", "model.image_newline", "model.view_")
    weights: dict[str, torch.Tensor] = {}
    for path in hf_resolve_weights(DEEPSEEK_OCR_REPO, ".safetensors"):
        with safe_open(path, framework="pt") as shard:
            weights |= {key: shard.get_tensor(key).float() for key in shard.keys() if key.startswith(prefixes)}  # noqa: SIM118
    return weights


def _submodule_state(weights: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    return {key.removeprefix(prefix): tensor for key, tensor in weights.items() if key.startswith(prefix)}


def _reference_encoder(weights: dict[str, torch.Tensor]) -> _ReferenceEncoder:
    module = deepencoder_module()
    sam = module.build_sam_vit_b()
    sam.load_state_dict(_submodule_state(weights, "model.sam_model."), strict=True)
    clip = module.build_clip_l()
    missing, unexpected = clip.load_state_dict(_submodule_state(weights, "model.vision_model."), strict=False)
    assert (missing, unexpected) == (["embeddings.position_ids"], []), (missing, unexpected)
    projector = module.MlpProjector(module.adict(projector_type="linear", input_dim=2048, n_embed=1280))
    projector.load_state_dict(_submodule_state(weights, "model.projector."), strict=True)
    return _ReferenceEncoder(
        sam=sam.eval(),
        clip=clip.eval(),
        projector=projector.eval(),
        image_newline=weights["model.image_newline"],
        view_separator=weights["model.view_seperator"],
    )


def _relative_rms(result: Array, reference: torch.Tensor) -> float:
    reference_array = to_jax(reference)
    error = jnp.sqrt(jnp.mean(jnp.square(result.astype(jnp.float32) - reference_array)))
    return float(error / jnp.sqrt(jnp.mean(jnp.square(reference_array))))


def _compare(result: Array, reference: torch.Tensor, name: str) -> None:
    print(f"{name}: relative RMS error {_relative_rms(result, reference):.2e}")
    _match(result, reference, name)


def _match_view(
    encoder: DeepEncoder,
    reference: _ReferenceEncoder,
    pixels: Array,
    view_kind: ViewKind,
    forward_pass_config: MixerForwardPassConfig,
    keychain: Keychain,
) -> None:
    reference_sam, reference_clip, reference_projected = reference.features(
        rearrange(to_torch(pixels), "height width channels -> 1 channels height width"),
    )
    reference_patch_tokens = rearrange(reference_sam, "1 channels rows cols -> (rows cols) channels")
    _compare(
        rearrange(
            encoder.sam(pixels, view_kind, forward_pass_config, keychain=keychain), "rows cols c -> (rows cols) c"
        ),
        reference_patch_tokens,
        f"{view_kind} view SAM",
    )
    _compare(
        encoder.clip(to_jax(reference_patch_tokens), view_kind, forward_pass_config, keychain=keychain),
        reference_clip[0],
        f"{view_kind} view CLIP",
    )
    _compare(
        encoder.encode_view(pixels, view_kind, forward_pass_config, keychain=keychain),
        reference_projected[0],
        f"{view_kind} view projector",
    )


def run_deepseek_ocr_vision_tracer(image_size: tuple[int, int] = (1600, 1000)) -> None:
    configure_precision_for_tests()
    sharding_config = _tracer_sharding_config()
    origin = HuggingFaceOrigin(DEEPSEEK_OCR_REPO)
    vision_config = HFDeepseekOCRConfig.from_json(origin.resolve_file(FileSpec("config.json"))).to_vision_config(
        origin
    )
    encoder_config = vision_config.encoder_config
    preprocessing_config = vision_config.preprocessing_config
    assert isinstance(encoder_config, DeepEncoderConfig)
    assert isinstance(preprocessing_config, DeepSeekOCRPreprocessingConfig)

    weights = _load_vision_weights()
    reference = _reference_encoder(weights)
    encoder = load_deepseek_ocr_vision_encoder(
        encoder_config.init(EmptyInitializer(jnp.float32, sharding_config)),
        {name: to_jax(tensor) for name, tensor in weights.items()},
    )
    image = synthetic_image(*image_size, seed=0)
    views = preprocessing_config.preprocess(image, encoder_config)
    assert views.tile_grid is not None, "The tracer image must exercise the tiled layout."
    forward_pass_config = MixerForwardPassConfig(
        attention_implementation=AttentionImplementation.XLA,
        matmul_config=MatmulConfig.for_tracer_tests(),
    )
    keychain = Keychain.init(0, sharding_config=sharding_config)
    try:
        with torch.no_grad():
            _match_view(
                encoder, reference, jnp.asarray(views.global_view), ViewKind.GLOBAL, forward_pass_config, keychain
            )
            _match_view(encoder, reference, jnp.asarray(views.tiles[0]), ViewKind.TILE, forward_pass_config, keychain)
            embeddings = encoder(views, forward_pass_config, keychain=keychain)
            assert embeddings.shape == (encoder_config.num_image_tokens(views.tile_grid), encoder_config.output_dim)
            _compare(embeddings, reference.image_embeddings(image), "Assembled image embeddings")
    finally:
        del encoder, reference, weights
        gc.collect()
        jax.clear_caches()
