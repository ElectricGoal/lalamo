import json
import math

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from lalamo.initializer import EmptyInitializer
from lalamo.model_import.loaders.vision import _load_sam_layer
from lalamo.model_import.model_configs.huggingface.deepseek_ocr_vision import (
    HFDeepseekOCRCLIPConfig,
    HFDeepseekOCRProcessorConfig,
    HFDeepseekOCRProjectorConfig,
    HFDeepseekOCRSAMConfig,
    HFDeepseekOCRVisionConfig,
    HFDeepseekOCRVisionTowers,
    deepseek_ocr_sam_layer_config,
)
from lalamo.modules.token_mixer import AttentionImplementation, MixerForwardPassConfig
from lalamo.modules.vision import DeepEncoderConfig, DeepSeekOCRPreprocessingConfig, PerView, ViewKind, VisionConfig
from lalamo.utils.parameter_path import ParameterPath
from tests.common import assert_close, tolerance

from .common import keychain, sharding_config, to_jax, to_torch
from .deepseek_ocr_reference import deepencoder_module, preprocessing_functions

VISION_CONFIG = HFDeepseekOCRProcessorConfig(
    candidate_resolutions=((1024, 1024),),
    patch_size=16,
    downsample_ratio=4,
    image_mean=(0.5, 0.5, 0.5),
    image_std=(0.5, 0.5, 0.5),
).to_vision_config(
    HFDeepseekOCRVisionConfig(
        model_name="deeplip_b_l",
        image_size=1024,
        width=HFDeepseekOCRVisionTowers(
            clip=HFDeepseekOCRCLIPConfig(width=1024, layers=24, heads=16, image_size=224, patch_size=14),
            sam=HFDeepseekOCRSAMConfig(
                width=768,
                layers=12,
                heads=12,
                global_attn_indexes=(2, 5, 8, 11),
                downsample_channels=(512, 1024),
            ),
        ),
    ),
    HFDeepseekOCRProjectorConfig(projector_type="linear", input_dim=2048, n_embed=1280),
)
ENCODER_CONFIG = VISION_CONFIG.encoder_config
PREPROCESSING_CONFIG = VISION_CONFIG.preprocessing_config
assert isinstance(ENCODER_CONFIG, DeepEncoderConfig)
assert isinstance(PREPROCESSING_CONFIG, DeepSeekOCRPreprocessingConfig)

# Square, wide, tall, near-tie and extreme aspect ratios on both sides of the 640px no-tiling threshold.
IMAGE_SIZES = [
    (640, 640),
    (641, 300),
    (300, 641),
    (1000, 1000),
    (1600, 1000),
    (1000, 1600),
    (1280, 640),
    (1920, 640),
    (640, 1920),
    (2000, 300),
    (300, 4000),
    (1281, 960),
    (700, 699),
    (3000, 2000),
]


def _random_image(width: int, height: int) -> Image.Image:
    pixels = np.random.default_rng(width * 10_000 + height).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _reference_num_image_tokens(width_in_tiles: int, height_in_tiles: int) -> int:
    # The token layout DeepseekOCRForCausalLM.infer emits for base_size=1024, image_size=640, patch 16, downsample 4.
    num_queries_base = math.ceil((1024 // 16) / 4)
    num_queries = math.ceil((640 // 16) / 4)
    num_tokens = (num_queries_base + 1) * num_queries_base + 1
    if width_in_tiles > 1 or height_in_tiles > 1:
        num_tokens += (num_queries * width_in_tiles + 1) * (num_queries * height_in_tiles)
    return num_tokens


@pytest.mark.parametrize("size", IMAGE_SIZES, ids=[f"{width}x{height}" for width, height in IMAGE_SIZES])
def test_tile_grid_and_token_count_match_reference(size: tuple[int, int]) -> None:
    width, height = size
    tile_grid = PREPROCESSING_CONFIG.tile_grid(width, height, ENCODER_CONFIG.tile_size)
    if width <= 640 and height <= 640:
        reference_grid = (1, 1)
        assert tile_grid is None
    else:
        tiles, reference_grid = preprocessing_functions().dynamic_preprocess(Image.new("RGB", size))
        assert tile_grid is not None
        assert (tile_grid.width_in_tiles, tile_grid.height_in_tiles) == reference_grid
        assert tile_grid.num_tiles == len(tiles)
    assert ENCODER_CONFIG.num_image_tokens(tile_grid) == _reference_num_image_tokens(*reference_grid)


def _reference_pixels(image: Image.Image) -> np.ndarray:
    return (np.asarray(image, dtype=np.float32) / 255 - 0.5) / 0.5


@pytest.mark.parametrize("size", [(1600, 1000), (500, 300)], ids=["tiled", "untiled"])
def test_preprocessing_matches_reference(size: tuple[int, int]) -> None:
    image = _random_image(*size)
    views = PREPROCESSING_CONFIG.preprocess(image, ENCODER_CONFIG)
    np.testing.assert_array_equal(
        views.global_view,
        _reference_pixels(ImageOps.pad(image, (1024, 1024), color=(127, 127, 127))),
    )
    if views.tile_grid is None:
        assert views.tiles.shape == (0, 640, 640, 3)
        return
    reference_tiles, _ = preprocessing_functions().dynamic_preprocess(image)
    np.testing.assert_array_equal(views.tiles, np.stack([_reference_pixels(tile) for tile in reference_tiles]))


# Window 4 pads a 10x10 grid to 12x12 and a 6x6 grid to 8x8; the global block's 19-entry tables shrink to 11.
@pytest.mark.parametrize("window_size", [4, None], ids=["windowed", "global"])
@pytest.mark.parametrize("view_kind", list(ViewKind))
def test_sam_layer_matches_reference(window_size: int | None, view_kind: ViewKind) -> None:
    grid_sides = PerView(global_view=10, tile_view=6)
    torch.manual_seed(0)
    reference = (
        deepencoder_module()
        .Block(
            dim=32,
            num_heads=2,
            mlp_ratio=4.0,
            norm_layer=torch.nn.LayerNorm,
            use_rel_pos=True,
            window_size=window_size or 0,
            input_size=(grid_sides.global_view, grid_sides.global_view),
        )
        .eval()
    )
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)
    layer = _load_sam_layer(
        deepseek_ocr_sam_layer_config(32, 2, window_size).init(
            EmptyInitializer(default_dtype=jnp.float32, sharding_config=sharding_config()),
            32,
            128,
            grid_sides,
        ),
        {f"block.{name}": to_jax(tensor) for name, tensor in reference.state_dict().items()},
        ParameterPath("block"),
    )
    side = grid_sides[view_kind]
    inputs = to_jax(torch.randn(side, side, 32))
    result = layer(
        inputs,
        view_kind,
        MixerForwardPassConfig(attention_implementation=AttentionImplementation.XLA),
        keychain=keychain(),
    )
    with torch.no_grad():
        (expected,) = reference(to_torch(inputs)[None])
    with tolerance(atol=1e-4, rtol=1e-4):
        assert_close(result=result, reference=to_jax(expected), operation_name="SAM layer")


def test_vision_config_round_trips_through_json() -> None:
    serialized = json.loads(json.dumps(VISION_CONFIG.to_json()))
    assert serialized["encoder_config"]["type"] == "DeepEncoderConfig"
    assert serialized["preprocessing_config"]["type"] == "DeepSeekOCRPreprocessingConfig"
    assert VisionConfig.from_json(serialized) == VISION_CONFIG
