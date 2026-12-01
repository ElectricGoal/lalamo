import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, Self

import cattrs

from lalamo.modules.activations import GELU, SiLU
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import UngatedMLPConfig
from lalamo.modules.normalization import NormalizationConfig, UpcastMode
from lalamo.modules.token_mixers.attention import AttentionConfig
from lalamo.modules.vision import (
    CLIPEncoderConfig,
    Conv2dConfig,
    DeepEncoderConfig,
    DeepSeekOCRPreprocessingConfig,
    DeepSeekOCRVisionConfig,
    SAMEncoderConfig,
    SAMLayerConfig,
    VisionLayerConfig,
)

__all__ = [
    "HFDeepseekOCRProcessorConfig",
    "HFDeepseekOCRProjectorConfig",
    "HFDeepseekOCRVisionConfig",
    "deepseek_ocr_sam_layer_config",
]


def _layer_norm_config(epsilon: float) -> NormalizationConfig:
    # torch.nn.LayerNorm: mean-centred with learned scale and bias.
    return NormalizationConfig(
        epsilon=epsilon,
        scale_offset=None,
        upcast_mode=UpcastMode.FULL_LAYER,
        subtract_mean=True,
        has_biases=True,
    )


def _attention_config(width: int, num_heads: int) -> AttentionConfig:
    linear_config = LinearConfig()
    return AttentionConfig(
        qkvg_projection_config=linear_config,
        out_projection_config=linear_config,
        query_norm_config=None,
        key_norm_config=None,
        num_heads=num_heads,
        num_groups=num_heads,
        head_dim=width // num_heads,
        is_causal=False,
        scale=None,
        sliding_window_size=None,
        logit_soft_cap=None,
        has_sinks=False,
        has_qkvg_biases=True,
        has_out_biases=True,
    )


def deepseek_ocr_sam_layer_config(width: int, num_heads: int, window_size: int | None) -> SAMLayerConfig:
    layer_norm_config = _layer_norm_config(1e-6)
    return SAMLayerConfig(
        pre_attention_norm_config=layer_norm_config,
        attention_config=_attention_config(width, num_heads),
        pre_mlp_norm_config=layer_norm_config,
        mlp_config=UngatedMLPConfig(
            linear_config=LinearConfig(),
            activation=GELU(approximate=False),
            has_up_biases=True,
            has_down_biases=True,
        ),
        window_size=window_size,
    )


@dataclass(frozen=True)
class HFDeepseekOCRSAMConfig:
    width: Literal[768]
    layers: Literal[12]
    heads: Literal[12]
    global_attn_indexes: tuple[int, ...]
    downsample_channels: tuple[int, ...]

    def __post_init__(self) -> None:
        # build_sam_vit_b ignores config.json, so the declared layout must match what it hardcodes.
        if (self.global_attn_indexes, self.downsample_channels) != ((2, 5, 8, 11), (512, 1024)):
            raise ValueError("config.json disagrees with the SAM layout that deepencoder.py hardcodes.")

    def to_sam_encoder_config(self) -> SAMEncoderConfig:
        # deepencoder.py hardcodes 16px patches, 14-patch windows, a 4x MLP, and a 256-wide neck.
        patch_size = 16
        layer_norm_2d_config = _layer_norm_config(1e-6)
        downsample_config = Conv2dConfig(kernel_size=3, stride=2, padding=1, has_biases=False)
        return SAMEncoderConfig(
            patch_embedding_config=Conv2dConfig(
                kernel_size=patch_size,
                stride=patch_size,
                padding=0,
                has_biases=True,
            ),
            layer_configs=tuple(
                deepseek_ocr_sam_layer_config(
                    self.width,
                    self.heads,
                    None if index in self.global_attn_indexes else 14,
                )
                for index in range(self.layers)
            ),
            neck_projection_config=Conv2dConfig(kernel_size=1, stride=1, padding=0, has_biases=False),
            neck_conv_config=Conv2dConfig(kernel_size=3, stride=1, padding=1, has_biases=False),
            neck_norm_config=layer_norm_2d_config,
            downsample_configs=(downsample_config,) * len(self.downsample_channels),
            in_channels=3,
            model_dim=self.width,
            hidden_dim=self.width * 4,
            neck_dim=256,
            downsample_dims=self.downsample_channels,
        )


@dataclass(frozen=True)
class HFDeepseekOCRCLIPConfig:
    width: Literal[1024]
    layers: Literal[24]
    heads: Literal[16]
    image_size: Literal[224]
    patch_size: Literal[14]

    def to_clip_encoder_config(self) -> CLIPEncoderConfig:
        layer_norm_config = _layer_norm_config(1e-5)
        layer_config = VisionLayerConfig(
            pre_attention_norm_config=layer_norm_config,
            attention_config=_attention_config(self.width, self.heads),
            pre_mlp_norm_config=layer_norm_config,
            # quick_gelu: x * sigmoid(1.702 * x).
            mlp_config=UngatedMLPConfig(
                linear_config=LinearConfig(),
                activation=SiLU(alpha=1.702),
                has_up_biases=True,
                has_down_biases=True,
            ),
        )
        return CLIPEncoderConfig(
            pre_norm_config=layer_norm_config,
            layer_configs=(layer_config,) * self.layers,
            model_dim=self.width,
            # vit_model_cfg.ffn_hidden_size in deepencoder.py.
            hidden_dim=4096,
        )


@dataclass(frozen=True)
class HFDeepseekOCRVisionTowers:
    clip: HFDeepseekOCRCLIPConfig
    sam: HFDeepseekOCRSAMConfig


@dataclass(frozen=True)
class HFDeepseekOCRVisionConfig:
    """The ``vision_config`` block of DeepSeek-OCR's ``config.json``."""

    model_name: Literal["deeplip_b_l"]
    image_size: int
    width: HFDeepseekOCRVisionTowers


@dataclass(frozen=True)
class HFDeepseekOCRProjectorConfig:
    projector_type: Literal["linear"]
    input_dim: int
    n_embed: int


@dataclass(frozen=True)
class HFDeepseekOCRProcessorConfig:
    """``processor_config.json``."""

    _converter: ClassVar[cattrs.Converter] = cattrs.Converter()

    candidate_resolutions: tuple[tuple[int, int], ...]
    patch_size: int
    downsample_ratio: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @classmethod
    def from_json(cls, json_path: Path | str) -> Self:
        with Path(json_path).open() as config_file:
            return cls._converter.structure(json.load(config_file), cls)

    def to_vision_config(
        self,
        vision_config: HFDeepseekOCRVisionConfig,
        projector_config: HFDeepseekOCRProjectorConfig,
    ) -> DeepSeekOCRVisionConfig:
        sam_config = vision_config.width.sam.to_sam_encoder_config()
        clip_config = vision_config.width.clip.to_clip_encoder_config()
        if self.candidate_resolutions != ((vision_config.image_size, vision_config.image_size),):
            raise ValueError("Only a single square global view resolution is supported.")
        if (self.patch_size, self.downsample_ratio) != (
            sam_config.patch_embedding_config.stride,
            2 ** len(sam_config.downsample_dims),
        ):
            raise ValueError("Processor and SAM disagree on the patch grid.")
        if projector_config.input_dim != clip_config.model_dim + sam_config.output_dim:
            raise ValueError("The projector must consume concatenated CLIP and SAM features.")
        return DeepSeekOCRVisionConfig(
            encoder_config=DeepEncoderConfig(
                sam_config=sam_config,
                clip_config=clip_config,
                projector_config=LinearConfig(),
                global_view_size=vision_config.image_size,
                # The default "Gundam" mode of DeepseekOCRForCausalLM.infer: 640px tiles, 2 to 9 of them.
                tile_size=640,
                output_dim=projector_config.n_embed,
            ),
            preprocessing_config=DeepSeekOCRPreprocessingConfig(
                image_mean=self.image_mean,
                image_std=self.image_std,
                min_tiles=2,
                max_tiles=9,
            ),
        )
