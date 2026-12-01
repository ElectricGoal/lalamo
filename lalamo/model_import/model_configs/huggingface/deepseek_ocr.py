from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from cattrs.gen import make_dict_structure_fn, override

from lalamo.model_import.origins import FileSpec, Origin
from lalamo.modules import AdditiveResidualConfig, SublayerConfig
from lalamo.modules.activations import SiLU
from lalamo.modules.decoder import DecoderConfig
from lalamo.modules.embedding import UntiedEmbeddingConfig
from lalamo.modules.linear import LinearConfig
from lalamo.modules.mlp import DenseMLPConfig, MixtureOfExpertsConfig, UnnormalizedSoftmaxRouting
from lalamo.modules.normalization import NormalizationConfig, UpcastMode
from lalamo.modules.rope import UnscaledRoPEConfig
from lalamo.modules.token_mixers.attention import AttentionConfig
from lalamo.modules.transformer import TransformerConfig
from lalamo.modules.transformer_layer import TransformerLayerConfig
from lalamo.modules.vision import DeepSeekOCRVisionConfig

from .common import HuggingFaceLMConfig
from .deepseek_ocr_vision import (
    HFDeepseekOCRProcessorConfig,
    HFDeepseekOCRProjectorConfig,
    HFDeepseekOCRVisionConfig,
    HFDeepseekOCRVisionTowers,
)

__all__ = ["HFDeepseekOCRConfig"]

HuggingFaceLMConfig._converter.register_structure_hook(  # noqa: SLF001
    HFDeepseekOCRVisionTowers,
    make_dict_structure_fn(
        HFDeepseekOCRVisionTowers,
        HuggingFaceLMConfig._converter,  # noqa: SLF001
        clip=override(rename="clip-l-14-224"),
        sam=override(rename="sam_vit_b"),
    ),
)


@dataclass(frozen=True)
class HFDeepseekOCRConfig(HuggingFaceLMConfig):
    # The language config is duplicated at the top level of DeepSeek-OCR's config.json.
    architectures: list[Literal["DeepseekOCRForCausalLM"]]
    model_type: Literal["deepseek_vl_v2"]
    torch_dtype: Literal["bfloat16"]
    bos_token_id: int
    eos_token_id: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    max_position_embeddings: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    vocab_size: int
    first_k_dense_replace: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    n_group: Literal[1]
    topk_group: Literal[1]
    topk_method: Literal["greedy"]
    use_mla: Literal[False]
    vision_config: HFDeepseekOCRVisionConfig
    projector_config: HFDeepseekOCRProjectorConfig

    def to_vision_config(self, origin: Origin) -> DeepSeekOCRVisionConfig:
        if self.projector_config.n_embed != self.hidden_size:
            raise ValueError("Image embeddings must match the decoder width.")
        return HFDeepseekOCRProcessorConfig.from_json(
            origin.resolve_file(FileSpec("processor_config.json")),
        ).to_vision_config(self.vision_config, self.projector_config)

    def to_decoder_config(self, metadata_dict: Mapping[str, str]) -> DecoderConfig:  # noqa: ARG002
        # Remaining DeepseekV2Config defaults: rope_theta=1e4 without scaling, rms_norm_eps=1e-6, softmax scoring,
        # norm_topk_prob=False, routed_scaling_factor=1.0, untied lm_head, no attention biases.
        head_dim = self.hidden_size // self.num_attention_heads
        linear_config = LinearConfig()
        norm_config = NormalizationConfig(
            epsilon=1e-6,
            scale_offset=None,
            upcast_mode=UpcastMode.ONLY_NORMALIZATION,
            subtract_mean=False,
        )
        attention_config = AttentionConfig(
            qkvg_projection_config=linear_config,
            out_projection_config=linear_config,
            query_norm_config=None,
            key_norm_config=None,
            num_heads=self.num_attention_heads,
            num_groups=self.num_key_value_heads,
            head_dim=head_dim,
            is_causal=True,
            scale=None,
            sliding_window_size=None,
            logit_soft_cap=None,
            has_sinks=False,
            has_qkvg_biases=False,
            has_out_biases=False,
        )
        dense_config = DenseMLPConfig(
            linear_config=linear_config,
            activation=SiLU(),
            has_up_biases=False,
            has_down_biases=False,
            up_clipping=None,
            gate_clipping=None,
        )
        moe_config = MixtureOfExpertsConfig(
            expert_config=dense_config,
            router_config=linear_config,
            routing_function=UnnormalizedSoftmaxRouting(),
            num_routed_experts=self.n_routed_experts,
            num_active_routed_experts=self.num_experts_per_tok,
            router_has_biases=False,
            num_shared_experts=self.n_shared_experts,
            expert_hidden_dim=self.moe_intermediate_size,
        )
        rope_config = UnscaledRoPEConfig(
            base=10000.0,
            max_sequence_length=self.max_position_embeddings,
            head_dim=head_dim,
        )
        layer_configs = tuple(
            TransformerLayerConfig(
                mixer=SublayerConfig.pre_norm(norm_config, attention_config),
                mlp=SublayerConfig.pre_norm(
                    norm_config,
                    dense_config if layer_index < self.first_k_dense_replace else moe_config,
                ),
                rope_config=rope_config,
            )
            for layer_index in range(self.num_hidden_layers)
        )
        return DecoderConfig(
            embedding_config=UntiedEmbeddingConfig(input_scale=None, logit_soft_cap=None),
            transformer_config=TransformerConfig(
                residual_config=AdditiveResidualConfig(),
                layer_configs=layer_configs,
                output_norm_config=norm_config,
                model_dim=self.hidden_size,
                hidden_dim=self.intermediate_size,
            ),
            vocab_size=self.vocab_size,
        )
