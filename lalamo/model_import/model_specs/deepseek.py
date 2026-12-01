from lalamo.model_import.model_configs import HFDeepseekOCRConfig, HFQwen2Config
from lalamo.model_import.model_spec import ConfigMap, LanguageModelSpec
from lalamo.model_import.origins import HuggingFaceOrigin
from lalamo.models.chat_codec import THINKING_RESPONSE_FORMAT
from lalamo.models.language_model import GenerationConfig

__all__ = ["DEEPSEEK_MODELS"]

# DeepSeek-OCR ships no chat template; its "plain" conversation format emits BOS followed by the user prompt only.
_DEEPSEEK_OCR_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}"
    "{{ message['content'] | trim }}{% endif %}{% endfor %}"
)

DEEPSEEK_MODELS = [
    LanguageModelSpec(
        vendor="DeepSeek",
        family="R1-Distill-Qwen",
        name="DeepSeek-R1-Distill-Qwen-1.5B",
        size="1.5B",
        origin=HuggingFaceOrigin(repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
        config_type=HFQwen2Config,
        response_format=THINKING_RESPONSE_FORMAT,
    ),
    LanguageModelSpec(
        vendor="DeepSeek",
        family="DeepSeek-OCR",
        name="DeepSeek-OCR",
        size="3B",
        origin=HuggingFaceOrigin(repo="deepseek-ai/DeepSeek-OCR"),
        config_type=HFDeepseekOCRConfig,
        configs=ConfigMap(
            generation_config=GenerationConfig(temperature=0.0),
            chat_template=_DEEPSEEK_OCR_CHAT_TEMPLATE,
        ),
    ),
]
