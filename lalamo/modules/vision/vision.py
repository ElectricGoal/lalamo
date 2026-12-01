from abc import abstractmethod
from dataclasses import dataclass

from lalamo.initializer import Initializer
from lalamo.module import LalamoConfig, LalamoModule
from lalamo.utils.registry_abc import RegistryABC

__all__ = [
    "ImagePreprocessingConfigBase",
    "VisionConfig",
    "VisionEncoderBase",
    "VisionEncoderConfigBase",
]


@dataclass(frozen=True)
class VisionEncoderConfigBase(LalamoConfig, RegistryABC):
    @abstractmethod
    def init(self, initializer: Initializer) -> "VisionEncoderBase": ...


class VisionEncoderBase[ConfigT: VisionEncoderConfigBase](LalamoModule[ConfigT]):
    pass


@dataclass(frozen=True)
class ImagePreprocessingConfigBase(LalamoConfig, RegistryABC):
    pass


@dataclass(frozen=True)
class VisionConfig(LalamoConfig):
    encoder_config: VisionEncoderConfigBase
    preprocessing_config: ImagePreprocessingConfigBase
