from abc import abstractmethod
from dataclasses import dataclass

from lalamo.initializer import Initializer
from lalamo.module import LalamoConfig, LalamoModule
from lalamo.utils.registry_abc import RegistryABC

__all__ = [
    "VisionConfig",
    "VisionEncoderBase",
]


class VisionEncoderBase[ConfigT: LalamoConfig](LalamoModule[ConfigT]):
    pass


@dataclass(frozen=True)
class VisionConfig(LalamoConfig, RegistryABC):
    """One variant per model family, each pairing its own encoder and preprocessing configs."""

    @abstractmethod
    def init_encoder(self, initializer: Initializer) -> VisionEncoderBase: ...
