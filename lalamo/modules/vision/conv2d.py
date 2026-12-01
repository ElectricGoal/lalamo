from dataclasses import dataclass

from jax import lax
from jaxtyping import Array, Float

from lalamo.initializer import Initializer
from lalamo.module import LalamoConfig, LalamoModule

__all__ = [
    "Conv2d",
    "Conv2dConfig",
]


@dataclass(frozen=True)
class Conv2dConfig(LalamoConfig):
    """A square 2D convolution with symmetric zero padding; kernels are stored in torch's OIHW layout."""

    kernel_size: int
    stride: int
    padding: int
    has_biases: bool

    def output_size(self, input_size: int) -> int:
        return (input_size + 2 * self.padding - self.kernel_size) // self.stride + 1

    def init(self, initializer: Initializer, in_channels: int, out_channels: int) -> "Conv2d":
        if self.has_biases:
            biases = initializer.zeros((out_channels,))
        else:
            biases = None
        return Conv2d(
            config=self,
            sharding_config=initializer.sharding_config,
            weights=initializer.normal(0.02, (out_channels, in_channels, self.kernel_size, self.kernel_size)),
            biases=biases,
        )


class Conv2d(LalamoModule[Conv2dConfig]):
    weights: Float[Array, "out_channels in_channels kernel_height kernel_width"]
    biases: Float[Array, " out_channels"] | None

    def __call__(
        self, inputs: Float[Array, "height width in_channels"]
    ) -> Float[Array, "out_height out_width out_channels"]:
        padding = self.config.padding
        (outputs,) = lax.conv_general_dilated(
            inputs[None].astype(self.weights.dtype),
            self.weights,
            window_strides=(self.config.stride, self.config.stride),
            padding=((padding, padding), (padding, padding)),
            dimension_numbers=("NHWC", "OIHW", "NHWC"),
        )
        if self.biases is not None:
            outputs = outputs + self.biases.astype(outputs.dtype)
        return outputs
