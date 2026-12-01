import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from einops import rearrange
from jaxtyping import Float
from PIL import Image, ImageOps

from lalamo.initializer import Initializer
from lalamo.module import LalamoConfig

from .deep_encoder import DeepEncoder, DeepEncoderConfig
from .views import DeepSeekOCRViews, TileGrid
from .vision import VisionConfig

__all__ = ["DeepSeekOCRPreprocessingConfig", "DeepSeekOCRVisionConfig"]


@dataclass(frozen=True)
class DeepSeekOCRPreprocessingConfig(LalamoConfig):
    """A Pillow/NumPy port of DeepSeek-OCR's default "Gundam" pipeline: a padded global view plus matched tiles."""

    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    min_tiles: int
    max_tiles: int

    def tile_grid(self, width: int, height: int, tile_size: int) -> TileGrid | None:
        """HF's ``dynamic_preprocess`` grid choice; images that fit in one tile get no tiles at all."""
        if width <= tile_size and height <= tile_size:
            return None
        candidates = sorted(
            {
                (columns, rows)
                for columns, rows in product(range(1, self.max_tiles + 1), repeat=2)
                if self.min_tiles <= columns * rows <= self.max_tiles
            },
            key=lambda grid: grid[0] * grid[1],
        )
        aspect_ratio = width / height
        best_grid, best_difference = (1, 1), math.inf
        for columns, rows in candidates:
            difference = abs(aspect_ratio - columns / rows)
            if difference < best_difference:
                best_grid, best_difference = (columns, rows), difference
            elif difference == best_difference and width * height > 0.5 * tile_size**2 * columns * rows:
                best_grid = (columns, rows)
        width_in_tiles, height_in_tiles = best_grid
        return TileGrid(width_in_tiles=width_in_tiles, height_in_tiles=height_in_tiles)

    def _normalize(self, image: Image.Image) -> Float[np.ndarray, "height width channels"]:
        mean = np.asarray(self.image_mean, dtype=np.float32)
        std = np.asarray(self.image_std, dtype=np.float32)
        return (np.asarray(image, dtype=np.float32) / 255 - mean) / std

    def preprocess(self, image: Image.Image, encoder_config: DeepEncoderConfig) -> DeepSeekOCRViews:
        width, height = image.size
        if min(width, height) < 1:
            raise ValueError(f"Cannot preprocess an empty {width}x{height} image.")
        # HF converts without compositing alpha onto a background.
        rgb_image = image.convert("RGB")
        global_view = ImageOps.pad(
            rgb_image,
            (encoder_config.global_view_size, encoder_config.global_view_size),
            color=tuple(int(channel_mean * 255) for channel_mean in self.image_mean),
        )
        tile_size = encoder_config.tile_size
        tile_grid = self.tile_grid(width, height, tile_size)
        if tile_grid is None:
            tiles = np.zeros((0, tile_size, tile_size, 3), dtype=np.float32)
        else:
            resized = rgb_image.resize(
                (tile_size * tile_grid.width_in_tiles, tile_size * tile_grid.height_in_tiles),
                resample=Image.Resampling.BICUBIC,
            )
            tiles = rearrange(
                self._normalize(resized),
                "(tile_row height) (tile_col width) channels -> (tile_row tile_col) height width channels",
                height=tile_size,
                width=tile_size,
            )
        return DeepSeekOCRViews(global_view=self._normalize(global_view), tiles=tiles, tile_grid=tile_grid)


@dataclass(frozen=True)
class DeepSeekOCRVisionConfig(VisionConfig):
    encoder_config: DeepEncoderConfig
    preprocessing_config: DeepSeekOCRPreprocessingConfig

    def init_encoder(self, initializer: Initializer) -> DeepEncoder:
        return self.encoder_config.init(initializer)

    def preprocess(self, image: Image.Image) -> DeepSeekOCRViews:
        return self.preprocessing_config.preprocess(image, self.encoder_config)
