from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import equinox as eqx
import numpy as np
from jaxtyping import Float

__all__ = [
    "DeepSeekOCRViews",
    "PerView",
    "TileGrid",
    "ViewKind",
]


class ViewKind(StrEnum):
    """DeepEncoder sees an image as one padded global view plus, for large images, a grid of fixed-size tiles."""

    GLOBAL = "global"
    TILE = "tile"


class PerView[T](eqx.Module):
    """One value per view kind; resolution-dependent tables are stored this way so no runtime resizing is needed."""

    global_view: T
    tile_view: T

    @staticmethod
    def build[U](make: Callable[[ViewKind], U]) -> "PerView[U]":
        return PerView(global_view=make(ViewKind.GLOBAL), tile_view=make(ViewKind.TILE))

    def __getitem__(self, view_kind: ViewKind) -> T:
        match view_kind:
            case ViewKind.GLOBAL:
                return self.global_view
            case ViewKind.TILE:
                return self.tile_view


@dataclass(frozen=True)
class TileGrid:
    width_in_tiles: int
    height_in_tiles: int

    def __post_init__(self) -> None:
        if min(self.width_in_tiles, self.height_in_tiles) < 1:
            raise ValueError(f"Tile grid dimensions must be positive, got {self}.")

    @property
    def num_tiles(self) -> int:
        return self.width_in_tiles * self.height_in_tiles


@dataclass(frozen=True)
class DeepSeekOCRViews:
    """Normalized pixels of one image: the padded global view and its tiles in row-major order."""

    global_view: Float[np.ndarray, "height width channels"]
    tiles: Float[np.ndarray, "tiles tile_height tile_width channels"]
    tile_grid: TileGrid | None

    def __post_init__(self) -> None:
        num_tiles, *_ = self.tiles.shape
        if self.tile_grid is None:
            expected_tiles = 0
        else:
            expected_tiles = self.tile_grid.num_tiles
        if num_tiles != expected_tiles:
            raise ValueError(f"Expected {expected_tiles} tiles for grid {self.tile_grid}, got {num_tiles}.")
