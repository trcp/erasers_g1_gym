"""YAML 設定に従う地形を Plane 上に生成する API．"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import genesis as gs
import numpy as np
import yaml


class TerrainGenerator:
    """基底 Plane 上に地形タイルを配置する．

    Parameters
    ----------
    scene : genesis.Scene
        地形を追加するビルド前の Scene．
    grid_size : list of int, optional
        X，Y 方向のタイル数．既定値は [3, 3]．入力リストはコピーする．
    cell_size : float, optional
        正方形タイルの一辺 [m]．既定値は 3.0．

    Notes
    -----
    load_config の寸法は初期化引数より優先する．地形全体は XY 原点を中心に配置する．
    共通 resolution は最終格子の分割数，地形別 resolution は粗い生成格子の分割数．
    flat_late は 0～1 の確率であり，0.5 は各タイルを独立に50%の確率で平坦にする．
    平坦タイル数は生成ごとに変動する．0 は全て非平坦，1 は全て平坦になる．
    平坦タイルは flat_terrain 相当の高さ配列を Plane より 0.005 m 下に置く．
    地形個別の最大高さは共通 max_height 以下とする．外周接続帯や障害物間など，
    結合後に高さ 0 m となる格子点も Plane より 0.005 m 下へ配置する．
    正の高さにある踏面・頂上は変更しない．
    通常の標準出力は行わず，寸法補正時のみ標準エラーへ英語の CAUTION を出力する．
    https://genesis-world.readthedocs.io/en/v1.4.5/user_guide/physics/terrain.html
    """

    _VERTICAL_SCALE = 0.005
    _FIELDS = {
        "pyramid_stairs_terrain": {"steps"},
        "pyramid_sloped_terrain": {"slope", "profile"},
        "random_uniform_terrain": {"min_height", "max_height", "height_step", "resolution"},
        "discrete_obstacles_terrain": {
            "num_obstacles", "min_height", "max_height", "height_step", "resolution",
        },
        "wave_terrain": {"num_waves", "amplitude", "px", "py"},
        "stepping_stones_terrain": {
            "stone_size", "distance", "min_height", "max_height", "height_step",
        },
        "fractal_terrain": {"levels", "roughness", "min_height", "max_height"},
    }
    _TERRAIN_TYPES = tuple(_FIELDS)

    def __init__(self, scene: gs.Scene, grid_size: list[int] = [3, 3], cell_size: float = 3.0) -> None:
        self._validate_dimensions(grid_size, cell_size)
        self._scene = scene
        self._grid_size = grid_size.copy()
        self._cell_size = float(cell_size)
        self._common = self._default_common(cell_size)
        self._terrain_parameters, _ = self._validate_terrains(
            {kind: {} for kind in self._TERRAIN_TYPES}, self._common, cell_size,
        )
        self._rng = np.random.default_rng()

    @staticmethod
    def _number(value: object, name: str, minimum: float | None = None) -> float:
        """有限の実数と必要な下限を検証する．"""
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if minimum is not None and value < minimum:
            raise ValueError(f"{name} must be >= {minimum}")
        return float(value)

    @staticmethod
    def _integer(value: object, name: str, minimum: int) -> int:
        """整数と下限を検証する．"""
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
        return value

    @classmethod
    def _validate_dimensions(cls, grid_size: list[int], cell_size: float) -> None:
        """タイル数と寸法を検証する．"""
        if not isinstance(grid_size, list) or len(grid_size) != 2:
            raise ValueError("grid_size must be a list of two positive integers")
        for count in grid_size:
            cls._integer(count, "grid_size", 1)
        if cls._number(cell_size, "cell_size", 0) == 0:
            raise ValueError("cell_size must be positive")

    @staticmethod
    def _default_common(cell_size: float) -> dict:
        """省略された共通設定の既定値を返す．"""
        return {"max_height": cell_size * 0.15, "flat_late": 0.0, "edge_blend_cells": 3, "resolution": 32}

    @classmethod
    def _validate_terrains(cls, terrains: dict, common: dict, cell_size: float) -> tuple[dict, list[str]]:
        """全地形の個別設定を検証し，寸法補正を含む有効設定を作る．"""
        if not isinstance(terrains, dict) or not terrains:
            raise ValueError("terrains must be a non-empty mapping")
        parameters = {}
        cautions = []
        spacing = cell_size / common["resolution"]
        for kind, raw in terrains.items():
            if kind not in cls._FIELDS:
                raise ValueError(f"Unsupported terrain type: {kind!r}")
            values = {} if raw is None else raw
            if not isinstance(values, dict):
                raise ValueError(f"Parameters for {kind} must be a mapping or null")
            unknown = values.keys() - cls._FIELDS[kind]
            if unknown:
                raise ValueError(f"Unsupported parameters for {kind}: {list(unknown)!r}")
            p = {
                "min_height": 0.0, "max_height": common["max_height"],
                "height_step": 0.005, "resolution": common["resolution"],
            }
            if kind == "pyramid_stairs_terrain":
                p.update(steps=5)
            elif kind == "pyramid_sloped_terrain":
                p.update(slope=2 * common["max_height"] / cell_size, profile="linear")
            elif kind == "discrete_obstacles_terrain":
                p.update(num_obstacles=12)
            elif kind == "wave_terrain":
                p.update(num_waves=2, amplitude=common["max_height"], px=0.0, py=0.0)
            elif kind == "stepping_stones_terrain":
                p.update(stone_size=cell_size * 0.17, distance=cell_size * 0.1)
            elif kind == "fractal_terrain":
                p.update(levels=4, roughness=0.5)
            p.update(values)
            for key, value in p.items():
                if key == "profile":
                    if value not in ("linear", "smoothstep", "cosine"):
                        raise ValueError(f"{kind}.profile must be linear, smoothstep, or cosine")
                elif key in ("steps", "num_waves", "levels", "resolution", "num_obstacles"):
                    minimum = 0 if key in ("num_obstacles", "num_waves") else (2 if key == "resolution" else 1)
                    cls._integer(value, f"{kind}.{key}", minimum)
                else:
                    cls._number(value, f"{kind}.{key}", None if key in ("px", "py") else 0.0)
            if p["height_step"] <= 0:
                raise ValueError(f"{kind}.height_step must be positive")
            if not 0 <= p["min_height"] <= p["max_height"] <= common["max_height"]:
                raise ValueError(f"{kind} requires 0 <= min_height <= max_height <= common max_height")
            if kind == "wave_terrain" and p["amplitude"] > common["max_height"]:
                raise ValueError("wave_terrain.amplitude exceeds common max_height")
            if kind == "fractal_terrain" and p["roughness"] > 1:
                raise ValueError("fractal_terrain.roughness must be between 0 and 1")
            if kind == "discrete_obstacles_terrain":
                p["min_size"] = cell_size * 0.1
                p["max_size"] = cell_size * 0.3
                for key in ("min_size", "max_size"):
                    if p[key] < spacing:
                        cautions.append(
                            f"[CAUTION] {kind}.{key}: {p[key]:g} m is below the final grid spacing; "
                            f"using {spacing:g} m"
                        )
                        p[key] = spacing
            if kind == "stepping_stones_terrain":
                for key in ("stone_size", "distance"):
                    if p[key] <= 0:
                        raise ValueError(f"{kind}.{key} must be positive")
                    if p[key] < spacing:
                        cautions.append(
                            f"[CAUTION] {kind}.{key}: {p[key]:g} m is below the final grid spacing; "
                            f"using {spacing:g} m"
                        )
                        p[key] = spacing
                if p["stone_size"] > cell_size:
                    raise ValueError("stone_size must not exceed cell_size")
            parameters[kind] = p
        return parameters, cautions

    def load_config(self, path: str) -> None:
        """YAML の共通設定と地形別設定を検証して反映する．

        Parameters
        ----------
        path : str
            YAML のパス．grid_size，cell_size は初期化引数より優先する．
            共通設定は max_height [m]，flat_late [確率，0～1]，edge_blend_cells [セル数]，
            resolution [最終分割数]．terrains は地形名と個別設定の辞書．

        Returns
        -------
        None
            検証済み設定を保持する．Scene の生成は generate で行う．

        Raises
        ------
        FileNotFoundError
            YAML が存在しない場合．
        yaml.YAMLError
            YAML が不正な場合．
        ValueError
            未対応項目，範囲外の値，または矛盾する設定が指定された場合．

        Notes
        -----
        寸法の省略時は現在値，共通設定の省略時は内部既定値を使用する．
        全検証の成功後に一括反映する．小さすぎる水平寸法は最終格子間隔へ補正し，
        標準エラーへ CAUTION を出力する．YAML ファイルは変更しない．
        height_step は補間・外周接続前の高さ選択の刻み [m]．
        個別 resolution は粗い生成格子の分割数で，最終格子へ双線形補間する．
        slope は無次元の基準勾配，profile は高さ分布を指定する．
        roughness は階層ごとの振幅減衰率 [0, 1]．
        """
        with Path(path).expanduser().open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict):
            raise ValueError("Terrain config must be a mapping")
        allowed = {"grid_size", "cell_size", "terrains", *self._default_common(1.0)}
        unknown = config.keys() - allowed
        if unknown:
            raise ValueError(f"Unsupported terrain config fields: {list(unknown)!r}")
        grid_size = config.get("grid_size", self._grid_size)
        cell_size = config.get("cell_size", self._cell_size)
        self._validate_dimensions(grid_size, cell_size)
        common = self._default_common(cell_size)
        common.update({key: config[key] for key in common if key in config})
        self._number(common["max_height"], "max_height", 0)
        rate = self._number(common["flat_late"], "flat_late", 0)
        if rate > 1:
            raise ValueError("flat_late must be a probability between 0 and 1")
        resolution = self._integer(common["resolution"], "resolution", 2)
        blend = self._integer(common["edge_blend_cells"], "edge_blend_cells", 0)
        if 1 + blend >= resolution / 2:
            raise ValueError("edge_blend_cells leaves no interior terrain; increase resolution")
        terrains = config.get("terrains", {kind: {} for kind in self._TERRAIN_TYPES})
        parameters, cautions = self._validate_terrains(terrains, common, cell_size)
        self._grid_size = grid_size.copy()
        self._cell_size = float(cell_size)
        self._common = common
        self._terrain_parameters = parameters
        for message in cautions:
            print(message, file=sys.stderr)

    @staticmethod
    def _interpolate(grid: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        """粗い格子を指定形状へ双線形補間する．"""
        x = np.linspace(0.0, 1.0, shape[0])
        y = np.linspace(0.0, 1.0, shape[1])
        coarse_x = np.linspace(0.0, 1.0, grid.shape[0])
        coarse_y = np.linspace(0.0, 1.0, grid.shape[1])
        rows = np.stack([np.interp(x, coarse_x, column) for column in grid.T], axis=1)
        return np.stack([np.interp(y, coarse_y, row) for row in rows])

    def _sample_height(self, p: dict, size=None):
        """min_height から height_step 刻みで高さを選ぶ．"""
        steps = math.floor((p["max_height"] - p["min_height"]) / p["height_step"] + 1e-9)
        return p["min_height"] + self._rng.integers(0, steps + 1, size=size) * p["height_step"]

    def _generate_tile(self, kind: str) -> np.ndarray:
        """設定に従う高さ配列を生成し，外周を Plane に接続する．"""
        p = self._terrain_parameters[kind]
        final_resolution = self._common["resolution"]
        resolution = p["resolution"]
        shape = (resolution + 1, resolution + 1)
        x = np.linspace(0.0, self._cell_size, shape[0])[:, None]
        y = np.linspace(0.0, self._cell_size, shape[1])[None, :]
        edge = np.minimum(np.minimum(x, self._cell_size - x), np.minimum(y, self._cell_size - y))
        t = 2 * edge / self._cell_size
        heights = np.zeros(shape)
        if kind == "pyramid_stairs_terrain":
            # 頂上にも踏面幅を割り当て，中央一点だけが最終段になるのを防ぐ．
            levels = np.minimum(np.floor(t * (p["steps"] + 1) + 1e-9), p["steps"])
            heights[:] = levels * p["max_height"] / p["steps"]
        elif kind == "pyramid_sloped_terrain":
            if p["profile"] == "smoothstep":
                t = t * t * (3 - 2 * t)
            elif p["profile"] == "cosine":
                t = (1 - np.cos(np.pi * t)) / 2
            heights[:] = np.minimum(t * self._cell_size * p["slope"] / 2, p["max_height"])
        elif kind == "random_uniform_terrain":
            heights[:] = self._sample_height(p, shape)
        elif kind == "discrete_obstacles_terrain":
            for _ in range(p["num_obstacles"]):
                # 障害物サイズはタイル寸法の 10～30% とし，最終格子間隔以上にする．
                width, length = self._rng.uniform(p["min_size"], p["max_size"], size=2)
                left = self._rng.uniform(0.0, self._cell_size - width)
                bottom = self._rng.uniform(0.0, self._cell_size - length)
                mask = (x >= left) & (x < left + width) & (y >= bottom) & (y < bottom + length)
                heights[mask] = self._sample_height(p)
        elif kind == "wave_terrain":
            heights[:] = p["amplitude"] * (
                1 + np.sin(2 * np.pi * p["num_waves"] * x / self._cell_size + p["px"])
                * np.sin(2 * np.pi * p["num_waves"] * y / self._cell_size + p["py"])
            ) / 2
        elif kind == "stepping_stones_terrain":
            # 格子数へ切り上げ，石と隙間をそれぞれ少なくとも1セル確保する．
            spacing = self._cell_size / final_resolution
            width = max(1, math.ceil(p["stone_size"] / spacing - 1e-9))
            gap = max(1, math.ceil(p["distance"] / spacing - 1e-9))
            for i in range(0, resolution, width + gap):
                for j in range(0, resolution, width + gap):
                    heights[i:i + width, j:j + width] = self._sample_height(p)
        elif kind == "fractal_terrain":
            for level in range(p["levels"]):
                count = min(resolution + 1, 2 ** (level + 1) + 1)
                coarse = self._rng.uniform(-1.0, 1.0, size=(count, count))
                heights += p["roughness"] ** level * self._interpolate(coarse, shape)
            heights -= heights.min()
            span = float(np.ptp(heights))
            if span > 0:
                heights *= (p["max_height"] - p["min_height"]) / span
            heights += p["min_height"]
        else:
            raise ValueError(f"Unsupported terrain type: {kind}")
        if resolution != final_resolution:
            heights = self._interpolate(heights, (final_resolution + 1, final_resolution + 1))
        # 外周1セルは平坦，その内側に指定した遷移帯を設ける．
        axis = np.arange(final_resolution + 1)
        edge_cells = np.minimum(
            np.minimum(axis, final_resolution - axis)[:, None],
            np.minimum(axis, final_resolution - axis)[None, :],
        )
        blend_cells = self._common["edge_blend_cells"]
        if blend_cells:
            blend = np.clip((edge_cells - 1) / blend_cells, 0.0, 1.0)
            blend = blend * blend * (3 - 2 * blend)
        else:
            blend = (edge_cells > 1).astype(float)
        return np.clip(heights, 0.0, self._common["max_height"]) * blend

    def _generate_height_field(self) -> np.ndarray:
        """各タイルを独立に判定し，平坦領域の全格子点を Plane 下に配置する．"""
        nx, ny = self._grid_size
        cells = self._common["resolution"]
        heights = np.full((nx * cells + 1, ny * cells + 1), -np.inf)
        candidates = tuple(self._terrain_parameters)
        flat_mask = self._rng.random((nx, ny)) < self._common["flat_late"]
        for i in range(nx):
            for j in range(ny):
                if flat_mask[i, j]:
                    tile = np.full((cells + 1, cells + 1), -self._VERTICAL_SCALE)
                else:
                    kind = str(self._rng.choice(candidates))
                    tile = self._generate_tile(kind)
                region = heights[i * cells:(i + 1) * cells + 1, j * cells:(j + 1) * cells + 1]
                np.maximum(region, tile, out=region)
        # 隣接地形との最大値結合で上がった共有境界も，平坦タイル側の高さへ戻す．
        for i, j in np.argwhere(flat_mask):
            heights[i * cells:(i + 1) * cells + 1, j * cells:(j + 1) * cells + 1] = (
                -self._VERTICAL_SCALE
            )
        # Plane と同じ高さの面が重ならないよう，ゼロの格子点だけを下げる．
        heights[heights == 0.0] = -self._VERTICAL_SCALE
        heights /= self._VERTICAL_SCALE
        if not np.isfinite(heights).all():
            raise ValueError("Generated height field contains non-finite values")
        return heights

    def generate(self) -> gs.Scene:
        """基底 Plane と灰色の有限地形を追加し，同じ Scene を返す．

        Returns
        -------
        genesis.Scene
            地形を追加した入力と同一の Scene．

        Notes
        -----
        Genesis の初期化後かつ Scene のビルド前に呼び出す．
        Plane の色は既定値を維持する．Scene のビルドは呼び出し側で行う．
        """
        nx, ny = self._grid_size
        terrain = gs.morphs.Terrain(
            height_field=self._generate_height_field(),
            horizontal_scale=self._cell_size / self._common["resolution"],
            vertical_scale=self._VERTICAL_SCALE,
            pos=(-nx * self._cell_size / 2, -ny * self._cell_size / 2, 0.0),
        )
        self._scene.add_entity(gs.morphs.Plane())
        self._scene.add_entity(terrain, surface=gs.surfaces.Default(color=(0.5, 0.5, 0.5)))
        return self._scene
