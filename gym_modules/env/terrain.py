"""YAML 設定に従う地形を Plane 上に生成する API．"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import genesis as gs
import numpy as np
import torch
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
    stepping_stones_terrain では，randamize が True の場合に石がランダム配置され，
    False の場合は格子状に整列して配置される．
    正の高さにある踏面・頂上は変更しない．
    generate 実行後は，任意のワールド座標に対する高速な地表高さクエリ（get_heights）や，
    並列環境向けのスポーン座標サンプリング（sample_spawn_positions）が可能となる．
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
            "stone_size", "distance", "min_height", "max_height", "height_step", "randamize",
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
        self._height_field: np.ndarray | None = None
        self._flat_mask: np.ndarray | None = None
        self._height_field_tensors: dict[torch.device, torch.Tensor] = {}

    @property
    def grid_size(self) -> list[int]:
        """X，Y 方向のタイル数を返す．"""
        return self._grid_size.copy()

    @property
    def cell_size(self) -> float:
        """1 タイルの一辺の長さ [m] を返す．"""
        return self._cell_size

    @property
    def horizontal_scale(self) -> float:
        """最終高さ格子の水平グリッド間隔 [m] を返す．"""
        return self._cell_size / self._common["resolution"]

    @property
    def terrain_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """有限地形全体のワールド座標系における XY 境界 ((min_x, min_y), (max_x, max_y)) [m] を返す．"""
        half_x = self._grid_size[0] * self._cell_size / 2.0
        half_y = self._grid_size[1] * self._cell_size / 2.0
        return ((-half_x, -half_y), (half_x, half_y))

    @property
    def height_field(self) -> np.ndarray:
        """生成済みの実効地面高さ配列 [m] を返す．

        Returns
        -------
        np.ndarray
            形状が (nx * resolution + 1, ny * resolution + 1) の地表高さ配列 [m]．
            基底 Plane と同一の平坦面は 0.0 m とする．

        Raises
        ------
        RuntimeError
            generate() の実行前に呼び出された場合．
        """
        if self._height_field is None:
            raise RuntimeError("Terrain has not been generated yet. Call generate() first.")
        return self._height_field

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
                p.update(stone_size=cell_size * 0.17, distance=cell_size * 0.1, randamize=False)
            elif kind == "fractal_terrain":
                p.update(levels=4, roughness=0.5)
            p.update(values)
            for key, value in p.items():
                if key == "profile":
                    if value not in ("linear", "smoothstep", "cosine"):
                        raise ValueError(f"{kind}.profile must be linear, smoothstep, or cosine")
                elif key == "randamize":
                    if not isinstance(value, bool):
                        raise ValueError(f"{kind}.randamize must be a boolean")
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
        randamize は飛び石地形の石の配置をランダムにするかどうかの真偽値．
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
        self._height_field = None
        self._flat_mask = None
        self._height_field_tensors.clear()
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
            grid_indices = range(0, resolution, width + gap)
            if p["randamize"]:
                max_start = max(1, resolution - width + 1)
                for _ in range(len(grid_indices) ** 2):
                    i, j = self._rng.integers(0, max_start, size=2)
                    heights[i:i + width, j:j + width] = self._sample_height(p)
            else:
                for i in grid_indices:
                    for j in grid_indices:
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

        # 実効地表高さ (m) を保持（Plane の z=0.0 を下限とする）
        self._height_field = np.maximum(heights, 0.0).copy()
        self._flat_mask = flat_mask.copy()
        self._height_field_tensors.clear()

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

    def get_heights(self, positions: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """任意のワールド座標 (x, y) における実効地表高さを双線形補間で取得する．

        Parameters
        ----------
        positions : np.ndarray or torch.Tensor
            クエリ対象のワールド座標．最終次元が 2 以上（先頭 2 要素が X，Y 座標 [m]）の
            任意の形状 (..., 2) または (..., 3) の配列またはテンソル．

        Returns
        -------
        np.ndarray or torch.Tensor
            入力と同一型（ndarray または同一デバイス・データ型の Tensor）で，
            形状が positions.shape[:-1] の地表高さ [m]．
            有限地形の外側は基底 Plane の高さ（0.0 m）とする．

        Raises
        ------
        RuntimeError
            generate() の実行前に呼び出された場合．
        ValueError
            positions の最終次元が 2 未満の場合．
        TypeError
            positions が np.ndarray または torch.Tensor でない場合．
        """
        if self._height_field is None:
            raise RuntimeError("Terrain has not been generated yet. Call generate() first.")
        if positions.shape[-1] < 2:
            raise ValueError("positions must have at least 2 components (x, y) in the last dimension")

        nx, ny = self._grid_size
        resolution = self._common["resolution"]
        total_cells_x = nx * resolution
        total_cells_y = ny * resolution
        dx = self.horizontal_scale
        dy = self.horizontal_scale
        min_x = -nx * self._cell_size / 2.0
        min_y = -ny * self._cell_size / 2.0

        if isinstance(positions, torch.Tensor):
            device = positions.device
            if device not in self._height_field_tensors:
                self._height_field_tensors[device] = torch.tensor(
                    self._height_field, dtype=torch.float32, device=device
                )
            hf_tensor = self._height_field_tensors[device]

            x = positions[..., 0]
            y = positions[..., 1]

            # 連続格子インデックス
            u = (x - min_x) / dx
            v = (y - min_y) / dy

            # 地形内部の判定
            inside_mask = (u >= 0.0) & (u <= float(total_cells_x)) & (v >= 0.0) & (v <= float(total_cells_y))

            # 格子点インデックスの計算
            i0 = torch.clamp(torch.floor(u).long(), 0, total_cells_x - 1)
            j0 = torch.clamp(torch.floor(v).long(), 0, total_cells_y - 1)
            i1 = i0 + 1
            j1 = j0 + 1

            alpha = torch.clamp(u - i0.float(), 0.0, 1.0)
            beta = torch.clamp(v - j0.float(), 0.0, 1.0)

            # 4 隅の高さ取得
            h00 = hf_tensor[i0, j0]
            h10 = hf_tensor[i1, j0]
            h01 = hf_tensor[i0, j1]
            h11 = hf_tensor[i1, j1]

            # 双線形補間
            interpolated = (
                (1.0 - alpha) * (1.0 - beta) * h00
                + alpha * (1.0 - beta) * h10
                + (1.0 - alpha) * beta * h01
                + alpha * beta * h11
            )

            # 範囲外は基底 Plane (0.0 m)
            return torch.where(inside_mask, interpolated, torch.zeros_like(interpolated)).to(positions.dtype)
        elif isinstance(positions, np.ndarray):
            x = positions[..., 0]
            y = positions[..., 1]

            u = (x - min_x) / dx
            v = (y - min_y) / dy

            inside_mask = (u >= 0.0) & (u <= float(total_cells_x)) & (v >= 0.0) & (v <= float(total_cells_y))

            i0 = np.clip(np.floor(u).astype(np.int64), 0, total_cells_x - 1)
            j0 = np.clip(np.floor(v).astype(np.int64), 0, total_cells_y - 1)
            i1 = i0 + 1
            j1 = j0 + 1

            alpha = np.clip(u - i0, 0.0, 1.0)
            beta = np.clip(v - j0, 0.0, 1.0)

            h00 = self._height_field[i0, j0]
            h10 = self._height_field[i1, j0]
            h01 = self._height_field[i0, j1]
            h11 = self._height_field[i1, j1]

            interpolated = (
                (1.0 - alpha) * (1.0 - beta) * h00
                + alpha * (1.0 - beta) * h10
                + (1.0 - alpha) * beta * h01
                + alpha * beta * h11
            )
            return np.where(inside_mask, interpolated, 0.0).astype(positions.dtype)
        else:
            raise TypeError("positions must be a numpy.ndarray or torch.Tensor")

    def get_tile_centers(
        self,
        z_offset: float = 0.0,
        flat_only: bool = False,
        device: str | torch.device | None = None,
    ) -> np.ndarray | torch.Tensor:
        """各地形タイルの中心のワールド 3 次元座標 (x, y, z) を取得する．

        Parameters
        ----------
        z_offset : float, optional
            地表高さに加算するオフセット [m]．既定値は 0.0．
        flat_only : bool, optional
            平坦タイルのみを抽出するかどうか．該当タイルが存在しない場合は全タイルに
            フォールバックする．既定値は False．
        device : str or torch.device, optional
            結果を torch.Tensor として返す場合の配置先デバイス．None の場合は np.ndarray を返す．

        Returns
        -------
        np.ndarray or torch.Tensor
            形状が (K, 3) のタイル中心座標配列またはテンソル．

        Raises
        ------
        RuntimeError
            generate() の実行前に呼び出された場合．
        """
        if self._height_field is None or self._flat_mask is None:
            raise RuntimeError("Terrain has not been generated yet. Call generate() first.")

        nx, ny = self._grid_size
        min_x = -nx * self._cell_size / 2.0
        min_y = -ny * self._cell_size / 2.0

        centers = []
        for i in range(nx):
            for j in range(ny):
                if flat_only and not self._flat_mask[i, j]:
                    continue
                cx = min_x + (i + 0.5) * self._cell_size
                cy = min_y + (j + 0.5) * self._cell_size
                centers.append([cx, cy])

        if not centers and flat_only:
            # 平坦タイルが存在しない場合のフォールバック
            for i in range(nx):
                for j in range(ny):
                    cx = min_x + (i + 0.5) * self._cell_size
                    cy = min_y + (j + 0.5) * self._cell_size
                    centers.append([cx, cy])

        centers_xy = np.array(centers, dtype=np.float64)
        heights = self.get_heights(centers_xy)
        centers_xyz = np.column_stack([centers_xy, heights + z_offset])

        if device is not None:
            return torch.tensor(centers_xyz, dtype=torch.float32, device=device)
        return centers_xyz

    def sample_spawn_positions(
        self,
        num_envs: int,
        z_offset: float = 0.0,
        max_xy_offset: float | None = None,
        flat_only: bool = False,
        randomize_tiles: bool = False,
        device: str | torch.device | None = None,
    ) -> np.ndarray | torch.Tensor:
        """並列環境向けの 3 次元スポーン座標 (x, y, z) をサンプリングする．

        各環境に対してタイルを割り当て，タイル中心から指定オフセット範囲内の
        ランダム座標 (x, y) と，その地点の実効地表高さ z + z_offset を算出する．

        Parameters
        ----------
        num_envs : int
            並列環境の総数．
        z_offset : float, optional
            地表高さに加算するオフセット（ロボット立ち上がり高さ等）[m]．既定値は 0.0．
        max_xy_offset : float, optional
            タイル中心からの最大 XY 変位幅 [m]．None の場合はタイルの外周接続帯を除いた
            安全領域の半分に自動設定する．0.0 指定時はタイル中心座標を使用する．
        flat_only : bool, optional
            平坦タイルのみを対象とするかどうか．既定値は False．
        randomize_tiles : bool, optional
            環境ごとの割り当てタイルを層化ランダム順列で抽選するかどうか（ドメインランダマイゼーション向け）．
            False の場合は環境インデックス順の剰余で割り当てる．既定値は False．
        device : str or torch.device, optional
            結果を torch.Tensor として返す場合の配置先デバイス．None の場合は np.ndarray を返す．

        Returns
        -------
        np.ndarray or torch.Tensor
            形状が (num_envs, 3) のスポーン座標配列またはテンソル．

        Raises
        ------
        RuntimeError
            generate() の実行前に呼び出された場合．
        ValueError
            num_envs が正の整数でない場合．
        """
        self._integer(num_envs, "num_envs", 1)
        centers = self.get_tile_centers(z_offset=0.0, flat_only=flat_only)
        k = len(centers)

        # 環境ごとのタイル割り当て（randomize_tiles=True 時は層化ランダム順列で偏りを排除）
        if randomize_tiles:
            if num_envs <= k:
                tile_indices = self._rng.choice(k, size=num_envs, replace=False)
            else:
                repeats = math.ceil(num_envs / k)
                tile_indices = np.concatenate([self._rng.permutation(k) for _ in range(repeats)])[:num_envs]
        else:
            tile_indices = np.arange(num_envs) % k

        selected_xy = centers[tile_indices, :2].copy()

        if max_xy_offset is None:
            blend_width = self._common["edge_blend_cells"] * self.horizontal_scale
            safe_half_width = max(0.0, (self._cell_size / 2.0) - blend_width - 0.2)
            max_xy = safe_half_width * 0.5
        else:
            max_xy = max(0.0, float(max_xy_offset))

        if max_xy > 0.0:
            offsets = self._rng.uniform(-max_xy, max_xy, size=(num_envs, 2))
            selected_xy += offsets

        heights = self.get_heights(selected_xy)
        positions = np.column_stack([selected_xy, heights + z_offset])

        if device is not None:
            return torch.tensor(positions, dtype=torch.float32, device=device)
        return positions
