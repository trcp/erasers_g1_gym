#!/usr/bin/env python3
import time
import os

import genesis as gs

from gym_modules.env.terrain import TerrainGenerator


def main() -> int:
    terrain_config = os.path.join(os.environ["PIXI_PROJECT_ROOT"], "config/terrain/plane_terrain.yaml")

    gs.init(logging_level="warning")
    scene = gs.Scene(show_viewer=True)

    tg = TerrainGenerator(scene)
    tg.load_config(terrain_config)
    scene = tg.generate()

    scene.build()

    it = time.time()
    while time.time() - it < 30.0:
        scene.step()


if __name__ == "__main__":
    main()
