#!/usr/bin/env python3
import argparse
import os
import time

import genesis as gs
from gym_modules.file_path_solver import urdf_path_solver


def main() -> int:
    # get args
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-v", "--viewer", action="store_true", help="Show the Genesis viewer")
    args = parser.parse_args()

    robot_model = os.path.join(os.environ["PIXI_PROJECT_ROOT"], "assets/robots/unitree_r1_description/urdf/r1.urdf")
    robot_description = urdf_path_solver(robot_model)

    gs.init(logging_level="warning")
    scene = gs.Scene(show_viewer=args.viewer)
    scene.add_entity(gs.morphs.Plane())
    scene.add_entity(gs.morphs.URDF(file=robot_description, pos=(0.0, 0.0, 1.0)))
    scene.build()

    start_time = time.time()
    while time.time() - start_time < 10.0:
        scene.step()


if __name__ == "__main__":
    raise main()
