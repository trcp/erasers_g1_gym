"""mjlab（MuJoCo Warp）による Unitree G1 23-DOF 屈伸・前傾タスク一式．

g1_mjlab（unitree_rl_mjlab @1425b15 ベース）の屈伸タスクを移植したもの．
タスクの登録は ``import gym_modules.mjlab.tasks`` で行う（本モジュール単体では warp を読み込まない）．
"""

from pathlib import Path

PACKAGE_ROOT: Path = Path(__file__).resolve().parent
"""``gym_modules/mjlab/``．"""

PROJECT_ROOT: Path = PACKAGE_ROOT.parents[1]
"""リポジトリのルート（相対パス指定の基準，旧 ``unitree_rl_mjlab/`` に相当）．"""

ROBOT_ASSET_DIR: Path = PROJECT_ROOT / "assets" / "robots" / "unitree_g1_mjlab"
"""学習用 MJCF（``g1_23dof.xml``）とメッシュの置き場所．"""
