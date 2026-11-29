# NOTICE

`gym_modules/mjlab/`，`assets/robots/unitree_g1_mjlab/` および一部の `tasks/mjlab_*.py` は，
[unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)（commit `1425b15`，Apache License 2.0）に由来するコード・モデルを含みます．
ライセンス全文は同ディレクトリの [`LICENSE`](LICENSE)（および [`assets/robots/unitree_g1_mjlab/LICENSE`](../../assets/robots/unitree_g1_mjlab/LICENSE)）を参照してください．

## 由来

|本リポジトリ|由来（unitree_rl_mjlab @ `1425b15`）|
|:---|:---|
|`gym_modules/mjlab/robots/g1_23dof.py`|`src/assets/robots/unitree_g1/g1_23dof_constants.py`|
|`gym_modules/mjlab/velocity/`|`src/tasks/velocity/`（`velocity_env_cfg.py`，`mdp/`，`rl/`，`config/g1_23dof/env_cfgs.py`，`config/g1_23dof/rl_cfg.py`）|
|`assets/robots/unitree_g1_mjlab/g1_23dof.xml`，`assets/robots/unitree_g1_mjlab/assets/*.STL`|`src/assets/robots/unitree_g1/xmls/g1_23dof.xml` とその参照メッシュ|
|`tasks/mjlab_train.py`|`scripts/train.py`|
|`tasks/mjlab_play.py`|`scripts/play.py`|
|`tasks/mjlab_list_envs.py`|`scripts/list_envs.py`|

`gym_modules/mjlab/squat/` および `tasks/mjlab_eval_squat.py`，`tasks/mjlab_export_onnx.py`，`tasks/mjlab_adapt_lean_input.py`，`tasks/mjlab_adapt_arm_normalizer.py`，`tasks/mjlab_arm_pose_check.py` は，上記を土台に g1_mjlab で新規作成した屈伸・前傾タスクを移植したものです．

## 変更点

上流からの主な変更は以下の通りです．

- パッケージ構成を `src.*` から `gym_modules.mjlab.*` へ変更し，import 先を書き換え．
- 相対パスの基準を `unitree_rl_mjlab/` からリポジトリのルートへ変更（MJCF は `assets/robots/unitree_g1_mjlab/`，腕姿勢バンクは `gym_modules/mjlab/squat/data/`）．
- タスク登録を `gym_modules/mjlab/tasks.py` へ分離（`src/tasks/__init__.py` の自動 import を廃止）し，velocity タスクの登録を削除．
- `velocity/rl/runner.py`：重み・ONNX を wandb へアップロードしない（`wandb.save` を無効化）．
- `tasks/mjlab_train.py`：複数 GPU（torchrunx）の子プロセスでもタスクを登録するよう `run_train` 冒頭で `gym_modules.mjlab.tasks` を import．
- `tasks/mjlab_*.py` の docstring 中の使用例を `pixi run -e mjlab python -m tasks.mjlab_*` 形式へ更新．
- 屈伸タスク（`squat/`）：Pascal（sm_61）回避のため `jacobian = "sparse"`，`solver = "cg"` を設定．
