# ERASERS G1 GYM

Unitree G1（23-DOF `g1_23dof` および 29-DOF `g1_29dof` 両対応）を対象とした Genesis 強化学習・全身二足歩行フレームワークです．

## セットアップ

1. **ロボット記述サブモジュールの初期化**<br>
   `assets/robots/erasers_g1_description` サブモジュールを展開します．
   ```bash
   git submodule update --init --recursive
   ```

1. **Pixi 環境のインストール**<br>
   プロジェクトルートで仮想環境を構築します．
   ```bash
   pixi install
   ```

1. **PyTorch / CUDA の動作確認**<br>
   GPU 環境が認識されていることを確認します．
   ```bash
   pixi run python tests/check_pytorch.py
   ```
   >>> [!tip]
   出力に CUDA デバイスが利用可能と表示されたら成功です．
   >>>

1. **Genesis スポーン・立位保持確認**<br>
   `--robot_model` に `g1_23dof`（既定）または `g1_29dof` を指定して MJCF モデルを Genesis に読み込みます．
   ```bash
   pixi run python -m tests.check_genesis --robot_model g1_23dof -v
   ```
   ```bash
   pixi run python -m tests.check_genesis --robot_model g1_29dof -r logs/tests_check_g1_29dof.mp4
   ```

1. **地形スポーン検証**<br>
   任意の地形コンフィグ上にスポーンする場合は `-t` または `--terrain` を指定します．
   ```bash
   pixi run python -m tests.check_terrain --robot_model g1_23dof -t config/terrain/stepping_stones_terrain.yaml
   ```
   >>> [!tip]
   `-r`（例：`logs/tests_check_terrain.mp4`）を指定するとヘッドレスで MP4 動画を保存できます．
   >>>

# 学習

1. **`g1_walk` タスクの PPO 学習開始**<br>
   既定では `config/env/g1_walk.yaml` と `config/train/g1_ppo.yaml`（XZ 左右対称データ拡張＋ミラー損失有効）を読み込み，`--robot_model` に応じたロボット YAML（`config/robot/unitree_g1_23dof.yaml` または `config/robot/unitree_g1_29dof.yaml`）を使用して学習します．
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --max_iterations 3000
   ```
   29-DOF モデルを学習する場合：
   ```bash
   pixi run python -m tasks.train --robot_model g1_29dof --max_iterations 3000
   ```
   主なオプションは以下の通りです．

   |オプション|説明|既定値|
   |:---|:---|:---|
   |`--robot_model`|Unitree G1 モデル種別（`g1_23dof` / `g1_29dof`）|`g1_23dof`|
   |`--num_envs`|並列環境数|コンフィグ値（`4096`）|
   |`--max_iterations`|最大学習イテレーション数|コンフィグ値（`50000`）|
   |`-v`，`--viewer`|リアルタイム推論ライブビューアを起動|無効|
   |`--terrain`|地形コンフィグのパス|なし|
   |`--env_cfg`|環境コンフィグのパス|`config/env/g1_walk.yaml`|
   |`--train_cfg`|学習コンフィグのパス|`config/train/g1_ppo.yaml`|
   |`--robot_cfg`|ロボットコンフィグのパス|`config/robot/unitree_<robot_model>.yaml`|
   |`--resume`|再開するチェックポイントのパス|なし|
   |`--seed`|乱数シード|`42`|
   |`--device`|実行デバイス|`cuda:0`|

1. **保存先ディレクトリとチェックポイント**<br>
   - `logs/<robot_model>_walk/<タイムスタンプ>/` : ログおよび `model_final.pt`
   - `logs/checkpoints/model_latest_<robot_model>.pt` : モデル別最新チェックポイント
   - `logs/checkpoints/model_latest.pt` : 直近完了モデルのエイリアス

1. **学習再開および TensorBoard 起動**<br>
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --resume logs/checkpoints/model_latest_g1_23dof.pt
   ```
   ```bash
   pixi run tensorboard --logdir ./logs/g1_23dof_walk
   ```

# 評価

1. **学習済みポリシーの評価実行**<br>
   `--robot_model` に対応した最新モデル `logs/checkpoints/model_latest_<robot_model>.pt` を読み込み，500 ステップ推論して全 14 項目の生体力学定量評価を表示します．
   ```bash
   pixi run python -m tasks.eval --robot_model g1_23dof -r logs/eval_g1_23dof.mp4
   ```
   主なオプションは以下の通りです．

   |オプション|説明|既定値|
   |:---|:---|:---|
   |`--robot_model`|Unitree G1 モデル種別（`g1_23dof` / `g1_29dof`）|`g1_23dof`|
   |`-c`，`--checkpoint`|評価するチェックポイントのパス|`logs/checkpoints/model_latest_<robot_model>.pt`|
   |`-v`，`--viewer`|Genesis ビューアを表示|無効|
   |`-r`，`--record`|評価結果を録画する動画ファイルのパス|なし|
   |`--command`|固定速度コマンド `vx vy wz`|なし|
   |`--push`|周期的な外乱プッシュを印加|無効|
   |`--push_vel`|プッシュの最大水平速度摂動 [m/s]|`0.35`|
   |`--push_interval`|プッシュの印加周期 [s]|`3.0`|
   |`--num_envs`|並列環境数|`1`|
   |`--camera_env`|カメラ追従・ビューア初期注視対象の環境インデックス|ランダム抽選|
   |`--steps`|推論ステップ数|`500`|
   |`--no_vectors`|ビューア表示・録画時のベクトル矢印描画を無効化|無効|
   |`--device`|実行デバイス|`cuda:0`|
   |`--terrain`|地形コンフィグのパス|なし|
   |`--env_cfg`|環境コンフィグのパス|`config/env/g1_walk.yaml`|
   |`--train_cfg`|学習コンフィグのパス|`config/train/g1_ppo.yaml`|
   |`--robot_cfg`|ロボットコンフィグのパス|`config/robot/unitree_<robot_model>.yaml`|

1. **7 シナリオ一式の検証コマンド（`g1_23dof` 例，`g1_29dof` 時は `--robot_model g1_29dof` へ変更）**<br>

   - ランダムコマンド（複数並列評価）：
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --num_envs 16 --camera_env 0 -r logs/eval_random.mp4
     ```
   - 前進歩行：
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.6 0.0 0.0 -r logs/eval_forward.mp4
     ```
   - 後退歩行：
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command -0.4 0.0 0.0 -r logs/eval_backward.mp4
     ```
   - 横歩き：
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.25 0.0 -r logs/eval_lateral.mp4
     ```
   - その場旋回：
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.5 -r logs/eval_turn.mp4
     ```
   - 静止保持：
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.0 -r logs/eval_stand.mp4
     ```
   - 外乱プッシュ復帰：
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.0 --push --push_vel 0.35 --push_interval 3.0 -r logs/eval_push_recovery.mp4
     ```

1. **ベクトル可視化仕様**<br>
   `-v` または `-r` 指定時，カメラ対象ロボット周辺に目標速度（🟢），実測速度（🔵），旋回指令（🟡），足接地反力（🟠 / 上限超過 🔴），外乱プッシュ（🟣）の 3D 矢印を描画します（`--no_vectors` で非表示化可能）．
   >>> [!note]
   速度矢印の長さは実速度 [m/s] に `0.8` を乗じた値（m），外乱矢印は速度摂動に `1.5` を乗じた値，接地反力は標準体重 `343.0 N` が `0.7 m` となるスケールで描画されます．
   >>>
