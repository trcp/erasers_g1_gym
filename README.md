# ERASERS G1 GYM <a id="erasers-g1-gym"></a>

Unitree G1（23-DOF `g1_23dof` および 29-DOF `g1_29dof` 両対応）を対象とした Genesis 強化学習・全身二足歩行フレームワークです．

## セットアップ <a id="setup"></a>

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

> [!TIP]
> 出力に CUDA デバイスが利用可能と表示されたら成功です．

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

> [!TIP]
> `-r`（例: `logs/tests_check_terrain.mp4`）を指定するとヘッドレスで MP4 動画を保存できます．

## 学習 <a id="training"></a>

1. **`g1_walk` タスクの PPO 学習開始**<br>
   既定では `config/env/g1_walk.yaml` と `config/train/g1_ppo.yaml`（XZ 左右対称データ拡張＋ミラー損失有効）を読み込み，`--robot_model` に応じたロボット YAML（`config/robot/unitree_g1_23dof.yaml` または `config/robot/unitree_g1_29dof.yaml`）を使用して学習します．
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --max_iterations 3000
   ```
   29-DOF モデルを学習する場合:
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
   - `logs/<robot_model>_walk/<タイムスタンプ>/`: ログおよび `model_final.pt`
   - `logs/checkpoints/model_latest_<robot_model>.pt`: モデル別最新チェックポイント
   - `logs/checkpoints/model_latest.pt`: 直近完了モデルのエイリアス

1. **学習再開および TensorBoard 起動**<br>
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --resume logs/checkpoints/model_latest_g1_23dof.pt
   ```
   ```bash
   pixi run tensorboard --logdir ./logs/g1_23dof_walk
   ```

## 評価 <a id="evaluation"></a>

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

   - ランダムコマンド（複数並列評価）:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --num_envs 16 --camera_env 0 -r logs/eval_random.mp4
     ```
   - 前進歩行:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.6 0.0 0.0 -r logs/eval_forward.mp4
     ```
   - 後退歩行:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command -0.4 0.0 0.0 -r logs/eval_backward.mp4
     ```
   - 横歩き:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.25 0.0 -r logs/eval_lateral.mp4
     ```
   - その場旋回:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.5 -r logs/eval_turn.mp4
     ```
   - 静止保持:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.0 -r logs/eval_stand.mp4
     ```
   - 外乱プッシュ復帰:
     ```bash
     pixi run python -m tasks.eval --robot_model g1_23dof --command 0.0 0.0 0.0 --push --push_vel 0.35 --push_interval 3.0 -r logs/eval_push_recovery.mp4
     ```

1. **ベクトル可視化仕様**<br>
   `-v` または `-r` 指定時，カメラ対象ロボット周辺に目標速度（🟢），実測速度（🔵），旋回指令（🟡），足接地反力（🟠 / 上限超過 🔴），外乱プッシュ（🟣）の 3D 矢印を描画します（`--no_vectors` で非表示化可能）．

> [!NOTE]
> 速度矢印の長さは実速度 [m/s] に `0.8` を乗じた値（m），外乱矢印は速度摂動に `1.5` を乗じた値，接地反力は標準体重 `343.0 N` が `0.7 m` となるスケールで描画されます．

## MuJoCo-DDS 制御検証（`-e mujoco` 環境） <a id="mujoco-dds"></a>

1. **MuJoCo 環境のインストール**<br>
   Genesis 環境とは独立した MuJoCo + Unitree SDK2 Python 環境（`-e mujoco`）を構築します．
   ```bash
   pixi install -e mujoco
   ```

1. **2 プロセス DDS 結合テスト（`g1_23dof` / `g1_29dof`）**<br>
   端末 1 で MuJoCo-DDS ブリッジ（`unitree_hg` 29 スロット・仮想吊り下げバネ `--elastic_band` 対応）を起動し，端末 2 から `CRC()` 付き `rt/lowcmd` を送信して応答を検証します．
   ```bash
   pixi run -e mujoco python -m tasks.mujoco_sim --robot_model g1_23dof --elastic_band -v
   ```
   ```bash
   pixi run -e mujoco python -m tasks.mujoco_dds_test --robot_model g1_23dof --duration 6
   ```
   29-DOF モデルを検証する場合:
   ```bash
   pixi run -e mujoco python -m tasks.mujoco_sim --robot_model g1_29dof --elastic_band -r logs/mujoco_g1_29dof_dds_test.mp4 --duration 10
   ```
   ```bash
   pixi run -e mujoco python -m tasks.mujoco_dds_test --robot_model g1_29dof --duration 6
   ```

## MuJoCo Sim2Sim（`-e mujoco` 環境） <a id="mujoco-sim2sim"></a>

1. **単一プロセス Sim2Sim 推論・動画録画**<br>
   Genesis で学習したチェックポイント（既定 `logs/checkpoints/model_latest_<robot_model>.pt`）を単一プロセス上で起動した MuJoCo（`third_party/unitree_mujoco/unitree_robots/g1/scene_<23|29>dof.xml`）へ読み込み，`50 Hz` 推論＋`500 Hz` 物理ステップで検証します．
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --robot_model g1_23dof --command 0.6 0.0 0.0 -r logs/sim2sim_g1_23dof_forward.mp4
   ```
   29-DOF モデルを評価・表示する場合:
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --robot_model g1_29dof --command 0.6 0.0 0.0 -v
   ```

1. **リアルタイムキーボード操縦（`--teleop`）**<br>
   `--teleop` を付与すると専用の GLFW インタラクティブウィンドウが起動します．安全のため起動直後は **吊り下げ有効（ハング ON）かつポリシー停止状態（`PAUSED`）** で物理時間のみ進行しながら待機し，**`P` キーを押下して初めてポリシーが起動** します．
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --robot_model g1_23dof --teleop
   ```

   |キー|機能|備考|
   |:---|:---|:---|
   |`W`（押し続け）|Forward（前進）|離すと停止へ復帰|
   |`S`（押し続け）|Back（後退）|離すと停止へ復帰|
   |`A`（押し続け）|Left（左移動）|離すと停止へ復帰|
   |`D`（押し続け）|Right（右移動）|離すと停止へ復帰|
   |`Q`（押し続け）|CCW（左旋回）|離すと停止へ復帰|
   |`E`（押し続け）|CW（右旋回）|離すと停止へ復帰|
   |`[W/A/S/D/Q/E]` ＋ `R`|移動速度を上げる|押し続け中の方向成分を段階増速|
   |`[W/A/S/D/Q/E]` ＋ `F`|移動速度を下げる|押し続け中の方向成分を段階減速|
   |`9`|ハング（吊り下げ）ON / OFF|既定は ON（吊り下げ状態）|
   |`7` / `8`|吊り下げ長さの短縮 / 延長|吊り下げ高さを `0.1 m` 単位で調整|
   |`P`|ポリシー起動／一時停止|起動時は停止状態（物理時間進行）で待機|
   |`X`|緊急停止（タスクキル）|即座に物理停止・ウィンドウ終了|

## mjlab 屈伸・前傾学習（`-e mjlab` 環境） <a id="mjlab-squat"></a>

[mjlab](https://github.com/mujocolab/mjlab)（MuJoCo Warp）を用いて，Unitree G1 23-DOF に上体を安定させたまま屈伸・前傾させる方策を学習します．g1_mjlab（[unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab) @ `1425b15` ベース）の屈伸タスク一式を移植したもので，タスク ID・報酬・観測（actor 67 / critic 79 次元）・行動（脚 12 ＋ `waist_yaw` の 13 関節）は同一です．

> [!NOTE]
> 学習には `assets/robots/unitree_g1_mjlab/g1_23dof.xml`（unitree_rl_mjlab 同梱モデルのコピー）を使用します．`erasers_g1_description` の `g1_23dof.xml` は関節構成（29 関節）・質量・接触形状・足先 site が異なるため，そのままでは使用できません．

1. **mjlab 環境のインストールおよび動作確認**<br>
   Python 3.11 ＋ PyTorch cu126（Pascal / sm_61 対応）の独立環境（`-e mjlab`）を構築し，Lean-V5 タスクを少数並列で生成・数ステップ実行して観測次元を確認します．
   ```bash
   pixi install -e mjlab
   ```
   ```bash
   pixi run -e mjlab python -m tests.check_mjlab
   ```
   ```bash
   pixi run -e mjlab python -m tasks.mjlab_list_envs
   ```

> [!TIP]
> `--all` を指定すると登録済み Squat 系全 24 タスクの設定生成のみを確認できます．

1. **学習の実行**<br>
   重みを wandb にアップロードしないよう，常に `--agent.upload-model=False` を付与します．ログは `logs/rsl_rl/<experiment_name>/<タイムスタンプ>/` に保存されます．
   ```bash
   pixi run -e mjlab python -m tasks.mjlab_train Unitree-G1-23Dof-Squat-Upright --env.scene.num-envs=4096 --agent.wandb-project=g1_mjlab --agent.upload-model=False --gpu-ids all
   ```
   wandb を使用しない場合は `--agent.logger=tensorboard` を指定します．

   |オプション|説明|
   |:---|:---|
   |`--env.scene.num-envs`|並列環境数（学習時は `4096`）|
   |`--agent.max-iterations`|学習イテレーション数（既定はタスクごとの値）|
   |`--agent.resume=True --agent.load-run=<dir> --agent.load-checkpoint=<pt>`|同一実験フォルダ内の重みから再開|
   |`--agent.logger`|`wandb`（既定）または `tensorboard`|
   |`--gpu-ids`|`all` で全 GPU（torchrunx），省略時は GPU 0|

1. **段階的なファインチューニング手順**<br>
   各段階は前段階の採用重みを `logs/rsl_rl/<次段階の experiment_name>/0000_init_*/` に置き，`--agent.resume=True --agent.load-run=0000_init_* --agent.load-checkpoint=model_<N>.pt` で再開して学習します（イテレーション番号は継続）．
   ```bash
   pixi run -e mjlab python -m tasks.mjlab_adapt_arm_normalizer --ranges full --amp 1.0 --src <Lean-V4>/model_14796.pt --dst logs/rsl_rl/g1_23dof_squat_upright_deep_robust_lean_v5/0000_init_v4/model_14796.pt
   ```
   ```bash
   pixi run -e mjlab python -m tasks.mjlab_train Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V5 --env.scene.num-envs=4096 --agent.wandb-project=g1_mjlab --agent.upload-model=False --gpu-ids all --agent.resume=True --agent.load-run=0000_init_v4 --agent.load-checkpoint=model_14796.pt
   ```
   g1_mjlab で採用された系列は以下の通りです（タスク ID は `Unitree-G1-23Dof-Squat-` 以降を記載）．

   |段階|タスク ID|出発点の作成|イテレーション|採用重み|
   |:---|:---|:---|:---|:---|
   |上体直立|`Upright`|ゼロから|0 → 3000|`model_3000`|
   |深い屈伸（0.50 m）|`Upright-Deep`|コピー|3000 → 4499|`model_4499`|
   |指令変化への頑健化|`Upright-Deep-Robust`|コピー|4499 → 5498|`model_5498`（`squat/v0`）|
   |腕外乱 段階 1|`Upright-Deep-Robust-Arms-V2-Base`|`adapt_arm_normalizer --ranges v2 --amp 0.65`|5498 → 6497|`model_6497`|
   |腕外乱 段階 2|`Upright-Deep-Robust-Arms-V3`|`adapt_arm_normalizer --ranges v3 --amp 1.0`|6497 → 7996|`model_7996`|
   |腕外乱 段階 3|`Upright-Deep-Robust-Arms-V4`|`adapt_arm_normalizer --ranges v4 --amp 1.0`|7996 → 9495|`model_8800`（`squat/v1`）|
   |前傾 0〜30°|`Upright-Deep-Robust-Lean-V1`|`adapt_lean_input`（前傾入力の追加）|8800 → 10299|`model_10299`|
   |前傾 0〜45°|`Upright-Deep-Robust-Lean-V2`|`adapt_lean_input`|10299 → 11798|`model_11798`（`squat/v2`）|
   |背中の PC ＋ 強い押し|`Upright-Deep-Robust-Lean-V3`|`adapt_lean_input`|11798 → 13297|`model_13297`|
   |PC あり・なし両対応|`Upright-Deep-Robust-Lean-V4`|`adapt_lean_input`|13297 → 14796|`model_14796`（`squat/v3`）|
   |腕の全可動域|`Upright-Deep-Robust-Lean-V5`|`adapt_arm_normalizer --ranges full --amp 1.0`|14796 → 16295|`model_16000`（`squat/v4`）|

> [!IMPORTANT]
> `adapt_*` は既定で `common_step_counter` を `0` に戻し，各カリキュラムを最初から開始させます．Arms 系 3 段階は当時この処理が無かったため，同一条件で再現する場合は `--step-counter` に元の値（V2-Base `132024`，V3 `156024`，V4 `192024`）を指定します．

1. **評価・再生・ONNX 書き出し**<br>
   ```bash
   pixi run -e mjlab python -m tasks.mjlab_eval_squat --task Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V5-Fixed --checkpoint-files <path/to/model.pt> --lean-deg 30 --backpack-kg 0
   ```
   ```bash
   pixi run -e mjlab python -m tasks.mjlab_play Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V5-Fixed --checkpoint-file <path/to/model.pt> --viewer viser
   ```
   ```bash
   pixi run -e mjlab python -m tasks.mjlab_export_onnx Unitree-G1-23Dof-Squat-Upright-Deep-Robust-Lean-V5 --checkpoint-file <path/to/model.pt>
   ```
   `-Fixed` 付きタスクは腕を既定姿勢で保持する評価専用設定です（学習には使用しません）．

1. **腕目標姿勢の干渉チェック（CPU）**<br>
   Lean-V5 が使用する非接触姿勢バンク `gym_modules/mjlab/squat/data/arm_bank_full.npz` の接触率を確認します．
   ```bash
   CUDA_VISIBLE_DEVICES="" pixi run -e mjlab python -m tasks.mjlab_arm_pose_check --ranges full --use-bank gym_modules/mjlab/squat/data/arm_bank_full.npz
   ```

> [!WARNING]
> GTX 1080 Ti（Pascal）では MuJoCo Warp の Newton ソルバ／密分解が動作しないため，`jacobian = "sparse"`，`solver = "cg"` を設定しています（`gym_modules/mjlab/squat/config/g1_23dof/env_cfgs.py`）．

## ライセンス <a id="license"></a>

`gym_modules/mjlab/`，`assets/robots/unitree_g1_mjlab/` および `tasks/mjlab_train.py`，`tasks/mjlab_play.py`，`tasks/mjlab_list_envs.py` は [unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)（Apache License 2.0）に由来するコード・モデルを含み，同ライセンスに従います．ライセンス全文は [`gym_modules/mjlab/LICENSE`](gym_modules/mjlab/LICENSE)，由来と変更点は [`gym_modules/mjlab/NOTICE.md`](gym_modules/mjlab/NOTICE.md) を参照してください．
