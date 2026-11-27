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

1. **`g1_walk` および `walk_crouch` タスクの PPO 学習開始**<br>
   既定の `walk` タスクでは `config/env/g1_walk.yaml` と `config/train/g1_ppo.yaml`（XZ 左右対称データ拡張＋ミラー損失有効）を読み込み，`--robot_model` に応じたロボット YAML（`config/robot/unitree_g1_23dof.yaml` または `config/robot/unitree_g1_29dof.yaml`）を使用して全身制御を学習します．`--task walk_crouch` を指定すると `config/env/g1_walk_crouch.yaml` と `config/train/g1_ppo_walk_crouch.yaml` を読み込み，下半身 12 関節制御＋目標ベース高さ指令（`0.55` ～ `0.78 m`）＋上肢ポーズランダム化によるしゃがみ歩行を学習します．
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --max_iterations 3000
   ```
   29-DOF モデルを学習する場合:
   ```bash
   pixi run python -m tasks.train --robot_model g1_29dof --max_iterations 3000
   ```
   しゃがみ歩行（`walk_crouch`）タスクを学習する場合:
   ```bash
   pixi run python -m tasks.train --task walk_crouch --robot_model g1_23dof --max_iterations 5000
   ```
   ```bash
   pixi run python -m tasks.train --task walk_crouch --robot_model g1_29dof --max_iterations 5000
   ```
   主なオプションは以下の通りです．

   |オプション|説明|既定値|
   |:---|:---|:---|
   |`--task`|学習タスク種別（`walk` / `walk_crouch`）|`walk`|
   |`--robot_model`|Unitree G1 モデル種別（`g1_23dof` / `g1_29dof`）|`g1_23dof`|
   |`--num_envs`|並列環境数|コンフィグ値（`4096`）|
   |`--max_iterations`|最大学習イテレーション数|コンフィグ値（`50000`）|
   |`-v`，`--viewer`|リアルタイム推論ライブビューアを起動|無効|
   |`--terrain`|地形コンフィグのパス|なし|
   |`--env_cfg`|環境コンフィグのパス|タスクに応じたコンフィグ|
   |`--train_cfg`|学習コンフィグのパス|タスクに応じたコンフィグ|
   |`--robot_cfg`|ロボットコンフィグのパス|`config/robot/unitree_<robot_model>.yaml`|
   |`--resume`|再開するチェックポイントのパス|なし|
   |`--seed`|乱数シード|`42`|
   |`--device`|実行デバイス|`cuda:0`|

1. **保存先ディレクトリとチェックポイント**<br>
   - `logs/<robot_model>_<task>/<タイムスタンプ>/`: ログおよび `model_final.pt`
   - `walk` 最新チェックポイント: `logs/checkpoints/model_latest_<robot_model>.pt` および `logs/checkpoints/model_latest.pt`
   - `walk_crouch` 最新チェックポイント: `logs/checkpoints/model_latest_<robot_model>_walk_crouch.pt` および `logs/checkpoints/model_latest_walk_crouch.pt`

1. **学習再開および TensorBoard 起動**<br>
   ```bash
   pixi run python -m tasks.train --robot_model g1_23dof --resume logs/checkpoints/model_latest_g1_23dof.pt
   ```
   ```bash
   pixi run tensorboard --logdir ./logs/g1_23dof_walk
   ```

## 評価 <a id="evaluation"></a>

1. **学習済みポリシーの評価実行**<br>
   `--task` と `--robot_model` に対応した最新モデルを読み込み，500 ステップ推論して生体力学定量評価（`walk_crouch` 時は目標ベース高さ追従 $`\text{RMSE}`$ も含む）を表示します．
   ```bash
   pixi run python -m tasks.eval --robot_model g1_23dof -r logs/eval_g1_23dof.mp4
   ```
   しゃがみ歩行ポリシーを高さ指定付きで評価する場合:
   ```bash
   pixi run python -m tasks.eval --task walk_crouch --robot_model g1_23dof --command 0.4 0.0 0.0 --height 0.60 -r logs/eval_walk_crouch.mp4
   ```
   主なオプションは以下の通りです．

   |オプション|説明|既定値|
   |:---|:---|:---|
   |`--task`|評価タスク種別（`walk` / `walk_crouch`）|`walk`|
   |`--robot_model`|Unitree G1 モデル種別（`g1_23dof` / `g1_29dof`）|`g1_23dof`|
   |`-c`，`--checkpoint`|評価するチェックポイントのパス|タスク・モデル別最新モデル|
   |`-v`，`--viewer`|Genesis ビューアを表示|無効|
   |`-r`，`--record`|評価結果を録画する動画ファイルのパス|なし|
   |`--command`|固定速度コマンド `vx vy wz`|なし|
   |`--height`|固定目標ベース高さコマンド [m]（`walk_crouch` 用）|なし|
   |`--push`|周期的な外乱プッシュを印加|無効|
   |`--push_vel`|プッシュの最大水平速度摂動 [m/s]|`0.35`|
   |`--push_interval`|プッシュの印加周期 [s]|`3.0`|
   |`--num_envs`|並列環境数|`1`|
   |`--camera_env`|カメラ追従・ビューア初期注視対象の環境インデックス|ランダム抽選|
   |`--steps`|推論ステップ数|`500`|
   |`--no_vectors`|ビューア表示・録画時のベクトル矢印描画を無効化|無効|
   |`--device`|実行デバイス|`cuda:0`|
   |`--terrain`|地形コンフィグのパス|なし|
   |`--env_cfg`|環境コンフィグのパス|タスクに応じたコンフィグ|
   |`--train_cfg`|学習コンフィグのパス|タスクに応じたコンフィグ|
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
   Genesis で学習したチェックポイント（`--task` および `--robot_model` に応じて自動選択）を単一プロセス上で起動した MuJoCo（`third_party/unitree_mujoco/unitree_robots/g1/scene_<23|29>dof.xml`）へ読み込み，`50 Hz` 推論＋`500 Hz` 物理ステップで検証します．
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --robot_model g1_23dof --command 0.6 0.0 0.0 -r logs/sim2sim_g1_23dof_forward.mp4
   ```
   しゃがみ歩行（`walk_crouch`）モデルを指定高さで評価する場合:
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --task walk_crouch --robot_model g1_23dof --command 0.4 0.0 0.0 --height 0.60 -v
   ```
   29-DOF モデルを評価・表示する場合:
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --task walk_crouch --robot_model g1_29dof --command 0.4 0.0 0.0 --height 0.60 -v
   ```

1. **リアルタイムキーボード操縦（`--teleop`）**<br>
   `--teleop` を付与すると専用の GLFW インタラクティブウィンドウが起動します．安全のため起動直後は **吊り下げ有効（ハング ON）かつポリシー停止状態（`PAUSED`）** で物理時間のみ進行しながら待機し，**`P` キーを押下して初めてポリシーが起動** します．`walk_crouch` タスクでは `U` / `J` / `I` キーにより目標高さを滑らかに連続制御できます．
   ```bash
   pixi run -e mujoco python -m tasks.sim2sim --task walk_crouch --robot_model g1_23dof --teleop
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
   |`U`（押し続け）|Crouching Up（目標高さ上昇）|`--height_rate`（既定 `0.15 m/s`）で滑らかに上昇|
   |`J`（押し続け）|Crouching Down（目標高さ下降）|`--height_rate` で滑らかにしゃがみ下降|
   |`I`（押下）|Init Pose（目標高さ基準復帰）|`nominal_base_height`（`0.78 m`）へステップ跳躍なしで滑らかに復帰|
   |`9`|ハング（吊り下げ）ON / OFF|既定は ON（吊り下げ状態）|
   |`7` / `8`|吊り下げ長さの短縮 / 延長|吊り下げ高さを `0.1 m` 単位で調整|
   |`P`|ポリシー起動／一時停止|起動時は停止状態（物理時間進行）で待機|
   |`X`|緊急停止（タスクキル）|即座に物理停止・ウィンドウ終了|

## Sim2Real 実機デプロイ（`-e mujoco` 環境） <a id="sim2real"></a>

> [!WARNING]
> 実機 Unitree G1 で実行する際は，必ずクレーン・ガントリーで吊り上げた状態かつ周囲の安全を確保し，ネットワークインタフェース名（`--interface`）を正しく指定してください．

1. **実機デプロイの実行（`g1_23dof` / `g1_29dof`）**<br>
   Unitree G1 と接続したネットワークインタフェース（例: `enp3s0`）を指定して `tasks.deploy` を起動します．起動時は `MotionSwitcherClient` により内蔵高レベル制御を自動解放し，全関節脱力（`ZERO_TORQUE`）状態で待機します．`walk_crouch` ポリシー（12 出力）時は下半身 12 関節をポリシー駆動し，装備された上肢関節（10 関節または 14 関節）は既定姿勢 `default_dof_pos` を PD 保持（`mode=1`）します．
   ```bash
   pixi run -e mujoco python -m tasks.deploy --interface enp3s0 --robot_model g1_23dof
   ```
   `walk_crouch` ポリシー（29-DOF 例）をデプロイする場合:
   ```bash
   pixi run -e mujoco python -m tasks.deploy --task walk_crouch --interface enp3s0 --robot_model g1_29dof
   ```

1. **実機安全ステート遷移とワイヤレスリモコン操作**<br>

   |状態 / ボタン / スティック|動作|安全機構・マッピング仕様|
   |:---|:---|:---|
   |`ZERO_TORQUE`|全関節脱力状態で通信・稼働域を確認|全モータ `kp=0, kd=0` 維持（仰向け待機可）|
   |`Start` ボタン|Locked Stand（`DEFAULT_POS`）へ遷移|`--init_duration`（既定 `3.0 s`）かけて立位姿勢へ線形補間・保持（仰向け可）|
   |`A` ボタン（直立時）|`RUNNING_POLICY` へ遷移|持ち上げて直立確認後，`50 Hz` で Actor 推論・スティック指令を実行|
   |`B` ボタン|Locked Stand（`DEFAULT_POS`）へ復帰|脱力せずポリシー推論のみ停止し，目標高さも基準値へ戻して立位保持（`A` で再開可）|
   |`Select` / `L1+R1`|`DAMPING_STOP` へ即座に遷移|安全ダンピング減速後，全脱力して終了|
   |右スティック上下（`ry`）|前後移動（Forward / Back）|`vx = +ry * max_cmd[0]`|
   |右スティック左右（`rx`）|左右移動（Right / Left）|`vy = -rx * max_cmd[1]`|
   |左スティック左右（`lx`）|旋回（CW / CCW）|`wz = -lx * max_cmd[2]`|
   |左スティック上下（`ly`）|しゃがみ・立ち上がり（Crouching Up / Down）|目標高さゴールを更新し `--height_rate` で滑らかに追従|
   |十字キー `Up` ボタン|立位基準高さへ復帰|`--height_rate` レート制限で `nominal_base_height` へ滑らかにランプ復帰（急跳躍防止）|

> [!NOTE]
> 歩行中（`RUNNING_POLICY`）の傾斜角超過（`--max_tilt_deg` 既定 `45.0°`）または `rt/lowstate` 受信途絶（`0.25 s` 超過）を検知した場合は，自動的に `DAMPING_STOP` へ遷移します．CycloneDDS $`\text{Data Distribution Service}`$ の `KeepLast(1)` ポーリング受信・`--cpu_threads`（既定 `1`）・`RUNNING_POLICY` 中の循環 GC $`\text{Garbage Collection}`$ 抑止により高頻度通信下の遅延スパイクを防いでいます．実機運用時は推論スパイク回避のため既定の `--device cpu`，ホスト PC の AC $`\text{Alternating Current}`$ 電源接続または CPU $`\text{Central Processing Unit}`$ ガバナ `performance` 設定，USB-Ethernet 接続時のオートサスペンド無効化を徹底してください．

1. **実機未接続時のループバック（`lo`）結合テストおよびログ診断**<br>
   実機が手元にない場合でも，端末 1 で MuJoCo-DDS シミュレータを起動し，端末 2 から `--interface lo --skip_motion_switcher --dry_run_lo` を実行することで全ステート遷移を検証できます（`--dry_run_lo` は安全上 `lo` インタフェース以外では拒否されます）．
   実行時は既定で `logs/deploy/<robot_model>_<timestamp>/telemetry.npz` に全 50 Hz テレメトリが自動保存され（`--no_log` で無効化可），`--analyze_log` で診断サマリを確認できます．
   ```bash
   pixi run -e mujoco python -m tasks.mujoco_sim --robot_model g1_23dof --elastic_band --domain_id 1 --interface lo --duration 10
   ```
   ```bash
   pixi run -e mujoco python -m tasks.deploy --interface lo --domain_id 1 --robot_model g1_23dof --skip_motion_switcher --dry_run_lo --dry_run_duration 6.0
   ```
   ```bash
   pixi run -e mujoco python -m tasks.deploy --analyze_log logs/deploy/<ディレクトリ>/telemetry.npz
   ```
