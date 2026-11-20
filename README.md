# NGS R1 GYM

## セットアップ

1. ロボットモデルのサブモジュールを初期化します．
   ```bash
   git submodule update --init --recursive
   ```

1. Pixi 環境をインストールします．
   ```bash
   pixi install
   ```
   
1. PyTorch と CUDA が利用可能か確認します．
   ```bash
   pixi run python tests/check_pytorch.py
   ```
   >>> [!tip]
   出力に CUDA デバイスが利用可能と表示されたら成功です．出力例：
   ```text
   Pytorch version: 2.14.1
   CUDA is available.
   Device: NVIDIA GeForce RTX 3060 Laptop GPU
   ```
   >>>

1. サブモジュール内の Unitree R1 の MJCF モデルを Genesis に読み込み，スポーンします．
   ```bash
   pixi run python -m tests.check_genesis -v
   ```
   Genesis ビューアを表示するには `-v` または `--viewer` を，動画を保存するには `-r` または `--record`（例：`pixi run python -m tests.check_genesis -r logs/tests_check_genesis.mp4`）を指定します．
   |`-v` オプションを付与したときの動作結果|
   |:---:|
   |<img width=50% src="https://i.imgur.com/sPw27AE.gif"/>|

1. 地形検証は以下のコマンドで実施します．
   ```bash
   pixi run python -m tests.check_terrain -t config/terrain/stepping_stones_terrain.yaml
   ```
   >>> [!tip]
   引数 `-t` または `--terrain` で地形検証用コンフィグを相対パスで指定します．`-r`（例：`-r logs/tests_check_terrain.mp4`）を指定するとヘッドレス録画を実行します．
   >>>

# 学習

1. r1_walk タスクの学習を開始します（既定では `config/env/r1_walk.yaml` と `config/train/r1_ppo.yaml` を読み込み，PPO で 50,000 イテレーション学習します）．
   ```bash
   pixi run python -m tasks.train --max_iterations 50000
   ```
   専用マシンで並列環境数を増やして本格学習を行う場合の実行例：
   ```bash
   pixi run python -m tasks.train --num_envs 8192 --max_iterations 50000
   ```
   主なオプションは以下の通りです．

   |オプション|説明|既定値|
   |:---|:---|:---|
   |`--num_envs`|並列環境数|コンフィグ値|
   |`--max_iterations`|最大イテレーション数|コンフィグ値|
   |`-v`，`--viewer`|Genesis ビューアを表示|無効|
   |`--headless`|ヘッドレスで実行（`-v` より優先）|無効|
   |`--terrain`|地形コンフィグのパス|なし|
   |`--env_cfg`|環境コンフィグのパス|`config/env/r1_walk.yaml`|
   |`--train_cfg`|学習コンフィグのパス|`config/train/r1_ppo.yaml`|
   |`--robot_cfg`|ロボットコンフィグのパス|`config/robot/unitree_r1.yaml`|
   |`--resume`|再開するチェックポイントのパス|なし|
   |`--seed`|乱数シード|`42`|
   |`--device`|実行デバイス|`cuda:0`|

1. 学習結果は以下に保存されます．
   - `logs/r1_walk/<タイムスタンプ>/`: ログおよび `model_final.pt`
   - `logs/checkpoints/model_latest.pt`: 最新モデル

1. 学習を再開する場合は `--resume` にチェックポイントを指定します．
   ```bash
   pixi run python -m tasks.train --resume logs/checkpoints/model_latest.pt
   ```

1. TensorBoard の起動
   ```bash
   pixi run tensorboard --logdir ./logs/r1_walk
   ```

# 評価

1. 学習済みモデルで r1_walk タスクを評価します．
   ```bash
   pixi run python -m tasks.eval -v
   ```
   既定では `logs/checkpoints/model_latest.pt` を読み込み，500 ステップ推論して歩容の定量評価結果を標準出力に表示します．
   主なオプションは以下の通りです．

   |オプション|説明|既定値|
   |:---|:---|:---|
   |`-c`，`--checkpoint`|評価するチェックポイントのパス|`logs/checkpoints/model_latest.pt`|
   |`-v`，`--viewer`|Genesis ビューアを表示|無効|
   |`-r`，`--record`|評価結果を録画する動画ファイルのパス|なし|
   |`--command`|固定速度コマンド `vx vy wz`|なし|
   |`--push`|周期的な外乱プッシュを印加|無効|
   |`--push_vel`|プッシュの最大水平速度摂動 [m/s]|`0.35`|
   |`--push_interval`|プッシュの印加周期 [s]|`3.0`|
   |`--num_envs`|並列環境数|`1`|
   |`--camera_env`|カメラ追従・ビューア初期注視対象の環境インデックス|ランダム抽選|
   |`--steps`|推論ステップ数|`500`|
   |`--no_vectors`|ビューア表示・録画時のベクトル矢印の描画を無効化|無効|
   |`--device`|実行デバイス|`cuda:0`|
   |`--terrain`|地形コンフィグのパス|なし|
   |`--env_cfg`|環境コンフィグのパス|`config/env/r1_walk.yaml`|
   |`--train_cfg`|学習コンフィグのパス|`config/train/r1_ppo.yaml`|
   |`--robot_cfg`|ロボットコンフィグのパス|`config/robot/unitree_r1.yaml`|

1. 速度コマンドを固定して動画を保存する場合は，以下のように実行します．
   ```bash
   pixi run python -m tasks.eval --command 0.6 0.0 0.0 -r logs/eval_latest.mp4
   ```

1. 外乱に対する復帰挙動を評価する場合は `--push` を指定します．
   ```bash
   pixi run python -m tasks.eval --push --push_vel 0.35 --push_interval 3.0
   ```

1. 学習後の定量・動画検証（7 シナリオ一式）は以下のコマンドリファレンスで実施します．

   - ランダムコマンド（複数並列評価）：
     ```bash
     pixi run python -m tasks.eval --num_envs 16 --camera_env 0 -r logs/eval_random.mp4
     ```
   - 前進歩行：
     ```bash
     pixi run python -m tasks.eval --command 0.6 0.0 0.0 -r logs/eval_forward.mp4
     ```
   - 後退歩行：
     ```bash
     pixi run python -m tasks.eval --command -0.4 0.0 0.0 -r logs/eval_backward.mp4
     ```
   - 横歩き：
     ```bash
     pixi run python -m tasks.eval --command 0.0 0.25 0.0 -r logs/eval_lateral.mp4
     ```
   - その場旋回：
     ```bash
     pixi run python -m tasks.eval --command 0.0 0.0 0.5 -r logs/eval_turn.mp4
     ```
   - 静止保持：
     ```bash
     pixi run python -m tasks.eval --command 0.0 0.0 0.0 -r logs/eval_stand.mp4
     ```
   - 外乱プッシュ復帰：
     ```bash
     pixi run python -m tasks.eval --command 0.0 0.0 0.0 --push --push_vel 0.35 --push_interval 3.0 -r logs/eval_push_recovery.mp4
     ```

1. 評価結果として，目標／実測速度，並進・旋回 RMSE および追従率，骨盤および胴体姿勢（Pelvis / Torso RPY），関節誤差・腰および股ヨー平均角，足間距離，クリアランス，足裏傾き，ヨー角ドリフト，接地反力，平均水平速度，および転倒内訳（`fall_down` / `excess_tilt`）の 14 項目が標準出力に表示されます．

1. ビューア表示（`-v`）または録画（`-r`）時には，ロボット周辺に以下のベクトルが矢印として描画されます．
   なお，矢印はカメラ対象として選択された環境（指定またはランダム抽選）のみを対象とし，`--no_vectors` で非表示にできます．

   <img src="https://i.imgur.com/Vkn6Ifp.png"/>

   |色|ベクトル|意味|描画位置|
   |:---|:---|:---|:---|
   |🟢|目標速度|ボディ座標系の速度コマンド $`(v_x^*, v_y^*)`$ をワールド座標系に変換したもの．ロボットが進むべき方向と速さを表します．|ベース上方 0.52 m|
   |🔵|実測速度|ベースの実際の水平速度 $`(v_x, v_y)`$．緑の矢印に近いほど，速度追従ができています．|ベース上方 0.56 m|
   |🟡|旋回指令|ヨー角速度コマンド $`\omega_z^*`$ の回転方向．絶対値が 0.05 を超えるときのみ，骨盤前縁に接線方向の矢印として表示されます．|骨盤前縁|
   |🟠|足の接地反力|左右の足にかかる 3 次元の接触力．長さは力の大きさに比例し，体重相当（276.5 N）が 0.7 m になります．力が 5 N 以下のとき（遊脚時）は表示されません．|足首の少し下|
   |🔴|接地反力の超過|接地反力が許容上限（既定 360 N）を超えたときに，橙の矢印が赤に変わります．過大な着地衝撃の目安です．|足首の少し下|
   |🟣|外乱プッシュ|`--push` 指定時に印加された速度外乱の方向と大きさ．印加後 0.6 秒間表示されます．|ベース上方 0.15 m|

   >>> [!note]
   速度矢印の長さは，実際の速度 [m/s] に 0.8 を乗じた値（m）です．外乱の矢印は速度摂動に 1.5 を乗じた値です．
   >>>
