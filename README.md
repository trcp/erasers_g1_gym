# NGS R1 GYM

## セットアップ {#setup}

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
   Genesis ビューアを表示するには，`-v` または `--viewer` を指定します．

1. 地形検証は以下のコマンドで実施します．
    ```bash
    pixi run python -m tests.check_terrain
    ```
