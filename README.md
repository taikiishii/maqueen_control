# Maqueen Gesture Control

Webカメラを使ったハンドジェスチャーで、micro:bit搭載ロボット「Maqueen」をBluetooth制御するPythonプロジェクトです。
MediaPipeによる手掌検出と機械学習（ランダムフォレスト）を組み合わせ、カスタマイズ可能なジェスチャー認識を実現しています。

## 特徴
- **クロスプラットフォーム対応**: Windows, Mac, Linuxで動作します。
- **簡単セットアップ**: Bluetoothデバイスのスキャンと設定保存機能付き。
- **学習機能**: 自分の手でジェスチャーデータを収集し、モデルをトレーニングできます。
- **安定化機能**: 認識のブレを防ぐフィルタリング機能を搭載。

## 必要要件
以下のPythonライブラリが必要です。

```bash
pip install opencv-python mediapipe bleak scikit-learn numpy
```

## 使い方

### 1. Bluetooth設定 (初回のみ)
近くにあるmicro:bitを検索し、接続先アドレスとして保存します。
```bash
python control.py --scan
```
micro:bitを選択すると、アドレスが `bt_config.json` に保存されます。

### 2. データ収集
自分の手のジェスチャーを学習させるためのデータを収集します。
```bash
python control.py --collect
```
- カメラが起動します。
- **nキー**: 次のジェスチャーへ切り替え
- **pキー**: 前のジェスチャーへ切り替え
- **スペースキー**: データを記録（各50〜100枚程度推奨）
- **sキー**: 保存して終了

収集するジェスチャー: `Forward`, `Back`, `Right`, `Left`, `Stop`

### 3. モデルのトレーニング
収集したデータを使って認識モデルを作成します。
```bash
python control.py --train
```
成功すると `gesture_model.pkl` が生成されます。

### 4. コントロール実行 (メイン機能)
ジェスチャー認識を開始し、ロボットを制御します。
```bash
python control.py
```
- カメラに向かって手をかざしてください。
- 認識されたジェスチャーに応じてBluetoothコマンドが送信されます。

**ジェスチャーとコマンドの対応:**
- `Forward` -> 'f' (前進)
- `Back`    -> 'b' (後退)
- `Right`   -> 'r' (右旋回)
- `Left`    -> 'l' (左旋回)
- `Stop`    -> 's' (停止)

終了するには画面上で **qキー** を押してください。

### データの運用について
- **リセット**: 収集データとモデルを削除してやり直したい場合
  ```bash
  python control.py --reset
  ```

## トラブルシューティング
- **Bluetooth接続エラー**: Windowsの場合、環境によっては接続に失敗することがあります。PCのBluetooth設定を確認してください。
- **カメラが開かない**: 複数のカメラがある場合、スクリプト内の `get_camera_index` でインデックスが自動選択されますが、手動調整が必要な場合もあります。
