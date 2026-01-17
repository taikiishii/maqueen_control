import asyncio
import numpy as np
import pickle
import os
import sys
import threading
import queue
import time
import json
from collections import deque
from bleak import BleakClient, BleakScanner
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# プラットフォーム判定
IS_WINDOWS = sys.platform.startswith('win')
IS_LINUX = sys.platform.startswith('linux')
IS_MAC = sys.platform.startswith('darwin')

# Bluetooth設定
CONFIG_FILE = "bt_config.json"
DEFAULT_ADDRESS = "E5:FB:40:56:36:0C"
UART_RX_CHAR_UUID = "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

# 設定ファイルからアドレスを読み込み
def load_bluetooth_address():
    """設定ファイルからBluetoothアドレスを読み込み"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
                return config.get('address', DEFAULT_ADDRESS)
        except Exception as e:
            print(f"設定ファイルの読み込みエラー: {e}")
    return DEFAULT_ADDRESS

def save_bluetooth_address(address):
    """BluetoothアドレスをTM設定ファイルに保存"""
    try:
        config = {'address': address}
        with open(CONFIG_FILE, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"アドレスを保存しました: {CONFIG_FILE}")
    except Exception as e:
        print(f"設定ファイルの保存エラー: {e}")

ADDRESS = load_bluetooth_address()

# ジェスチャーとコマンドのマッピング
GESTURE_COMMANDS = {
    'Forward': 'f',
    'Back': 'b',
    'Right': 'r',
    'Left': 'l',
    'Stop': 's'
}


async def scan_bluetooth_devices(scan_duration=10.0):
    """
    Bluetooth LEデバイスをスキャン
    
    Args:
        scan_duration: スキャン時間（秒）
        
    Returns:
        list: 発見されたデバイスのリスト
    """
    print(f"\nBluetooth LEデバイスをスキャン中... ({scan_duration}秒)")
    print("近くのmicro:bitの電源を入れて、Bluetoothをオンにしてください。\n")
    
    devices = await BleakScanner.discover(timeout=scan_duration)
    
    # micro:bitのみをフィルタリング
    devices = [d for d in devices if d.name and "micro:bit" in d.name.lower()]
    
    if not devices:
        print("micro:bitが見つかりませんでした")
        return []
    
    print(f"\n{len(devices)}台のmicro:bitが見つかりました:\n")
    
    # micro:bitを表示
    numbered_devices = []
    for i, device in enumerate(devices, 1):
        name = device.name or "(名前なし)"
        address = device.address
        rssi = device.rssi if hasattr(device, 'rssi') else 'N/A'
        
        print(f"{i}. {name}")
        print(f"   アドレス: {address}")
        print(f"   信号強度: {rssi} dBm")
        print()
        
        numbered_devices.append(device)
    
    return numbered_devices


async def select_bluetooth_device():
    """
    Bluetooth LEデバイスをスキャンして選択
    
    Returns:
        str: 選択されたデバイスのアドレス（キャンセル時はNone）
    """
    devices = await scan_bluetooth_devices()
    
    if not devices:
        return None
    
    while True:
        try:
            choice = input("接続するデバイスの番号を入力してください (キャンセルは 'q'): ")
            
            if choice.lower() == 'q':
                print("キャンセルしました")
                return None
            
            device_num = int(choice)
            if 1 <= device_num <= len(devices):
                selected_device = devices[device_num - 1]
                address = selected_device.address
                name = selected_device.name or "(名前なし)"
                
                print(f"\n選択: {name} ({address})")
                
                # 設定を保存するか確認
                save_choice = input("このアドレスを保存しますか？ (y/n): ")
                if save_choice.lower() in ['y', 'yes']:
                    save_bluetooth_address(address)
                
                return address
            else:
                print(f"1から{len(devices)}の番号を入力してください")
        except ValueError:
            print("有効な番号を入力してください")
        except KeyboardInterrupt:
            print("\nキャンセルしました")
            return None


def get_camera_index():
    """
    プラットフォームに応じた適切なカメラインデックスを取得
    
    Returns:
        int: カメラデバイスのインデックス
    """
    # Linuxでは/dev/video0が一般的
    # Windowsでは0が一般的
    # Macでは0が一般的
    return 0


def open_camera(camera_index=None):
    """
    カメラを開く（クロスプラットフォーム対応）
    
    Args:
        camera_index: カメラのインデックス（Noneの場合は自動検出）
        
    Returns:
        cv2.VideoCapture: カメラオブジェクト
    """
    if camera_index is None:
        camera_index = get_camera_index()
    
    import cv2
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        print(f"警告: カメラ {camera_index} を開けませんでした")
        # 別のカメラを試す
        for i in range(5):
            if i == camera_index:
                continue
            print(f"カメラ {i} を試しています...")
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                print(f"カメラ {i} を使用します")
                return cap
        
        raise RuntimeError("利用可能なカメラが見つかりませんでした")
    
    return cap


class GestureStabilizer:
    """ジェスチャー認識の安定化クラス"""
    
    def __init__(self, window_size=10, min_confidence=0.6):
        """
        Args:
            window_size: 過去の認識結果を保持するフレーム数
            min_confidence: ジェスチャーを確定する最小信頼度（多数決の割合）
        """
        self.window_size = window_size
        self.min_confidence = min_confidence
        self.gesture_history = deque(maxlen=window_size)
        self.confirmed_gesture = None
        self.last_gesture_time = time.time()
        self.min_gesture_duration = 0.3  # 最小ジェスチャー持続時間（秒）
    
    def update(self, gesture):
        """
        新しいジェスチャーを追加して安定化されたジェスチャーを返す
        
        Args:
            gesture: 認識されたジェスチャー（Noneの場合もある）
            
        Returns:
            str or None: 安定化されたジェスチャー
        """
        # 履歴に追加
        self.gesture_history.append(gesture)
        
        # 履歴が十分に溜まっていない場合
        if len(self.gesture_history) < self.window_size // 2:
            return self.confirmed_gesture
        
        # Noneを除いた有効なジェスチャーのみをカウント
        valid_gestures = [g for g in self.gesture_history if g is not None]
        
        if not valid_gestures:
            # 有効なジェスチャーがない場合
            return self.confirmed_gesture
        
        # 最頻値を取得
        from collections import Counter
        gesture_counts = Counter(valid_gestures)
        most_common_gesture, count = gesture_counts.most_common(1)[0]
        
        # 信頼度を計算（最頻値の出現割合）
        confidence = count / len(self.gesture_history)
        
        # 十分な信頼度がある場合
        if confidence >= self.min_confidence:
            current_time = time.time()
            
            # 新しいジェスチャーの場合
            if most_common_gesture != self.confirmed_gesture:
                # 最小持続時間をチェック
                if current_time - self.last_gesture_time >= self.min_gesture_duration:
                    self.confirmed_gesture = most_common_gesture
                    self.last_gesture_time = current_time
                    return self.confirmed_gesture
            else:
                # 同じジェスチャーが継続している場合
                return self.confirmed_gesture
        
        return self.confirmed_gesture
    
    def reset(self):
        """履歴をクリア"""
        self.gesture_history.clear()
        self.confirmed_gesture = None
        self.last_gesture_time = time.time()


class GestureRecognizer:
    def __init__(self, model_path='gesture_model.pkl'):
        import mediapipe as mp
        """MediaPipeを使った手のジェスチャー認識クラス（機械学習ベース）"""
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # ジェスチャーのラベル
        self.gesture_labels = ['Forward', 'Back', 'Right', 'Left', 'Stop']
        
        # 機械学習モデル
        self.model = None
        self.model_path = model_path
        
        # モデルが存在すれば読み込む
        if os.path.exists(model_path):
            self.load_model()
    
    def extract_landmarks(self, hand_landmarks):
        """
        手のランドマークから特徴量を抽出
        
        Args:
            hand_landmarks: MediaPipeの手のランドマーク
            
        Returns:
            numpy.ndarray: 特徴量（21個のランドマーク × 3次元 = 63次元）
        """
        landmarks = hand_landmarks.landmark
        features = []
        
        # 各ランドマークのx, y, z座標を特徴量として使用
        for landmark in landmarks:
            features.extend([landmark.x, landmark.y, landmark.z])
        
        return np.array(features)
    
    def normalize_landmarks(self, landmarks):
        """
        ランドマークを正規化（手首を原点として相対位置に変換）
        
        Args:
            landmarks: 63次元の特徴量
            
        Returns:
            numpy.ndarray: 正規化された特徴量
        """
        # 3次元座標に再構成
        coords = landmarks.reshape(21, 3)
        
        # 手首（ランドマーク0）を原点とする
        wrist = coords[0]
        normalized = coords - wrist
        
        # スケールを正規化（手のサイズの違いを吸収）
        max_dist = np.max(np.linalg.norm(normalized, axis=1))
        if max_dist > 0:
            normalized = normalized / max_dist
        
        return normalized.flatten()
    
    def predict_gesture(self, hand_landmarks):
        """
        手のランドマークからジェスチャーを予測
        
        Args:
            hand_landmarks: MediaPipeの手のランドマーク
            
        Returns:
            str: 予測されたジェスチャー名（モデルが未訓練の場合はNone）
        """
        if self.model is None:
            return None
        
        # 特徴量を抽出して正規化
        features = self.extract_landmarks(hand_landmarks)
        features = self.normalize_landmarks(features)
        
        # 予測
        prediction = self.model.predict([features])[0]
        return self.gesture_labels[prediction]
    
    def process_frame(self, frame, show_landmarks=True):
        """
        フレームを処理してジェスチャーを認識
        
        Args:
            frame: OpenCVのフレーム画像
            show_landmarks: ランドマークを描画するかどうか
            
        Returns:
            tuple: (処理済みフレーム, 認識されたジェスチャー, ランドマーク)
        """
        import cv2
        # BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # MediaPipeで手を検出
        results = self.hands.process(rgb_frame)
        
        gesture = None
        hand_landmarks = None
        
        # 手が検出された場合
        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # ランドマークを描画
            if show_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS
                )
            
            # ジェスチャーを予測
            gesture = self.predict_gesture(hand_landmarks)
            
            # ジェスチャー名を画面に表示
            if gesture:
                cv2.putText(
                    frame, 
                    f"Gesture: {gesture}", 
                    (10, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1, 
                    (0, 255, 0), 
                    2
                )
        
        return frame, gesture, hand_landmarks
    
    def load_model(self):
        """訓練済みモデルを読み込み"""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            print(f"モデルを読み込みました: {self.model_path}")
        except Exception as e:
            print(f"モデルの読み込みに失敗しました: {e}")
    
    def release(self):
        """リソースを解放"""
        self.hands.close()


async def bluetooth_worker(command_queue, stop_event):
    """
    Bluetooth送信を処理するワーカー
    
    Args:
        command_queue: コマンドを受け取るキュー
        stop_event: 停止シグナル
    """
    print(f"{ADDRESS} に接続しています...")
    
    try:
        async with BleakClient(ADDRESS) as client:
            if not client.is_connected:
                print("❌ Bluetooth接続に失敗しました")
                return
            
            print("✅ Bluetooth接続成功！")
            
            while not stop_event.is_set():
                try:
                    # キューからコマンドを取得（タイムアウト付き）
                    command = command_queue.get(timeout=0.1)
                    
                    # コマンドを送信
                    message_to_send = command + "\n"
                    await client.write_gatt_char(UART_RX_CHAR_UUID, message_to_send.encode('utf-8'))
                    print(f"コマンド送信: '{command}'")
                    
                except queue.Empty:
                    # キューが空の場合は続行
                    await asyncio.sleep(0.01)
                except Exception as e:
                    print(f"送信エラー: {e}")
                    await asyncio.sleep(0.01)
    
    except Exception as e:
        print(f"Bluetoothエラー: {e}")


def run_bluetooth_thread(command_queue, stop_event):
    """
    別スレッドでBluetoothワーカーを実行
    """
    # Windowsの場合、スレッド内でもポリシーを設定
    if IS_WINDOWS:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(bluetooth_worker(command_queue, stop_event))


async def main():
    """メイン関数 - ジェスチャー認識でBluetooth制御"""
    import cv2
    # ジェスチャー認識の初期化
    recognizer = GestureRecognizer()
    
    if recognizer.model is None:
        print("エラー: モデルが読み込まれていません")
        print("先にデータ収集とモデルのトレーニングを行ってください")
        print("\nデータ収集: python control.py --collect")
        print("モデル訓練: python control.py --train")
        return
    
    # ジェスチャー安定化の初期化
    stabilizer = GestureStabilizer(window_size=10, min_confidence=0.7)
    
    # カメラを開く（クロスプラットフォーム対応）
    try:
        cap = open_camera()
    except RuntimeError as e:
        print(f"エラー: {e}")
        recognizer.release()
        return
    
    # コマンドキューと停止イベントを作成
    command_queue = queue.Queue()
    stop_event = threading.Event()
    
    # Bluetoothスレッドを開始
    bt_thread = threading.Thread(
        target=run_bluetooth_thread,
        args=(command_queue, stop_event),
        daemon=True
    )
    bt_thread.start()
    
    # Bluetooth接続完了を待つ
    await asyncio.sleep(2)
    
    # ウィンドウをリサイズ可能に設定
    cv2.namedWindow('Gesture Control', cv2.WINDOW_NORMAL)
    
    print("ジェスチャー認識による制御を開始します。'q'キーで終了します。")
    print(f"プラットフォーム: {sys.platform}")
    print(f"\n認識可能なジェスチャー: {', '.join(recognizer.gesture_labels)}")
    print("\nコマンドマッピング:")
    for gesture, cmd in GESTURE_COMMANDS.items():
        print(f"  {gesture} → '{cmd}'")
    print("\n安定化設定: ウィンドウサイズ={}, 最小信頼度={:.0%}".format(
        stabilizer.window_size, stabilizer.min_confidence))
    
    previous_confirmed_gesture = None
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("カメラフレームの取得に失敗しました")
                continue
            
            # フレームを左右反転（鏡像）
            frame = cv2.flip(frame, 1)
            
            # ジェスチャーを認識
            processed_frame, raw_gesture, landmarks = recognizer.process_frame(frame)
            
            # ジェスチャーを安定化
            confirmed_gesture = stabilizer.update(raw_gesture)
            
            # 生のジェスチャーと確定ジェスチャーを表示
            if raw_gesture:
                cv2.putText(
                    processed_frame,
                    f"Raw: {raw_gesture}",
                    (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (200, 200, 200),
                    2
                )
            
            if confirmed_gesture:
                cv2.putText(
                    processed_frame,
                    f"Confirmed: {confirmed_gesture}",
                    (10, 190),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
            
            # 最後に送信したコマンドを表示
            if previous_confirmed_gesture:
                cmd = GESTURE_COMMANDS.get(previous_confirmed_gesture, '?')
                cv2.putText(
                    processed_frame,
                    f"Last Command: '{cmd}'",
                    (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2
                )
            
            # 結果を表示
            cv2.imshow('Gesture Control', processed_frame)
            
            # 確定ジェスチャーが変化した時にコマンドをキューに追加
            if confirmed_gesture and confirmed_gesture != previous_confirmed_gesture:
                command = GESTURE_COMMANDS.get(confirmed_gesture)
                if command:
                    command_queue.put(command)
                    print(f"確定: {confirmed_gesture} → コマンド: '{command}'")
                    previous_confirmed_gesture = confirmed_gesture
            
            # 確定ジェスチャーがなくなった場合
            if not confirmed_gesture and previous_confirmed_gesture:
                previous_confirmed_gesture = None
            
            # 'q'キーで終了
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n終了します...")
                break
    
    except KeyboardInterrupt:
        print("\nCtrl+Cで終了します...")
    except Exception as e:
        print(f"エラーが発生しました: {e}")
    finally:
        # 停止シグナルを送信
        stop_event.set()
        
        # Bluetoothスレッドの終了を待つ
        bt_thread.join(timeout=2)
        
        cap.release()
        cv2.destroyAllWindows()
        recognizer.release()
        print("\nプログラムを終了しました")


def collect_training_data(data_dir='gesture_data'):
    """
    ジェスチャーのトレーニングデータを収集
    
    Args:
        data_dir: データ保存ディレクトリ
    """
    import cv2
    # データディレクトリを作成
    os.makedirs(data_dir, exist_ok=True)
    
    # カメラを開く（クロスプラットフォーム対応）
    try:
        cap = open_camera()
    except RuntimeError as e:
        print(f"エラー: {e}")
        return
    
    recognizer = GestureRecognizer()
    
    gesture_labels = recognizer.gesture_labels
    current_gesture_idx = 0
    current_gesture = gesture_labels[current_gesture_idx]
    
    # 収集したサンプル数
    samples_per_gesture = {}
    for label in gesture_labels:
        samples_per_gesture[label] = 0
    
    # データ保存用のリスト
    all_features = []
    all_labels = []
    
    # データファイルパス
    data_file = os.path.join(data_dir, 'training_data.npz')
    
    # 既存データがあれば読み込み
    if os.path.exists(data_file):
        data = np.load(data_file)
        all_features = data['features'].tolist()
        all_labels = data['labels'].tolist()
        for label in all_labels:
            samples_per_gesture[gesture_labels[label]] += 1
        print(f"既存データを読み込みました: {len(all_labels)}サンプル")
    
    print("\n=== ジェスチャーデータ収集モード ===")
    print(f"収集するジェスチャー: {', '.join(gesture_labels)}")
    print("\n操作方法:")
    print("  スペースキー: 現在のジェスチャーのサンプルを保存")
    print("  'n'キー: 次のジェスチャーに切り替え")
    print("  'p'キー: 前のジェスチャーに切り替え")
    print("  's'キー: データを保存して終了")
    print("  'q'キー: 保存せずに終了")
    print(f"\n目標: 各ジェスチャー50〜100サンプル")
    
    # ウィンドウをリサイズ可能に設定
    cv2.namedWindow('Data Collection', cv2.WINDOW_NORMAL)
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                continue
            
            # フレームを左右反転（鏡像）
            frame = cv2.flip(frame, 1)
            
            # 手を検出
            _, _, hand_landmarks = recognizer.process_frame(frame)
            
            # 情報を表示
            cv2.putText(frame, f"Current: {current_gesture}", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
            cv2.putText(frame, f"Samples: {samples_per_gesture[current_gesture]}", (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 全ジェスチャーのサンプル数を表示
            y_offset = 150
            for label in gesture_labels:
                color = (0, 255, 0) if label == current_gesture else (200, 200, 200)
                cv2.putText(frame, f"{label}: {samples_per_gesture[label]}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                y_offset += 35
            
            cv2.imshow('Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            # スペースキー: サンプルを保存
            if key == ord(' '):
                if hand_landmarks is not None:
                    features = recognizer.extract_landmarks(hand_landmarks)
                    features = recognizer.normalize_landmarks(features)
                    
                    all_features.append(features)
                    all_labels.append(current_gesture_idx)
                    samples_per_gesture[current_gesture] += 1
                    
                    print(f"{current_gesture}のサンプルを保存しました (合計: {samples_per_gesture[current_gesture]})")
                else:
                    print("手が検出されていません！")
            
            # 'n'キー: 次のジェスチャー
            elif key == ord('n'):
                current_gesture_idx = (current_gesture_idx + 1) % len(gesture_labels)
                current_gesture = gesture_labels[current_gesture_idx]
                print(f"\n現在のジェスチャー: {current_gesture}")
            
            # 'p'キー: 前のジェスチャー
            elif key == ord('p'):
                current_gesture_idx = (current_gesture_idx - 1) % len(gesture_labels)
                current_gesture = gesture_labels[current_gesture_idx]
                print(f"\n現在のジェスチャー: {current_gesture}")
            
            # 's'キー: 保存して終了
            elif key == ord('s'):
                if len(all_features) > 0:
                    np.savez(data_file,
                            features=np.array(all_features),
                            labels=np.array(all_labels))
                    print(f"\nデータを保存しました: {data_file}")
                    print(f"総サンプル数: {len(all_features)}")
                    for label in gesture_labels:
                        print(f"  {label}: {samples_per_gesture[label]}")
                else:
                    print("\n保存するデータがありません")
                break
            
            # 'q'キー: 終了
            elif key == ord('q'):
                print("\n保存せずに終了します")
                break
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.release()


def train_model(data_dir='gesture_data', model_path='gesture_model.pkl'):
    """
    収集したデータからモデルをトレーニング
    
    Args:
        data_dir: データ保存ディレクトリ
        model_path: モデル保存パス
    """
    data_file = os.path.join(data_dir, 'training_data.npz')
    
    if not os.path.exists(data_file):
        print(f"エラー: トレーニングデータが見つかりません: {data_file}")
        print("先にデータ収集を行ってください")
        return
    
    # データを読み込み
    print("データを読み込んでいます...")
    data = np.load(data_file)
    X = data['features']
    y = data['labels']
    
    print(f"総サンプル数: {len(X)}")
    
    gesture_labels = ['Forward', 'Back', 'Right', 'Left', 'Stop']
    for i, label in enumerate(gesture_labels):
        count = np.sum(y == i)
        print(f"  {label}: {count}サンプル")
    
    # データを訓練用とテスト用に分割
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n訓練データ: {len(X_train)}サンプル")
    print(f"テストデータ: {len(X_test)}サンプル")
    
    # ランダムフォレストモデルを訓練
    print("\nモデルを訓練しています...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    # モデルの評価
    print("\nモデルを評価しています...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n正解率: {accuracy * 100:.2f}%")
    print("\n詳細レポート:")
    print(classification_report(y_test, y_pred, target_names=gesture_labels))
    
    # モデルを保存
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nモデルを保存しました: {model_path}")


def reset_training_data(data_dir='gesture_data', model_path='gesture_model.pkl'):
    """
    収集したデータとモデルを削除
    
    Args:
        data_dir: データ保存ディレクトリ
        model_path: モデル保存パス
    """
    data_file = os.path.join(data_dir, 'training_data.npz')
    
    files_to_delete = []
    
    # データファイルの確認
    if os.path.exists(data_file):
        files_to_delete.append(data_file)
    
    # モデルファイルの確認
    if os.path.exists(model_path):
        files_to_delete.append(model_path)
    
    if not files_to_delete:
        print("削除するファイルがありません")
        return
    
    # 確認
    print("以下のファイルを削除します:")
    for file in files_to_delete:
        print(f"  - {file}")
    
    response = input("\n本当に削除しますか？ (yes/no): ")
    
    if response.lower() in ['yes', 'y']:
        for file in files_to_delete:
            try:
                os.remove(file)
                print(f"削除しました: {file}")
            except Exception as e:
                print(f"削除に失敗しました ({file}): {e}")
        print("\nリセット完了！")
        print("新しいデータ収集を開始できます: python control.py --collect")
    else:
        print("キャンセルしました")


async def scan_mode():
    """Bluetoothデバイススキャンモード"""
    address = await select_bluetooth_device()
    if address:
        print(f"\n選択されたアドレス: {address}")
        print(f"設定ファイル: {CONFIG_FILE}")
        print("\n次回起動時からこのアドレスが使用されます")


def run_async_with_windows_fix(coro):
    """
    Windowsでasyncio関数を実行（イベントループポリシー修正付き）
    
    Args:
        coro: 実行するコルーチン
    """
    if IS_WINDOWS:
        # Windowsの場合、既存のループをクリーンアップしてから新規作成
        try:
            # 既存のイベントループを取得して閉じる
            try:
                old_loop = asyncio.get_event_loop()
                if old_loop and not old_loop.is_closed():
                    old_loop.close()
            except RuntimeError:
                pass
            
            # 新しいポリシーを設定
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
            
            # 新しいループを作成して設定
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            
            try:
                # コルーチンを実行
                return new_loop.run_until_complete(coro)
            finally:
                # 後片付け
                try:
                    # 保留中のタスクをキャンセル
                    pending = asyncio.all_tasks(new_loop)
                    for task in pending:
                        task.cancel()
                    # キャンセルされたタスクを処理
                    new_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                except Exception:
                    pass
                finally:
                    new_loop.close()
        except Exception as e:
            print(f"イベントループエラー: {e}")
            raise
    else:
        # Windows以外は通常通り実行
        return asyncio.run(coro)


if __name__ == "__main__":
    import sys
    
    # Windowsの場合、最初にイベントループポリシーを設定（Bleak要件）
    if IS_WINDOWS:
        # Python 3.8以降のWindowsではProactorがデフォルトだが、
        # BleakはSelectorEventLoopを必要とする
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    # プラットフォーム情報の表示
    print(f"プラットフォーム: {sys.platform}")
    print(f"Python バージョン: {sys.version}")
    print(f"現在のBluetoothアドレス: {ADDRESS}\n")
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--collect':
            # データ収集モード
            collect_training_data()
        elif sys.argv[1] == '--train':
            # モデル訓練モード
            train_model()
        elif sys.argv[1] == '--reset':
            # データとモデルをリセット
            reset_training_data()
        elif sys.argv[1] == '--scan':
            # Bluetoothデバイススキャンモード
            asyncio.run(scan_mode())
        else:
            print("使用方法:")
            print("  python control.py --collect  # データ収集")
            print("  python control.py --train    # モデル訓練")
            print("  python control.py --reset    # データとモデルを削除")
            print("  python control.py --scan     # Bluetoothデバイスをスキャン")
            print("  python control.py            # ジェスチャー制御")
    else:
        # 通常の制御モード
        asyncio.run(main())
