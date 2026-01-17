import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import json


class GestureRecognizer:
    def __init__(self, model_path='gesture_model.pkl'):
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
    
    def save_model(self):
        """訓練済みモデルを保存"""
        if self.model is not None:
            with open(self.model_path, 'wb') as f:
                pickle.dump(self.model, f)
            print(f"モデルを保存しました: {self.model_path}")
    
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


def collect_training_data(data_dir='gesture_data'):
    """
    ジェスチャーのトレーニングデータを収集
    
    Args:
        data_dir: データ保存ディレクトリ
    """
    # データディレクトリを作成
    os.makedirs(data_dir, exist_ok=True)
    
    # カメラを開く
    cap = cv2.VideoCapture(0)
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


def main():
    """メイン関数 - カメラからジェスチャーを認識"""
    # カメラを開く
    cap = cv2.VideoCapture(0)
    recognizer = GestureRecognizer()
    
    if recognizer.model is None:
        print("警告: モデルが読み込まれていません")
        print("先にデータ収集とモデルのトレーニングを行ってください")
        print("\nデータ収集: python gesture.py --collect")
        print("モデル訓練: python gesture.py --train")
        cap.release()
        return
    
    print("ジェスチャー認識を開始します。'q'キーで終了します。")
    print(f"\n認識可能なジェスチャー: {', '.join(recognizer.gesture_labels)}")
    
    previous_gesture = None
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("カメラフレームの取得に失敗しました")
                continue
            
            # フレームを左右反転（鏡像）
            frame = cv2.flip(frame, 1)
            
            # ジェスチャーを認識
            processed_frame, gesture, landmarks = recognizer.process_frame(frame)
            
            # 結果を表示
            cv2.imshow('Gesture Recognition', processed_frame)
            
            # ジェスチャーが変化した時だけコンソールに出力
            if gesture != previous_gesture:
                if gesture:
                    print(f"認識: {gesture}")
                previous_gesture = gesture
            
            # 'q'キーで終了
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.release()
        print("\nプログラムを終了しました")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--collect':
            # データ収集モード
            collect_training_data()
        elif sys.argv[1] == '--train':
            # モデル訓練モード
            train_model()
        else:
            print("使用方法:")
            print("  python gesture.py --collect  # データ収集")
            print("  python gesture.py --train    # モデル訓練")
            print("  python gesture.py            # ジェスチャー認識")
    else:
        # 通常の認識モード
        main()
