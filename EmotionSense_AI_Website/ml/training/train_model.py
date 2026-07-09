"""
EmotionSense AI – Model Training Script
Trains a CNN + Bidirectional LSTM model on RAVDESS, TESS, and EMO-DB datasets.

Usage:
    python train_model.py --data_dir ./datasets --epochs 50 --batch_size 32
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, LSTM, Bidirectional, Conv1D, MaxPooling1D,
    Dropout, BatchNormalization, Reshape, Input
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# ─── CONFIG ───────────────────────────────────────────────────
EMOTIONS = ["angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprise"]
SAMPLE_RATE = 22050
N_MFCC = 40
MAX_DURATION = 3.0   # seconds (trim/pad to fixed length)
N_FEATURES = 180     # MFCC(40) + Chroma(12) + Mel(128)

# ─── FEATURE EXTRACTION ───────────────────────────────────────
def extract_features(file_path):
    """Extract MFCC, Chroma, and Mel-spectrogram features."""
    try:
        audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=MAX_DURATION)
        # Pad or truncate to fixed length
        target_length = int(SAMPLE_RATE * MAX_DURATION)
        if len(audio) < target_length:
            audio = np.pad(audio, (0, target_length - len(audio)))
        else:
            audio = audio[:target_length]

        audio, _ = librosa.effects.trim(audio, top_db=20)
        audio = librosa.util.normalize(audio)

        # MFCC – 40 features
        mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC).T, axis=0)
        # Chroma – 12 features
        chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)
        # Mel spectrogram – 128 features
        mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128).T, axis=0)

        return np.hstack([mfcc, chroma, mel])
    except Exception as e:
        print(f"[!] Error processing {file_path}: {e}")
        return None

# ─── DATASET LOADING ──────────────────────────────────────────
def load_ravdess(data_dir):
    """Load RAVDESS dataset. Filename format: 03-01-05-01-01-01-12.wav"""
    ravdess_emotions = {
        "01": "neutral", "02": "calm", "03": "happy", "04": "sad",
        "05": "angry", "06": "fearful", "07": "disgust", "08": "surprise"
    }
    features, labels = [], []
    for f in glob.glob(os.path.join(data_dir, "RAVDESS", "**", "*.wav"), recursive=True):
        code = os.path.basename(f).split("-")[2]
        emotion = ravdess_emotions.get(code)
        if emotion and emotion in EMOTIONS:
            feat = extract_features(f)
            if feat is not None:
                features.append(feat)
                labels.append(emotion)
    print(f"[RAVDESS] Loaded {len(features)} samples")
    return features, labels

def load_tess(data_dir):
    """Load TESS dataset. Folder name contains emotion label."""
    features, labels = [], []
    for f in glob.glob(os.path.join(data_dir, "TESS", "**", "*.wav"), recursive=True):
        folder = os.path.dirname(f).split(os.sep)[-1].lower()
        emotion = None
        for e in EMOTIONS:
            if e in folder:
                emotion = e
                break
        if not emotion:
            if "pleasant" in folder: emotion = "happy"
        if emotion:
            feat = extract_features(f)
            if feat is not None:
                features.append(feat)
                labels.append(emotion)
    print(f"[TESS] Loaded {len(features)} samples")
    return features, labels

def load_emodb(data_dir):
    """Load EMO-DB dataset. Filename position 5 is emotion code."""
    emodb_emotions = {
        "W": "angry", "L": "calm", "E": "disgust", "A": "fearful",
        "F": "happy", "N": "neutral", "T": "sad"
    }
    features, labels = [], []
    for f in glob.glob(os.path.join(data_dir, "EMO-DB", "*.wav")):
        code = os.path.basename(f)[5].upper()
        emotion = emodb_emotions.get(code)
        if emotion:
            feat = extract_features(f)
            if feat is not None:
                features.append(feat)
                labels.append(emotion)
    print(f"[EMO-DB] Loaded {len(features)} samples")
    return features, labels

# ─── BUILD MODEL ──────────────────────────────────────────────
def build_model(n_features, n_classes):
    """Build CNN + Bidirectional LSTM model."""
    model = Sequential([
        Input(shape=(n_features,)),
        Reshape((n_features, 1)),

        # CNN block 1
        Conv1D(64, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        # CNN block 2
        Conv1D(128, kernel_size=3, activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.2),

        # Bidirectional LSTM
        Bidirectional(LSTM(256, return_sequences=False)),
        Dropout(0.3),

        # Dense layers
        Dense(128, activation="relu"),
        BatchNormalization(),
        Dropout(0.3),
        Dense(n_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# ─── PLOT TRAINING HISTORY ────────────────────────────────────
def plot_history(history, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Model Accuracy"); ax1.legend(); ax1.set_xlabel("Epoch")
    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("Model Loss"); ax2.legend(); ax2.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=150)
    print(f"[✓] Training curves saved")

# ─── MAIN ─────────────────────────────────────────────────────
def main(args):
    print("\n🎙️  EmotionSense AI – Model Training\n" + "─"*40)

    # Load data
    X, y = [], []
    for loader in [load_ravdess, load_tess, load_emodb]:
        fx, fy = loader(args.data_dir)
        X.extend(fx); y.extend(fy)

    X = np.array(X)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_cat = to_categorical(y_encoded)

    print(f"\n[✓] Total samples: {len(X)}")
    print(f"[✓] Features per sample: {X.shape[1]}")
    print(f"[✓] Classes: {list(le.classes_)}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_cat, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Build model
    model = build_model(X.shape[1], len(EMOTIONS))
    model.summary()

    # Callbacks
    callbacks = [
        EarlyStopping(patience=10, restore_best_weights=True, verbose=1),
        ModelCheckpoint("models/emotion_cnn_lstm.h5", save_best_only=True, verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-5, verbose=1)
    ]

    os.makedirs("models", exist_ok=True)

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1
    )

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n[✓] Test Accuracy: {acc*100:.2f}%  |  Loss: {loss:.4f}")

    y_pred = np.argmax(model.predict(X_test), axis=1)
    y_true = np.argmax(y_test, axis=1)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=le.classes_))

    plot_history(history, ".")
    print("\n[✓] Model saved to models/emotion_cnn_lstm.h5")
    print("[✓] Training complete!\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EmotionSense AI model")
    parser.add_argument("--data_dir", default="./datasets", help="Path to datasets folder")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    main(parser.parse_args())
