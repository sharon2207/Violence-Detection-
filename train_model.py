"""
Violence Detection Model Trainer
=================================
Trains a MobileNetV2-based violence classifier on the
"Real Life Violence Dataset" (2000 Violence + 2000 NonViolence videos).

Usage:
    python train_model.py

Outputs:
    violence_model.pth          - trained PyTorch model weights
    violence_model_meta.json    - accuracy/threshold metadata
"""

import os
import io
import json
import time
import zipfile
import random
import logging
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
ZIP_PATH     = r"archive (1).zip"
MODEL_OUT    = "violence_model.pth"
META_OUT     = "violence_model_meta.json"
CACHE_PATH   = "features_cache.npz"   # <-- cached features (skip re-extraction)
NUM_FRAMES   = 16       # frames sampled per video
IMG_SIZE     = 112      # resize to 112×112 for speed on CPU
BATCH_SIZE   = 32       # feature vectors per batch (not raw frames)
EPOCHS       = 20
LR           = 1e-3
SEED         = 42
DEVICE       = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(message)s",
                    datefmt="%H:%M:%S",
                    handlers=[
                        logging.FileHandler("training.log"),
                        logging.StreamHandler()
                    ])
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# IMAGE TRANSFORM (same as ImageNet pre-processing)
# ─────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────
# STEP 1 – BUILD FILE LIST FROM ZIP
# ─────────────────────────────────────────────
def build_file_list(zip_path):
    """Returns [(zip_member_path, label), ...] for all video entries."""
    entries = []
    with zipfile.ZipFile(zip_path, 'r') as zf:
        for name in zf.namelist():
            if name.endswith('.mp4'):
                lower = name.lower()
                if '/violence/v_' in lower:
                    entries.append((name, 1))
                elif '/nonviolence/nv_' in lower:
                    entries.append((name, 0))
    random.shuffle(entries)
    return entries


# ─────────────────────────────────────────────
# STEP 2 – FRAME SAMPLER
# ─────────────────────────────────────────────
def sample_frames_from_bytes(video_bytes, n_frames=NUM_FRAMES):
    """
    Decodes a video from bytes and returns n_frames evenly spaced RGB frames.
    Returns list of HxWx3 numpy arrays, or empty list on failure.
    """
    # Write to temp file because OpenCV can't decode from raw bytes on Windows
    tmp_path = "_tmp_video_.mp4"
    with open(tmp_path, 'wb') as f:
        f.write(video_bytes)

    frames = []
    try:
        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return frames

        indices = np.linspace(0, total - 1, n_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame_rgb)
        cap.release()
    except Exception:
        pass
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return frames


# ─────────────────────────────────────────────
# STEP 3 – FEATURE EXTRACTOR (MobileNetV2, frozen)
# ─────────────────────────────────────────────
def build_feature_extractor():
    """MobileNetV2 backbone (no top classifier) — 1280-dim output."""
    backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    # Remove classifier head; keep feature layers
    feature_extractor = nn.Sequential(*list(backbone.children())[:-1])
    feature_extractor.eval()
    for param in feature_extractor.parameters():
        param.requires_grad = False
    return feature_extractor.to(DEVICE)


@torch.no_grad()
def extract_video_feature(frames, feature_extractor):
    """
    Given a list of RGB numpy frames, returns a 1280-dim feature vector
    (mean-pooled over all frames).
    """
    if not frames:
        return None

    tensors = []
    for f in frames:
        try:
            t = TRANSFORM(f)
            tensors.append(t)
        except Exception:
            continue

    if not tensors:
        return None

    batch = torch.stack(tensors).to(DEVICE)           # (N, 3, H, W)
    feats = feature_extractor(batch)                   # (N, 1280, H, W)
    feats = nn.functional.adaptive_avg_pool2d(feats, (1, 1))  # (N, 1280, 1, 1)
    feats = feats.squeeze(-1).squeeze(-1)              # (N, 1280)
    video_feat = feats.mean(dim=0).cpu().numpy()       # (1280,)
    return video_feat


# ─────────────────────────────────────────────
# STEP 3b – FEATURE CACHE HELPERS
# ─────────────────────────────────────────────
def save_feature_cache(X, y, path=CACHE_PATH):
    """Save extracted features and labels to an .npz file."""
    np.savez_compressed(path, X=X, y=y)
    log.info(f"  Feature cache saved -> {path}  ({os.path.getsize(path)/1e6:.1f} MB)")


def load_feature_cache(path=CACHE_PATH):
    """Load cached features and labels.  Returns (X, y) or (None, None)."""
    if not os.path.exists(path):
        return None, None
    data = np.load(path)
    X, y = data["X"].astype(np.float32), data["y"].astype(np.int64)
    log.info(f"  Loaded feature cache from {path}  shape={X.shape}")
    return X, y


# ─────────────────────────────────────────────
# STEP 4 – EXTRACT ALL FEATURES
# ─────────────────────────────────────────────
def extract_all_features(zip_path, entries, feature_extractor):
    """
    Reads every video from zip, samples frames, extracts MobileNetV2 features.
    Returns X (np.array of shape [N, 1280]) and y (np.array of shape [N]).
    """
    X, y = [], []
    n = len(entries)

    log.info(f"Extracting features from {n} videos ...")
    log.info("This reads the zip file and may take 30-50 minutes on CPU. Please wait.\n")

    with zipfile.ZipFile(zip_path, 'r') as zf:
        for i, (member, label) in enumerate(entries):
            try:
                video_bytes = zf.read(member)
                frames = sample_frames_from_bytes(video_bytes, NUM_FRAMES)
                feat = extract_video_feature(frames, feature_extractor)

                if feat is not None:
                    X.append(feat)
                    y.append(label)

                if (i + 1) % 50 == 0 or (i + 1) == n:
                    pct = (i + 1) / n * 100
                    v_count = sum(y)
                    nv_count = len(y) - v_count
                    log.info(
                        f"  [{i+1:4d}/{n}] {pct:5.1f}%  "
                        f"Violence={v_count}  NonViolence={nv_count}  "
                        f"Errors={i+1-len(X)}"
                    )

            except Exception as e:
                log.warning(f"  Skipped {member}: {e}")
                continue

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int64)


# ─────────────────────────────────────────────
# STEP 5 – CLASSIFIER (MLP)
# ─────────────────────────────────────────────
class ViolenceMLP(nn.Module):
    def __init__(self, input_dim=1280, hidden_dim=256, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 2),   # 2 classes: NonViolence=0, Violence=1
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────
# STEP 6 – DATASET WRAPPER
# ─────────────────────────────────────────────
class FeatureDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────
# STEP 7 – TRAINING LOOP
# ─────────────────────────────────────────────
def train_classifier(X_train, y_train, X_val, y_val):
    model = ViolenceMLP().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3,
                                                      factor=0.5)
    criterion = nn.CrossEntropyLoss()

    train_ds = FeatureDataset(X_train, y_train)
    val_ds   = FeatureDataset(X_val,   y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

    best_val_acc = 0.0
    best_state   = None

    log.info(f"\nTraining MLP classifier for {EPOCHS} epochs ...")
    log.info(f"  Train: {len(train_ds)} | Val: {len(val_ds)}\n")

    for epoch in range(1, EPOCHS + 1):
        # ---- Train ----
        model.train()
        train_loss, correct, total = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total   += len(yb)

        train_acc  = correct / total
        train_loss /= total

        # ---- Validate ----
        model.eval()
        val_correct, val_total, val_loss = 0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                loss = criterion(out, yb)
                val_loss    += loss.item() * len(yb)
                val_correct += (out.argmax(1) == yb).sum().item()
                val_total   += len(yb)

        val_acc  = val_correct / val_total
        val_loss /= val_total

        scheduler.step(val_loss)

        log.info(
            f"  Epoch {epoch:02d}/{EPOCHS} | "
            f"Loss {train_loss:.4f} → Val {val_loss:.4f} | "
            f"Acc {train_acc:.4f} → Val {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    log.info(f"\n  Best val accuracy: {best_val_acc:.4f}")
    return model


# ─────────────────────────────────────────────
# STEP 8 – EVALUATE ON TEST SET
# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test):
    model.eval()
    ds     = FeatureDataset(X_test, y_test)
    loader = DataLoader(ds, batch_size=BATCH_SIZE)

    all_preds, all_probs = [], []
    with torch.no_grad():
        for xb, _ in loader:
            out   = model(xb.to(DEVICE))
            probs = torch.softmax(out, dim=1)[:, 1]   # P(violence)
            preds = out.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    log.info("\n" + "="*55)
    log.info("  TEST SET RESULTS")
    log.info("="*55)
    log.info(f"  Accuracy  : {acc:.4f}")
    log.info(f"  Precision : {prec:.4f}")
    log.info(f"  Recall    : {rec:.4f}")
    log.info(f"  F1-Score  : {f1:.4f}")
    log.info(f"\n  Confusion Matrix (NonViolence=0, Violence=1):")
    log.info(f"    {cm}")
    log.info("\n" + classification_report(y_test, y_pred,
             target_names=["NonViolence", "Violence"]))

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "confusion_matrix": cm.tolist(), "probabilities": y_prob.tolist()}


# ─────────────────────────────────────────────
# STEP 9 – SAVE MODEL + META
# ─────────────────────────────────────────────
def save_model(model, feature_extractor, metrics):
    # Save full model package (MLP weights + feature extractor state)
    package = {
        "mlp_state": model.state_dict(),
        "feature_extractor_state": feature_extractor.state_dict(),
        "num_frames": NUM_FRAMES,
        "img_size": IMG_SIZE,
        "input_dim": 1280,
    }
    torch.save(package, MODEL_OUT)
    log.info(f"\n  Model saved -> {MODEL_OUT}")

    meta = {
        "accuracy":          round(metrics["accuracy"], 4),
        "precision":         round(metrics["precision"], 4),
        "recall":            round(metrics["recall"], 4),
        "f1":                round(metrics["f1"], 4),
        "confusion_matrix":  metrics["confusion_matrix"],
        "num_frames":        NUM_FRAMES,
        "img_size":          IMG_SIZE,
        "trained_on":        "Real Life Violence Dataset (4000 videos)",
        "architecture":      "MobileNetV2 features + MLP classifier",
    }
    with open(META_OUT, 'w') as f:
        json.dump(meta, f, indent=2)
    log.info(f"  Meta saved  -> {META_OUT}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    t0 = time.time()
    log.info("="*55)
    log.info("  VIOLENCE DETECTION MODEL TRAINER")
    log.info("="*55)
    log.info(f"  Dataset : {ZIP_PATH}")
    log.info(f"  Device  : {DEVICE}")
    log.info(f"  Frames/video : {NUM_FRAMES}")
    log.info(f"  Image size   : {IMG_SIZE}x{IMG_SIZE}")
    log.info("")

    if not os.path.exists(ZIP_PATH):
        log.error(f"Dataset zip not found: {ZIP_PATH}")
        return

    # ── 1. Build file list
    entries = build_file_list(ZIP_PATH)
    log.info(f"Found {len(entries)} video entries in zip.")
    v_total  = sum(1 for _, l in entries if l == 1)
    nv_total = sum(1 for _, l in entries if l == 0)
    log.info(f"  Violence={v_total}  NonViolence={nv_total}\n")

    # ── 2. Feature extractor is loaded inside step 3 depending on cache state

    # ── 3. Extract features (the long part — or load from cache)
    X, y = load_feature_cache()
    if X is not None:
        log.info(f"\n*** Cache hit! Skipping extraction — loading from {CACHE_PATH} ***")
        log.info(f"Feature matrix shape: {X.shape}")
        log.info(f"Labels: Violence={y.sum()}, NonViolence={(y==0).sum()}")
        # Rebuild feature_extractor (needed for save_model)
        log.info("Loading MobileNetV2 feature extractor (pretrained on ImageNet) ...")
        feature_extractor = build_feature_extractor()
        log.info("  Feature extractor ready.\n")
    else:
        log.info("Loading MobileNetV2 feature extractor (pretrained on ImageNet) ...")
        feature_extractor = build_feature_extractor()
        log.info("  Feature extractor ready.\n")
        X, y = extract_all_features(ZIP_PATH, entries, feature_extractor)
        log.info(f"\nFeature matrix shape: {X.shape}")
        log.info(f"Labels: Violence={y.sum()}, NonViolence={(y==0).sum()}")
        # Save cache immediately after successful extraction
        save_feature_cache(X, y)

    # ── 4. Split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

    log.info(f"\nSplit: Train={len(y_train)}  Val={len(y_val)}  Test={len(y_test)}")

    # ── 5. Train MLP
    model = train_classifier(X_train, y_train, X_val, y_val)

    # ── 6. Evaluate
    metrics = evaluate(model, X_test, y_test)

    # ── 7. Save
    save_model(model, feature_extractor, metrics)

    elapsed = (time.time() - t0) / 60
    log.info(f"\n  Done! Total time: {elapsed:.1f} minutes")
    log.info("  Run your app now — it will automatically load the trained model.\n")


if __name__ == "__main__":
    main()
