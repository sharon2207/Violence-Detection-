import os
import numpy as np
from collections import deque
import math
import torch
import torch.nn as nn
import logging

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# ML-BASED DETECTOR  (loads violence_model.pth when available)
# ─────────────────────────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(__file__), "violence_model.pth")
_IMG_SIZE  = 112   # default; overridden from saved meta


class _ViolenceMLP(nn.Module):
    """Must match architecture in train_model.py."""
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
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


class ModelBasedDetector:
    """
    Loads the pre-trained MobileNetV2 + MLP model and scores individual frames.
    If the model file doesn't exist the detector silently disables itself.
    """

    def __init__(self):
        self.ready = False
        self._load_model()

    def _load_model(self):
        if not os.path.exists(MODEL_PATH):
            log.info(
                "[ModelBasedDetector] violence_model.pth not found — "
                "run train_model.py first. Falling back to heuristic-only mode."
            )
            return
        try:
            from torchvision import models, transforms
            import torch.nn.functional as F

            # ── rebuild feature extractor backbone ──
            backbone = models.mobilenet_v2(
                weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
            )
            self._feat_ext = nn.Sequential(*list(backbone.children())[:-1])

            # ── load saved package ──
            pkg = torch.load(MODEL_PATH, map_location="cpu")

            self._feat_ext.load_state_dict(pkg["feature_extractor_state"])
            self._feat_ext.eval()

            img_size = pkg.get("img_size", _IMG_SIZE)
            self._transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

            self._mlp = _ViolenceMLP(input_dim=pkg.get("input_dim", 1280))
            self._mlp.load_state_dict(pkg["mlp_state"])
            self._mlp.eval()

            self.ready = True
            log.info("[ModelBasedDetector] Model loaded successfully from %s", MODEL_PATH)
        except Exception as e:
            log.error("[ModelBasedDetector] Failed to load model: %s", e)

    @torch.no_grad()
    def predict_frame(self, frame_bgr):
        """
        Score a single BGR frame (numpy HxWx3).
        Returns float in [0, 1] = P(violence), or None if model not ready.
        """
        if not self.ready or frame_bgr is None:
            return None
        try:
            import cv2
            import torch.nn.functional as F
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            tensor = self._transform(frame_rgb).unsqueeze(0)       # (1,3,H,W)
            feat   = self._feat_ext(tensor)                         # (1,1280,1,1)
            feat   = feat.squeeze(-1).squeeze(-1)                   # (1,1280)
            logits = self._mlp(feat)                                # (1,2)
            prob   = F.softmax(logits, dim=1)[0, 1].item()          # P(violence)
            return prob
        except Exception:
            return None


# Singleton — shared across calls
_model_detector = ModelBasedDetector()


class RealAdvancedDetector:
    """
    Violence detector tuned for ELEVATOR / LIFT environments.
    
    Key differences from general outdoor detection:
    - People are ALWAYS in close proximity in elevators -> proximity alone
      is NOT a violence signal -- we use SUDDEN MOTION as primary indicator.
    - Space is tiny and fixed-camera -> body overlap is meaningful.
    - No running/chasing possible -> speed only matters as BURST (sudden change).
    - ML model is trusted more heavily (60%) in this consistent setting.
    """

    def __init__(self):
        self.score_history      = deque(maxlen=12)   # Slightly shorter for quicker response
        self.person_tracks      = {}
        self.frame_count        = 0
        self.last_clean_frame   = 0
        # Store last N speed histories for sudden-burst detection
        self._speed_baseline    = deque(maxlen=30)   # Rolling "normal" speed baseline

    def analyze_violence(self, person_boxes, motion_boxes, frame_shape,
                         current_frame=None):
        """
        Elevator-context violence analysis.

        In a lift:
        - Proximity is always high → discount it heavily
        - Sudden movements are the key violence signal
        - Bounding box overlap (physical struggle) is very meaningful
        - Speed BURST (sudden change from baseline) matters more than raw speed

        Returns: final_score (float 0-1), explanation (str)
        """
        self.frame_count += 1

        if self.frame_count - self.last_clean_frame > 300:
            self._cleanup_tracks()

        self._update_tracks(person_boxes)

        # ── Component scores ──
        scores = {
            "interaction":     self._check_interaction(person_boxes),       # Physical overlap — KEY
            "sudden_motion":   self._check_sudden_motion(person_boxes),     # Burst movement — KEY  
            "fall_collapse":   self._check_fall_collapse(person_boxes),     # Falling down/collapsed
            "erratic_motion":  self._check_erratic_motion(person_boxes),    # Chaotic direction changes
            "motion_area":     self._check_motion_intensity(motion_boxes, frame_shape),
            "persistence":     self._check_persistence(),
            "proximity":       self._check_proximity(person_boxes),         # De-weighted
        }

        # ── Elevator-specific heuristic weights ──
        heuristic_score = (
            scores["interaction"]    * 0.25 +   # physical struggle
            scores["sudden_motion"]  * 0.25 +   # striking/shoving
            scores["fall_collapse"]  * 0.20 +   # someone went down
            scores["erratic_motion"] * 0.15 +   # wrestling/chaotic
            scores["motion_area"]    * 0.10 +   #
            scores["persistence"]    * 0.05 +   # 
            scores["proximity"]      * 0.00     # Ignored in elevator context
        )

        # Boosts for combined severe rules
        if scores["fall_collapse"] > 0.8:
            heuristic_score = max(heuristic_score, 0.85) # Falling is critical
        
        if scores["interaction"] > 0.6 and scores["sudden_motion"] > 0.6:
            heuristic_score = min(1.0, heuristic_score * 1.30)


        # ── Blend with ML model score ──
        # In a fixed camera / consistent setting, ML is more reliable → 60% weight
        ml_prob = _model_detector.predict_frame(current_frame) \
                  if current_frame is not None else None

        if ml_prob is not None:
            base_score = 0.40 * heuristic_score + 0.60 * ml_prob
            mode_tag   = "ML+Heuristic[Elevator]"
        else:
            base_score = heuristic_score
            mode_tag   = "Heuristic[Elevator]"

        self.score_history.append(base_score)
        final_score = float(np.mean(self.score_history))
        explanation = self._generate_explanation(scores, mode_tag)

        return round(final_score, 3), explanation

    def _update_tracks(self, person_boxes):
        """Updates internal tracks using simple spatial proximity for ID-less detections"""
        curr_frame_tracks = []
        
        for p in person_boxes:
            box = p['box']
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2
            w = box[2] - box[0]
            h = box[3] - box[1]
            diag = math.sqrt(w**2 + h**2)
            aspect_ratio = float(w) / max(float(h), 1.0)
            
            # Find best matching existing track
            best_id = None
            min_dist = 50 # Max pixels to associate
            
            for pid, track in self.person_tracks.items():
                if pid in curr_frame_tracks: continue
                last_pos = track["positions"][-1]
                dist = math.sqrt((cx - last_pos[0])**2 + (cy - last_pos[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    best_id = pid
            
            if best_id is None:
                # New track
                best_id = len(self.person_tracks)
                self.person_tracks[best_id] = {
                    "positions": deque(maxlen=20),
                    "normalized_speeds": deque(maxlen=20),
                    "aspect_ratios": deque(maxlen=20),
                    "last_seen": self.frame_count,
                    "avg_diag": diag
                }
            
            track = self.person_tracks[best_id]
            
            # Calculate speed and direction changes
            if len(track["positions"]) > 0:
                p1 = track["positions"][-1]
                dist = math.sqrt((cx - p1[0])**2 + (cy - p1[1])**2)
                norm_speed = dist / max(track["avg_diag"], 10)
                track["normalized_speeds"].append(norm_speed)
            
            track["positions"].append((cx, cy))
            track["aspect_ratios"].append(aspect_ratio)
            track["last_seen"] = self.frame_count
            track["avg_diag"] = track["avg_diag"] * 0.9 + diag * 0.1
            curr_frame_tracks.append(best_id)

    def _cleanup_tracks(self):
        """Remove tracks not seen for 30 frames"""
        to_delete = [pid for pid, t in self.person_tracks.items() if self.frame_count - t["last_seen"] > 30]
        for pid in to_delete:
            del self.person_tracks[pid]
        self.last_clean_frame = self.frame_count

    def _check_proximity(self, person_boxes):
        """Detect when people are extremely close"""
        if len(person_boxes) < 2:
            return 0.0

        min_norm_dist = float("inf")

        for i in range(len(person_boxes)):
            for j in range(i + 1, len(person_boxes)):
                b1 = person_boxes[i]['box']
                b2 = person_boxes[j]['box']

                c1 = ((b1[0]+b1[2])/2, (b1[1]+b1[3])/2)
                c2 = ((b2[0]+b2[2])/2, (b2[1]+b2[3])/2)

                dist = math.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)
                
                # Normalize distance by average height of the two people
                h1 = b1[3] - b1[1]
                h2 = b2[3] - b2[1]
                avg_h = (h1 + h2) / 2
                
                norm_dist = dist / max(avg_h, 1)
                min_norm_dist = min(min_norm_dist, norm_dist)

        # Thresholds based on person height units
        if min_norm_dist < 0.3: return 1.0 # Very close (overlapping/touching)
        if min_norm_dist < 0.6: return 0.6
        if min_norm_dist < 1.0: return 0.2
        return 0.0

    def _check_speed(self, person_boxes):
        """Check for high-speed movement — kept for backward compatibility."""
        if not self.person_tracks:
            return 0.0
        max_norm_speed = 0
        for pid in self.person_tracks:
            speeds = self.person_tracks[pid]["normalized_speeds"]
            if speeds:
                max_norm_speed = max(max_norm_speed, np.percentile(speeds, 90))
        if max_norm_speed > 0.15: return 1.0
        if max_norm_speed > 0.10: return 0.7
        if max_norm_speed > 0.05: return 0.3
        return 0.0

    def _check_sudden_motion(self, person_boxes):
        """
        Elevator-specific: detect SUDDEN speed BURSTS vs the rolling baseline.
        In a lift people are normally stationary or barely moving.
        A sudden spike (e.g., someone shoved) is a strong violence signal.
        """
        if not self.person_tracks:
            return 0.0

        # Current max normalised speed across all tracked persons
        current_speeds = []
        for pid, track in self.person_tracks.items():
            speeds = track["normalized_speeds"]
            if len(speeds) >= 2:
                # Recent speed = last 3 frames average
                recent = list(speeds)[-3:]
                current_speeds.append(np.mean(recent))

        if not current_speeds:
            return 0.0

        current_max = max(current_speeds)

        # Maintain a rolling baseline of "calm" speed in this elevator
        self._speed_baseline.append(current_max)

        if len(self._speed_baseline) < 10:
            # Not enough history yet — fall back to absolute threshold
            if current_max > 0.12: return 1.0
            if current_max > 0.07: return 0.5
            return 0.0

        baseline_avg = np.mean(list(self._speed_baseline)[:-3])   # exclude last 3 (the spike)
        baseline_avg = max(baseline_avg, 0.01)                     # avoid division by zero

        # Burst ratio: how many times faster than normal?
        burst_ratio = current_max / baseline_avg

        if burst_ratio > 4.0: return 1.0   # 4× faster than normal = very violent
        if burst_ratio > 2.5: return 0.75
        if burst_ratio > 1.8: return 0.40
        return 0.0

    def _check_fall_collapse(self, person_boxes):
        """
        Detects if someone falls down or is pushed to the floor.
        A standing person has aspect ratio w/h < 1.0.
        A fallen person has aspect ratio w/h > 1.2 (wide).
        Also checks if center Y rapidly increases (moving down).
        """
        if not self.person_tracks:
            return 0.0
            
        max_fall_score = 0.0
        
        for pid, track in self.person_tracks.items():
            ratios = list(track.get("aspect_ratios", []))
            positions = list(track["positions"])
            
            if len(ratios) >= 5 and len(positions) >= 5:
                # Check aspect ratio change
                old_ratio = np.mean(ratios[:2])
                new_ratio = np.mean(ratios[-2:])
                
                # Check Y drop
                old_y = np.mean([p[1] for p in positions[:2]])
                new_y = np.mean([p[1] for p in positions[-2:]])
                y_drop = new_y - old_y # positive = moved down screen
                
                if new_ratio > 1.3 and old_ratio < 0.9:
                    max_fall_score = max(max_fall_score, 1.0) # Clear fall
                elif new_ratio > 1.1 or y_drop > 40:
                    max_fall_score = max(max_fall_score, 0.6) # Possible fall/collapse
                    
        return max_fall_score

    def _check_erratic_motion(self, person_boxes):
        """
        Detects erratic motion (chaotic direction changes) typical of wrestling/struggle.
        """
        if not self.person_tracks:
            return 0.0
            
        max_erratic_score = 0.0
        
        for pid, track in self.person_tracks.items():
            pos = list(track["positions"])
            if len(pos) >= 8:
                # Count sharp direction changes in X or Y axis
                direction_changes = 0
                for i in range(2, len(pos)):
                    dx1, dy1 = pos[i-1][0] - pos[i-2][0], pos[i-1][1] - pos[i-2][1]
                    dx2, dy2 = pos[i][0] - pos[i-1][0], pos[i][1] - pos[i-1][1]
                    
                    # Sign change in either axis = direction change
                    if (dx1 * dx2 < 0 and abs(dx1) > 2 and abs(dx2) > 2) or \
                       (dy1 * dy2 < 0 and abs(dy1) > 2 and abs(dy2) > 2):
                        direction_changes += 1
                
                if direction_changes >= 4: max_erratic_score = max(max_erratic_score, 1.0)
                elif direction_changes >= 2: max_erratic_score = max(max_erratic_score, 0.5)
                
        return max_erratic_score

    def _check_interaction(self, person_boxes):
        """Detect Bounding Box overlap - a strong indicator of physical contact"""
        if len(person_boxes) < 2:
            return 0.0

        max_overlap = 0
        for i in range(len(person_boxes)):
            for j in range(i + 1, len(person_boxes)):
                b1 = person_boxes[i]['box']
                b2 = person_boxes[j]['box']
                
                # Intersection area
                ix1 = max(b1[0], b2[0])
                iy1 = max(b1[1], b2[1])
                ix2 = min(b1[2], b2[2])
                iy2 = min(b1[3], b2[3])
                
                if ix2 > ix1 and iy2 > iy1:
                    i_area = (ix2 - ix1) * (iy2 - iy1)
                    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
                    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
                    overlap = i_area / min(a1, a2)
                    max_overlap = max(max_overlap, overlap)

        if max_overlap > 0.5: return 1.0 # Dense physical contact
        if max_overlap > 0.2: return 0.6
        return 0.0

    def _check_motion_intensity(self, motion_boxes, frame_shape):
        """Area of frame covered by motion"""
        if not motion_boxes:
            return 0.0
            
        total_area = sum(w * h for (_, _, w, h) in motion_boxes)
        frame_area = frame_shape[0] * frame_shape[1]
        
        ratio = total_area / frame_area
        # 20% of frame moving is a lot of chaos
        return min(ratio / 0.2, 1.0)

    def _check_persistence(self):
        """Are high scores consistent or just a one-off spike?"""
        if len(self.score_history) < 5:
            return 0.0
        
        recent = list(self.score_history)[-5:]
        return 1.0 if np.mean(recent) > 0.4 else 0.0

    def _generate_explanation(self, scores, mode_tag="Heuristic[Elevator]"):
        """Elevator-context explanation of why the score is what it is"""
        interaction   = scores.get("interaction", 0)
        sudden_motion = scores.get("sudden_motion", 0)
        fall_collapse = scores.get("fall_collapse", 0)
        erratic_motion= scores.get("erratic_motion", 0)
        motion_area   = scores.get("motion_area", 0)

        if fall_collapse > 0.8:
            return f"Person collapsed or pushed to floor [{mode_tag}]"
        if interaction > 0.6 and sudden_motion > 0.6:
            return f"Physical struggle/hitting detected [{mode_tag}]"
        if erratic_motion > 0.8:
            return f"Erratic struggle/wrestling in lift [{mode_tag}]"
        if interaction > 0.8:
            return f"Bodies overlapping — physical contact [{mode_tag}]"
        if sudden_motion > 0.8:
            return f"Sudden aggressive pushing/shoved [{mode_tag}]"
        if motion_area > 0.5 and interaction > 0.4:
            return f"Chaotic motion with contact in lift [{mode_tag}]"

        # Default — top contributing factor
        major = sorted(scores.items(), key=lambda x: x[1], reverse=True)[0]
        if major[1] > 0.5:
            return f"Elevated {major[0]} in elevator [{mode_tag}]"
        return f"Normal elevator activity [{mode_tag}]"
