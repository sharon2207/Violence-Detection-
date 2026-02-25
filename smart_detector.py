import numpy as np
from collections import deque
import math


class RealAdvancedDetector:
    """
    Advanced violence detector that uses person detections and motion data
    to calculate a violence score. Optimized for accuracy and efficiency.
    """

    def __init__(self):
        # Increased history for better temporal stability
        self.score_history = deque(maxlen=15)
        self.person_tracks = {}
        self.frame_count = 0
        self.last_clean_frame = 0

    def analyze_violence(self, person_boxes, motion_boxes, frame_shape):
        """
        Main entry point for violence analysis.
        Standardized to match app.py interface.
        
        Args:
            person_boxes: list of dicts {'box': (x1, y1, x2, y2), 'confidence': c}
            motion_boxes: list of (x, y, w, h)
            frame_shape: (height, width, channels)
        
        Returns: 
            final_score (float), explanation (str)
        """
        self.frame_count += 1
        
        # Periodic cleanup of old tracks (every 300 frames)
        if self.frame_count - self.last_clean_frame > 300:
            self._cleanup_tracks()

        # Update person tracking
        self._update_tracks(person_boxes)

        # Calculate component scores
        scores = {
            "proximity": self._check_proximity(person_boxes),
            "speed": self._check_speed(person_boxes),
            "persistence": self._check_persistence(),
            "motion_intensity": self._check_motion_intensity(motion_boxes, frame_shape),
            "interaction": self._check_interaction(person_boxes),
        }

        # PENALIZE SPEED IF NO PROXIMITY (Distinguish running from fighting)
        # If people are far apart, high speed is likely just running or walking fast.
        # We scale the speed score by how close/interactive the people are.
        raw_speed_score = scores["speed"]
        proximity_factor = max(scores["proximity"], scores["interaction"])
        
        # If no proximity/interaction, reduce speed contribution significantly
        if proximity_factor < 0.3:
            scores["speed"] = raw_speed_score * 0.2
        elif proximity_factor < 0.6:
            scores["speed"] = raw_speed_score * 0.6
        # Otherwise keep the full speed score (likely a collision or chase)

        # Weighted combination favoring interaction and speed
        # Interaction is key: physical contact is high risk
        base_score = (
            scores["interaction"] * 0.40 +
            scores["speed"] * 0.25 +
            scores["proximity"] * 0.15 +
            scores["persistence"] * 0.10 +
            scores["motion_intensity"] * 0.10
        )

        # Apply a boost if multiple conditions are met strongly
        if scores["interaction"] > 0.7 and scores["speed"] > 0.6:
            base_score = min(1.0, base_score * 1.2)

        self.score_history.append(base_score)
        
        # Use simple moving average for smoother score
        final_score = float(np.mean(self.score_history))
        
        # Generate explanation based on top contributors
        explanation = self._generate_explanation(scores)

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
                    "last_seen": self.frame_count,
                    "avg_diag": diag
                }
            
            track = self.person_tracks[best_id]
            
            # Calculate speed normalized by person size
            if len(track["positions"]) > 0:
                p1 = track["positions"][-1]
                dist = math.sqrt((cx - p1[0])**2 + (cy - p1[1])**2)
                # Normalize by person's diagonal to handle distance from camera
                norm_speed = dist / max(track["avg_diag"], 10)
                track["normalized_speeds"].append(norm_speed)
            
            track["positions"].append((cx, cy))
            track["last_seen"] = self.frame_count
            # Rolling average of size for better normalization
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
        """Check for high-speed movement relative to person size"""
        if not self.person_tracks:
            return 0.0

        max_norm_speed = 0
        for pid in self.person_tracks:
            speeds = self.person_tracks[pid]["normalized_speeds"]
            if speeds:
                # Use 90th percentile to ignore noise
                max_norm_speed = max(max_norm_speed, np.percentile(speeds, 90))

        # 0.15 person-diagonals per frame is very fast
        if max_norm_speed > 0.15: return 1.0
        if max_norm_speed > 0.10: return 0.7
        if max_norm_speed > 0.05: return 0.3
        return 0.0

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

    def _generate_explanation(self, scores):
        """Human readable explanation of why the score is what it is"""
        if scores["interaction"] > 0.6 and scores["speed"] > 0.6:
            return "Physical interaction with high-speed movement"
        if scores["interaction"] > 0.8:
            return "Extreme physical proximity/overlap"
        if scores["speed"] > 0.8:
            return "Rapid aggressive movement detected"
        if scores["proximity"] > 0.8 and scores["motion_intensity"] > 0.5:
            return "Crowded motion in close proximity"
        
        # Default components
        major = sorted(scores.items(), key=lambda x: x[1], reverse=True)[0]
        if major[1] > 0.5:
            return f"Heightened {major[0]} detected"
        return "Normal activity"
