"""
Violence Detection System - Main Application
NOW WITH PERSON DETECTION!
Supports three modes: Basic, Intermediate, Advanced (with person detection)
"""
import cv2
import sys
import numpy as np
from video_input import VideoInput
from motion_detector import MotionDetector
from alert_manager import AlertManager
from person_detector import PersonDetector
import config


class ViolenceDetectionSystem:
    def __init__(self, mode='basic', video_source=None):
        """
        Initialize the Violence Detection System
        mode: 'basic', 'intermediate', or 'advanced'
        video_source: camera ID, video file path, or None for default
        """
        self.mode = mode
        self.video_input = VideoInput(video_source)
        self.detector = MotionDetector(mode)
        self.alert_manager = AlertManager()
        
        # Initialize person detector for advanced mode
        if mode == 'advanced':
            self.person_detector = PersonDetector()
        else:
            self.person_detector = None
        
        # State variables
        self.frame_count = 0
        self.motion_count = 0
        self.still_count = 0
        self.high_intensity_count = 0
        
        print(f"\n{'='*60}")
        print(f"🎥 Violence Detection System")
        print(f"Mode: {mode.upper()}")
        if mode == 'advanced':
            print(f"✓ Person Detection: ENABLED (YOLOv8{config.YOLO_MODEL_SIZE})")
            print(f"✓ Object Tracking: ENABLED")
        print(f"{'='*60}\n")
    
    def run_basic_mode(self):
        """
        BASIC MODE: Simple motion counting
        - Detects sustained motion
        - Triggers alert after threshold
        """
        print("Running in BASIC mode...")
        print("Features: Motion detection + Frame counting\n")
        
        # Open video source
        self.video_input.open()
        
        # Get first frame
        ret, prev_frame = self.video_input.read_frame()
        if not ret:
            print("❌ Error: Cannot read from camera")
            return
        
        while True:
            ret, curr_frame = self.video_input.read_frame()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Update frame buffer for alert clips
            self.alert_manager.update_buffer(curr_frame)
            
            # Detect motion
            motion_detected, boxes, motion_mask = self.detector.detect_motion(
                prev_frame, curr_frame
            )
            
            # Count consecutive motion
            if motion_detected:
                self.motion_count += 1
                self.still_count = 0
                
                # Draw motion indicators
                cv2.putText(
                    curr_frame,
                    "MOTION DETECTED",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )
                
                # Draw bounding boxes
                for (x, y, w, h) in boxes:
                    cv2.rectangle(
                        curr_frame,
                        (x, y),
                        (x + w, y + h),
                        (0, 0, 255),
                        2
                    )
            else:
                self.still_count += 1
                if self.still_count > config.STILL_RESET_THRESHOLD:
                    self.motion_count = 0
            
            # Check for alert
            if self.motion_count >= config.MOTION_ALERT_THRESHOLD:
                cv2.putText(
                    curr_frame,
                    "⚠️ ALERT: POSSIBLE VIOLENCE",
                    (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    3
                )
                
                # Trigger alert (with cooldown)
                self.alert_manager.trigger_alert(
                    self.frame_count,
                    "SUSTAINED MOTION",
                    {
                        'Motion Count': self.motion_count,
                        'Motion Regions': len(boxes)
                    }
                )
            
            # Update alert recording
            self.alert_manager.update_recording(curr_frame)
            
            # Display debug info
            if config.SHOW_DEBUG_INFO:
                self._draw_debug_info(curr_frame, motion_detected, len(boxes))
            
            # Show frames
            cv2.imshow("Violence Detection - BASIC", curr_frame)
            if config.SHOW_MOTION_MASK:
                cv2.imshow("Motion Mask", motion_mask)
            
            prev_frame = curr_frame
            
            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self._cleanup()
    
    def run_intermediate_mode(self):
        """
        INTERMEDIATE MODE: Motion + Intensity Analysis
        - Detects motion patterns
        - Analyzes motion intensity
        - Multi-level alerts
        """
        print("Running in INTERMEDIATE mode...")
        print("Features: Motion detection + Intensity analysis\n")
        
        self.video_input.open()
        
        ret, prev_frame = self.video_input.read_frame()
        if not ret:
            print("❌ Error: Cannot read from camera")
            return
        
        while True:
            ret, curr_frame = self.video_input.read_frame()
            if not ret:
                break
            
            self.frame_count += 1
            self.alert_manager.update_buffer(curr_frame)
            
            # Detect motion
            motion_detected, boxes, motion_mask = self.detector.detect_motion(
                prev_frame, curr_frame
            )
            
            # Analyze motion intensity
            intensity, is_high_intensity = self.detector.analyze_motion_intensity()
            
            # Count motion and intensity
            if motion_detected:
                self.motion_count += 1
                self.still_count = 0
                
                cv2.putText(
                    curr_frame,
                    "MOTION DETECTED",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 165, 255),
                    2
                )
                
                for (x, y, w, h) in boxes:
                    color = (0, 0, 255) if is_high_intensity else (0, 255, 0)
                    cv2.rectangle(curr_frame, (x, y), (x + w, y + h), color, 2)
                
                # Track high intensity
                if is_high_intensity:
                    self.high_intensity_count += 1
                    cv2.putText(
                        curr_frame,
                        "⚡ HIGH INTENSITY",
                        (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 140, 255),
                        2
                    )
                else:
                    self.high_intensity_count = 0
            else:
                self.still_count += 1
                if self.still_count > config.STILL_RESET_THRESHOLD:
                    self.motion_count = 0
                    self.high_intensity_count = 0
            
            # Alert levels
            alert_triggered = False
            
            # Level 1: Sustained motion
            if self.motion_count >= config.MOTION_ALERT_THRESHOLD:
                cv2.putText(
                    curr_frame,
                    "⚠️  ALERT LEVEL 1: SUSTAINED MOTION",
                    (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 165, 255),
                    2
                )
                alert_triggered = True
            
            # Level 2: High intensity
            if self.high_intensity_count >= config.INTENSITY_ALERT_FRAMES:
                cv2.putText(
                    curr_frame,
                    "🚨 ALERT LEVEL 2: HIGH INTENSITY MOTION",
                    (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )
                
                self.alert_manager.trigger_alert(
                    self.frame_count,
                    "HIGH INTENSITY",
                    {
                        'Intensity': f"{intensity:.0f}",
                        'Motion Count': self.motion_count,
                        'Regions': len(boxes)
                    }
                )
                alert_triggered = True
            
            self.alert_manager.update_recording(curr_frame)
            
            # Display enhanced debug info
            if config.SHOW_DEBUG_INFO:
                self._draw_intermediate_debug(
                    curr_frame, motion_detected, len(boxes), intensity, is_high_intensity
                )
            
            cv2.imshow("Violence Detection - INTERMEDIATE", curr_frame)
            if config.SHOW_MOTION_MASK:
                cv2.imshow("Motion Mask", motion_mask)
            
            prev_frame = curr_frame
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self._cleanup()
    
    def run_advanced_mode(self):
        """
        ADVANCED MODE: Full AI-powered analysis WITH PERSON DETECTION
        - Motion + Intensity + Pattern detection
        - Person detection (only alerts for human violence)
        - Rapid movement detection
        - Erratic behavior detection
        - Violence probability score
        """
        print("Running in ADVANCED mode...")
        print("Features: Motion + Intensity + Pattern analysis + Person Detection + Violence scoring\n")
        
        self.video_input.open()
        
        ret, prev_frame = self.video_input.read_frame()
        if not ret:
            print("❌ Error: Cannot read from camera")
            return
        
        violence_alert_active = False
        
        while True:
            ret, curr_frame = self.video_input.read_frame()
            if not ret:
                break
            
            self.frame_count += 1
            self.alert_manager.update_buffer(curr_frame)
            
            # STEP 1: Detect people first
            people_detected, person_boxes = self.person_detector.detect_people(curr_frame)
            
            # STEP 2: Only analyze motion if people are present
            if people_detected:
                # Create mask for person regions only
                person_mask = self.person_detector.create_person_mask(curr_frame, person_boxes)
                
                # Detect motion
                motion_detected, boxes, motion_mask = self.detector.detect_motion(
                    prev_frame, curr_frame
                )
                
                # Apply person mask to motion detection (only check motion in person areas)
                motion_mask = cv2.bitwise_and(motion_mask, person_mask)
                
                # Advanced analyses
                intensity, is_high_intensity = self.detector.analyze_motion_intensity()
                is_rapid, displacement = self.detector.detect_rapid_movement(boxes)
                is_erratic, direction_changes = self.detector.detect_erratic_pattern()
                violence_score, score_components = self.detector.calculate_violence_score()
            else:
                # No people detected - no violence possible
                motion_detected = False
                boxes = []
                motion_mask = np.zeros(curr_frame.shape[:2], dtype=np.uint8)
                intensity = 0
                is_high_intensity = False
                is_rapid = False
                displacement = 0
                is_erratic = False
                direction_changes = 0
                violence_score = 0
                score_components = {}
            
            # Display frame
            display_frame = curr_frame.copy()
            
            # Draw person boxes (GREEN)
            display_frame = self.person_detector.draw_person_boxes(display_frame, person_boxes)
            
            # Draw motion boxes (RED if violence, yellow if just motion)
            for (x, y, w, h) in boxes:
                color = (0, 0, 255) if violence_score > 0.5 else (0, 255, 255)
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
            
            # Display indicators
            y_pos = 30
            line_height = 35
            
            # Show person detection status
            if people_detected:
                cv2.putText(
                    display_frame,
                    f"✓ {len(person_boxes)} Person(s) Detected",
                    (30, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
                y_pos += line_height
            else:
                cv2.putText(
                    display_frame,
                    "No People Detected",
                    (30, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (100, 100, 100),
                    2
                )
                y_pos += line_height
            
            # Only show other indicators if people present
            if people_detected:
                if motion_detected:
                    cv2.putText(
                        display_frame,
                        "✓ Motion Detected",
                        (30, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )
                    y_pos += line_height
                
                if is_high_intensity:
                    cv2.putText(
                        display_frame,
                        f"⚡ High Intensity ({intensity:.0f})",
                        (30, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2
                    )
                    y_pos += line_height
                
                if is_rapid:
                    cv2.putText(
                        display_frame,
                        f"⚡ Rapid Movement ({displacement:.0f}px)",
                        (30, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 165, 255),
                        2
                    )
                    y_pos += line_height
                
                if is_erratic:
                    cv2.putText(
                        display_frame,
                        f"⚠️  Erratic Pattern ({direction_changes} changes)",
                        (30, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 140, 255),
                        2
                    )
                    y_pos += line_height
            
            # Violence score bar
            bar_x, bar_y = 30, display_frame.shape[0] - 100
            bar_width, bar_height = 300, 30
            
            # Background bar
            cv2.rectangle(
                display_frame,
                (bar_x, bar_y),
                (bar_x + bar_width, bar_y + bar_height),
                (50, 50, 50),
                -1
            )
            
            # Score bar
            score_width = int(bar_width * violence_score)
            if violence_score < 0.3:
                color = (0, 255, 0)  # Green
            elif violence_score < 0.7:
                color = (0, 165, 255)  # Orange
            else:
                color = (0, 0, 255)  # Red
            
            cv2.rectangle(
                display_frame,
                (bar_x, bar_y),
                (bar_x + score_width, bar_y + bar_height),
                color,
                -1
            )
            
            # Score text
            cv2.putText(
                display_frame,
                f"Violence Score: {violence_score:.2f}",
                (bar_x, bar_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            
            # VIOLENCE ALERT (only if people present)
            if people_detected and violence_score >= config.VIOLENCE_SCORE_THRESHOLD:
                cv2.putText(
                    display_frame,
                    "🚨🚨 VIOLENCE DETECTED 🚨🚨",
                    (30, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 0, 255),
                    3
                )
                
                if not violence_alert_active:
                    self.alert_manager.trigger_alert(
                        self.frame_count,
                        "VIOLENCE DETECTED",
                        {
                            'Violence Score': f"{violence_score:.2f}",
                            'People Detected': len(person_boxes),
                            'Intensity': f"{intensity:.0f}",
                            'Rapid Movement': is_rapid,
                            'Erratic Pattern': is_erratic,
                            'Components': str(score_components)
                        }
                    )
                    violence_alert_active = True
            else:
                violence_alert_active = False
            
            self.alert_manager.update_recording(display_frame)
            
            # Advanced debug info
            if config.SHOW_DEBUG_INFO:
                self._draw_advanced_debug(
                    display_frame,
                    violence_score,
                    score_components,
                    len(boxes),
                    len(person_boxes)
                )
            
            cv2.imshow("Violence Detection - ADVANCED (with Person Detection)", display_frame)
            if config.SHOW_MOTION_MASK:
                cv2.imshow("Motion Mask", motion_mask)
            
            prev_frame = curr_frame
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        self._cleanup()
    
    def _draw_debug_info(self, frame, motion_detected, num_regions):
        """Draw basic debug information"""
        info_y = frame.shape[0] - 80
        cv2.putText(
            frame,
            f"Frame: {self.frame_count}",
            (30, info_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        cv2.putText(
            frame,
            f"Motion Count: {self.motion_count}",
            (30, info_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        cv2.putText(
            frame,
            f"Regions: {num_regions}",
            (30, info_y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
    
    def _draw_intermediate_debug(self, frame, motion_detected, num_regions, intensity, is_high):
        """Draw intermediate debug information"""
        info_y = frame.shape[0] - 100
        cv2.putText(
            frame,
            f"Frame: {self.frame_count} | Motion: {self.motion_count}",
            (30, info_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        cv2.putText(
            frame,
            f"Intensity: {intensity:.0f} | High: {is_high}",
            (30, info_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        cv2.putText(
            frame,
            f"Regions: {num_regions} | Alerts: {self.alert_manager.alert_count}",
            (30, info_y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
    
    def _draw_advanced_debug(self, frame, score, components, num_regions, num_people):
        """Draw advanced debug information"""
        info_y = frame.shape[0] - 160
        
        cv2.putText(
            frame,
            f"Frame: {self.frame_count} | Alerts: {self.alert_manager.alert_count} | People: {num_people}",
            (30, info_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )
        
        y_offset = 20
        for key, value in components.items():
            cv2.putText(
                frame,
                f"{key}: {value:.2f}",
                (30, info_y + y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1
            )
            y_offset += 15
    
    def _cleanup(self):
        """Clean up resources"""
        self.video_input.release()
        self.alert_manager.close()
        cv2.destroyAllWindows()
    
    def run(self):
        """Run the system based on selected mode"""
        try:
            if self.mode == 'basic':
                self.run_basic_mode()
            elif self.mode == 'intermediate':
                self.run_intermediate_mode()
            elif self.mode == 'advanced':
                self.run_advanced_mode()
            else:
                print(f"❌ Unknown mode: {self.mode}")
                print("Available modes: basic, intermediate, advanced")
        except KeyboardInterrupt:
            print("\n\n⚠️  Interrupted by user")
            self._cleanup()
        except Exception as e:
            print(f"\n❌ Error: {e}")
            self._cleanup()


def main():
    """Main entry point"""
    # Get mode from command line or use config
    mode = config.DETECTION_MODE
    
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
    
    # Get video source from command line if provided
    video_source = None
    if len(sys.argv) > 2:
        video_source = sys.argv[2]
        # Try to convert to int for camera ID
        try:
            video_source = int(video_source)
        except ValueError:
            pass  # Keep as string (file path)
    
    # Create and run system
    system = ViolenceDetectionSystem(mode, video_source)
    system.run()


if __name__ == "__main__":
    main()