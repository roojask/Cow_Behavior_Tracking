import cv2
from ultralytics import YOLO
from collections import defaultdict
import time
import os

class BehaviorTracker:
    def __init__(self, fps=30):
        self.fps = fps
        # stats[track_id] = {behavior: frames_count, last_behavior: str}
        self.stats = defaultdict(lambda: {'last_behavior': None, 'durations': defaultdict(int)})
        self.behavior_counts = defaultdict(int) # Current frame counts
        
    def update(self, track_id, behavior_name):
        if behavior_name:
            self.stats[track_id]['durations'][behavior_name] += 1
            
            # Simple state change detection (optional logic)
            # last = self.stats[track_id]['last_behavior']
            # if last != behavior_name and last is not None:
                # print(f"Cow {track_id} changed from {last} to {behavior_name}")
            
            self.stats[track_id]['last_behavior'] = behavior_name

    def get_summary(self):
        # Calculate total seconds per behavior across all cows
        total_seconds = defaultdict(float)
        for cow_id, data in self.stats.items():
            for behavior, frames in data['durations'].items():
                total_seconds[behavior] += frames / self.fps
        return total_seconds


from line_notify import LineNotify
import datetime

def main(source=0):
    # Try to load trained model
    # Check for latest training run (combined3) first
    latest_model = "d:/Cow_Behavior_Tracking/runs/train/cow_yolo11_combined3/weights/best.pt"
    prev_model = "d:/Cow_Behavior_Tracking/runs/train/cow_yolo11_extended2/weights/best.pt"
    
    if os.path.exists(latest_model):
        print(f"Loading latest model from {latest_model}")
        model_path = latest_model
    elif os.path.exists(prev_model):
        print(f"Loading previous model from {prev_model}")
        model_path = prev_model
    else:
        print("Trained model not found. Using pretrained yolo11n.pt")
        model_path = "yolo11n.pt"

    model = YOLO(model_path)
    
    # Initialize Line Notify (Token can be set here or passed as env var)
    # line_token = "YOUR_LINE_NOTIFY_TOKEN" 
    line_token = None # Set to None for mock/testing
    notifier = LineNotify(token=line_token)
    
    # Anomaly settings
    LYING_THRESHOLD_SEC = 10 # Alert if lying > 10 seconds (for testing)
    alert_cooldown = {} # track_id -> last_alert_time

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open source {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 30 # Default to 30 if unknown
        
    tracker = BehaviorTracker(fps=fps)
    
    print(f"Starting tracking on source: {source} (FPS: {fps:.2f})")
    print("Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run tracking (persist=True for ID tracking)
        # conf=0.25: Reduce weak detections
        # iou=0.5: NMS threshold
        # agnostic_nms=True: Prevent multiple classes (e.g. Standing + Eating) on the same cow
        results = model.track(frame, persist=True, verbose=False, conf=0.25, iou=0.5, agnostic_nms=True)[0]
        
        # Visualize
        annotated_frame = results.plot()
        
        # Analyze Behavior
        if results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu()
            track_ids = results.boxes.id.int().cpu().tolist()
            class_ids = results.boxes.cls.int().cpu().tolist()
            
            # Reset current frame counts
            current_counts = defaultdict(int)

            for box, track_id, class_id in zip(boxes, track_ids, class_ids):
                behavior_name = model.names[class_id]
                tracker.update(track_id, behavior_name)
                current_counts[behavior_name] += 1
                
                # Check Anomaly (Example: Extended Lying Down)
                if behavior_name == "Sitting" or behavior_name == "Lying": # Adjust based on dataset class names
                    duration = tracker.stats[track_id]['durations'][behavior_name] / fps
                    
                    if duration > LYING_THRESHOLD_SEC:
                        # Check cooldown (e.g., alert once every 60 seconds)
                        last_alert = alert_cooldown.get(track_id, 0)
                        if time.time() - last_alert > 60:
                            msg = f"Alert: Cow {track_id} has been {behavior_name} for {duration:.1f}s"
                            print(msg) 
                            # Save frame for notification
                            img_path = f"alert_{track_id}_{int(time.time())}.jpg"
                            cv2.imwrite(img_path, annotated_frame)
                            notifier.send(msg, img_path)
                            
                            alert_cooldown[track_id] = time.time()
                            
                            # Draw alert on frame
                            cv2.rectangle(annotated_frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 0, 255), 4)

            # Display stats on frame
            y_offset = 30
            cv2.putText(annotated_frame, "Real-time Counts:", (10, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            for behavior, count in current_counts.items():
                y_offset += 30
                text = f"{behavior}: {count} cows"
                cv2.putText(annotated_frame, text, (10, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            
            # Display total duration stats (sample)
            y_offset += 40
            cv2.putText(annotated_frame, "Total Duration (sec):", (10, y_offset), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            
            summary = tracker.get_summary()
            for behavior, seconds in summary.items():
                y_offset += 30
                text = f"{behavior}: {seconds:.1f}s"
                cv2.putText(annotated_frame, text, (10, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Cow Behavior Tracking AI", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0", help="Video source: '0' for webcam or path to video file")
    args = parser.parse_args()
    
    # Handle numeric source (webcam index)
    source = args.source
    if source.isdigit():
        source = int(source)
        
    main(source)
