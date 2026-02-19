from ultralytics import YOLO
import cv2
import os

def validate_dataset():
    print("Validating dataset configuration...")
    
    # Check if data.yaml exists
    yaml_path = "d:/Cow_Behavior_Tracking/dataset/data.yaml"
    if not os.path.exists(yaml_path):
        print(f"Error: {yaml_path} not found.")
        return

    # Initialize a model (just to check if we can load it and use data.yaml)
    # We use a small model for testing
    try:
        model = YOLO("yolo11n.pt") 
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        return

    print("Dataset validation setup complete. Run training to fully verify data loading.")

if __name__ == "__main__":
    validate_dataset()
