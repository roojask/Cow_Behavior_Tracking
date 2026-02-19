from ultralytics import YOLO

def train():
    # Load a pretrained YOLOv11n model
    # Load the best model from previous extended training for fine-tuning
    model = YOLO("d:/Cow_Behavior_Tracking/runs/train/cow_yolo11_extended/weights/best.pt") 

    # Train the model using the 'cow-behavior-tracking' dataset
    # data.yaml is located at d:/Cow_Behavior_Tracking/dataset/data.yaml
    results = model.train(
        data="d:/Cow_Behavior_Tracking/dataset/data.yaml",
        epochs=100,       # Increased to 100 epochs for better accuracy
        imgsz=640,       # Image size
        batch=16,        # Batch size
        project="d:/Cow_Behavior_Tracking/runs/train",
        name="cow_yolo11_combined",
        device=0,    # Use GPU 0
        patience=10      # Early stopping
    )
    
    print("Training complete.")

if __name__ == "__main__":
    train()
