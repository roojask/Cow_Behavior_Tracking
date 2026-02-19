from ultralytics import YOLO
import glob
import os

def test_yolov8():
    # Load the trained model
    model_path = "d:/Cow_Behavior_Tracking/runs/train/cow_yolov8n9/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    model = YOLO(model_path)

    # Validate on the test set
    print("Running validation on test set...")
    metrics = model.val(data="d:/Cow_Behavior_Tracking/dataset/data.yaml", split='test')
    print(f"mAP50-95: {metrics.box.map}")
    print(f"mAP50: {metrics.box.map50}")

    # Run inference on a few sample images from the test set
    test_images = glob.glob("d:/Cow_Behavior_Tracking/dataset/test/images/*.jpg")[:5]
    if test_images:
        print(f"Running inference on {len(test_images)} sample images...")
        results = model.predict(test_images, save=True, project="d:/Cow_Behavior_Tracking/runs/test", name="inference_samples")
        print(f"Inference results saved to {results[0].save_dir}")
    else:
        print("No test images found to run inference on.")

if __name__ == "__main__":
    test_yolov8()
