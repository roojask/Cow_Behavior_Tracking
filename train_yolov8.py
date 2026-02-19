from ultralytics import YOLO
import argparse

def train_yolov8(epochs=100, batch=16, device=0, workers=8, imgsz=640):
    # Load a COCO-pretrained YOLOv8n model
    model = YOLO("yolov8n.pt") 

    # Train the model
    results = model.train(
        data="d:/Cow_Behavior_Tracking/dataset/data.yaml",
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="d:/Cow_Behavior_Tracking/runs/train",
        name="cow_yolov8n",
        device=device,
        patience=10,
        workers=workers
    )
    
    print("YOLOv8 Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=4, help="Batch size")
    parser.add_argument("--device", type=int, default=0, help="GPU device index")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker threads")
    parser.add_argument("--imgsz", type=int, default=416, help="Image size")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick smoke test (1 epoch, tiny batch)")
    args = parser.parse_args()

    epochs = 1 if args.smoke_test else args.epochs
    batch = 1 if args.smoke_test else args.batch
    workers = 0 if args.smoke_test else args.workers
    
    train_yolov8(epochs=epochs, batch=batch, device=args.device, workers=workers, imgsz=args.imgsz)
