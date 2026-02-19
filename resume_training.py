from ultralytics import YOLO
import os
import glob

def resume_training():
    # Find latest run
    runs_dir = "d:/Cow_Behavior_Tracking/runs/train"
    if not os.path.exists(runs_dir):
        print(f"No runs directory found at {runs_dir}")
        return

    # Get all subdirectories in runs/train
    run_dirs = [os.path.join(runs_dir, d) for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d))]
    if not run_dirs:
        print("No training runs found.")
        return

    # Sort by modification time (latest first)
    run_dirs.sort(key=os.path.getmtime, reverse=True)
    
    for latest_run in run_dirs:
        last_pt = os.path.join(latest_run, "weights", "last.pt")
        
        if os.path.exists(last_pt):
            print(f"Found latest checkpoint in: {latest_run}")
            print(f"Starting FINAL GPU training from: {last_pt} for 20 epochs.")
            
            # Start fresh training initialized with previous weights to Force GPU usage
            # (Resume=True sometimes sticks to CPU on Windows)
            model = YOLO(last_pt)
            model.train(
                data="d:/Cow_Behavior_Tracking/dataset/data.yaml",
                epochs=20,       # Train for remaining ~20 epochs
                imgsz=640,
                batch=16,
                project="d:/Cow_Behavior_Tracking/runs/train",
                name="cow_yolo11_gpu_final", # Distinct name
                device=0,
                workers=0, # Avoid memory issues
                patience=0
            )
            return
            
    print("No checkpoint (weights/last.pt) found in any run directory.")

if __name__ == "__main__":
    resume_training()
