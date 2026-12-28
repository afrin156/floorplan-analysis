"""Train YOLO11n on the synthetic floor plans (CPU friendly)."""
import shutil

from ultralytics import YOLO

result = YOLO("yolo11n.pt").train(data="data.yaml", epochs=20, imgsz=640, batch=8,
                                  fliplr=0.0, mosaic=0.5, workers=2)
shutil.copy(f"{result.save_dir}/weights/best.pt", "model.pt")
print("Saved model.pt")
