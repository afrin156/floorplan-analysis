from ultralytics import YOLO

m = YOLO("model.pt").val(data="data.yaml", split="test")
print(f"Precision: {m.box.mp:.3f}\nRecall: {m.box.mr:.3f}\nmAP50: {m.box.map50:.3f}\nmAP50-95: {m.box.map:.3f}")
