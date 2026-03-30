from ultralytics import YOLO

model = YOLO("C:/Users/MSI/Desktop/trash_ai/runs/smartbin_v10_trashnet/weights/best_combined.pt")
model.export(format="onnx", imgsz=480, simplify=True, opset=17)