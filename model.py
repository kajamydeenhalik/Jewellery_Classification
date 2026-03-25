import sys
import json
import cv2
import io
import contextlib
from ultralytics import YOLO

input_path = sys.argv[1]
output_path = sys.argv[2]

model = YOLO("best.pt")

buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    results = model(input_path, conf=0.2)

annotated_img = results[0].plot()
cv2.imwrite(output_path, annotated_img)

boxes = []
for box in results[0].boxes:
    boxes.append({
        "class": model.names[int(box.cls[0])],
        "confidence": float(box.conf[0]),
        "bbox": [float(x) for x in box.xyxy[0].tolist()]
    })

print(json.dumps(boxes))  # ✅ clean JSON only
