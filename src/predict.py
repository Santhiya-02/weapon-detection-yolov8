from ultralytics import YOLO

model = YOLO("../model/best.pt")

model.predict(
    source="test.jpg",
    save=True,
    conf=0.25
)