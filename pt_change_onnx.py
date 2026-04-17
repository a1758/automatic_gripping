from ultralytics import YOLO

# 加载你的pt模型（电脑上的路径没问题）
model = YOLO("/home/zjq/桌面/serial_tools/orange_best.pt")

# 导出ONNX，强制锁定opset12，完美适配老树莓派
model.export(
    format="onnx",
    imgsz=640,
    opset=12,   # 核心！对应IR version=8，彻底兼容旧onnxruntime
    simplify=True
)