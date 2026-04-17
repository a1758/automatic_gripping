import cv2
import numpy as np
import onnxruntime as ort
import time
import os
from flask import Flask, Response
import threading

app = Flask(__name__)
global_frame = None  # 全局存画面，网页直接读取
# ================= 配置 =================
MODEL_PATH = '/home/zjq/桌面/serial_tools/orange_best.onnx'          # 你的 ONNX 模型路径
INPUT_SIZE = 640                  # 模型输入边长
CAMERA_INDEX = 0
CAM_WIDTH = 640
CAM_HEIGHT = 480


# ===== 稳定参数 =====
ALPHA = 0.7
SMOOTH_BETA = 0.6
DEAD_ZONE = 10
MAX_MOVE = 20

# 防误检
STABLE_FRAMES = 3

# ===== 状态变量 =====
prev_cx, prev_cy = None, None
prev_move_x, prev_move_y = 0, 0
stable_count = 0


# 视觉伺服参数
PIXEL_THRESHOLD = 10.0            # 像素误差阈值（对准精度）
MAX_STEPS = 30                    # 最大调整步数

# 目标类别（如果你训练的模型不是单类别，可指定）
TARGET_CLASS_ID = None            # None 表示检测任意类别；若只想要某类，填数字如 0

# ================= 初始化模型 =================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"模型文件 {MODEL_PATH} 不存在！")

session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name
print("[OK] ONNX 模型加载成功")

# ================= 初始化摄像头 =================
cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
print("[OK] 摄像头已打开")


# ================= Flask 网页服务函数（必须放在线程启动前） =================
def gen_frames():
    global global_frame
    while True:
        if global_frame is None:
            continue
        ret, buffer = cv2.imencode('.jpg', global_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def start_web():
    print("✅ 网页画面地址：http://本机IP:5000（替换成本机实际IP）")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

# ================= 辅助函数 =================
def letterbox(image, new_shape=640, color=(114, 114, 114)):
    shape = image.shape[:2]
    r = min(new_shape / shape[0], new_shape / shape[1])
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape - new_unpad[0], new_shape - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, ratio, (dw, dh)

def preprocess(image):
    img_resized, ratio, pad = letterbox(image, new_shape=INPUT_SIZE)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype(np.float32) / 255.0
    blob = np.transpose(img_norm, (2, 0, 1))[np.newaxis, :]
    return blob, ratio, pad

def postprocess(outputs, original_shape, ratio, pad, conf_thres=0.7, iou_thres=0.5):
    """YOLOv8 ONNX 输出解析 (1,84,8400)"""
    pred = outputs[0][0]          # (84, num_dets)
    h, w = original_shape[:2]
    boxes, scores, class_ids = [], [], []
    for i in range(pred.shape[1]):
        score = np.max(pred[4:, i])
        if score > conf_thres:
            cls_id = np.argmax(pred[4:, i])
            if TARGET_CLASS_ID is not None and cls_id != TARGET_CLASS_ID:
                continue
            cx, cy, bw, bh = pred[:4, i]
            # 映射回原图坐标
            scale = min(INPUT_SIZE / h, INPUT_SIZE / w)
            cx = (cx - pad[0]) / scale
            cy = (cy - pad[1]) / scale
            bw = bw / scale
            bh = bh / scale
            x1 = cx - bw / 2
            y1 = cy - bh / 2
            x2 = cx + bw / 2
            y2 = cy + bh / 2
            boxes.append([x1, y1, x2, y2])
            scores.append(score)
            class_ids.append(cls_id)
    if len(boxes) == 0:
        return None, None, None
    indices = cv2.dnn.NMSBoxes(boxes, scores, conf_thres, iou_thres)
    if len(indices) == 0:
        return None, None, None
    idx = indices[0]
    return boxes[idx], scores[idx], class_ids[idx]

def send_cmd(cmd_str):
    """模拟发送指令：打印到控制台"""
    print(f"[指令] {cmd_str}")

# ================= 状态机 =================
mode = "MANUAL"           # MANUAL / AUTO
auto_state = "IDLE"       # IDLE, ALIGNING, GRABBING, DONE
align_stable_count = 0
REQUIRED_STABLE = 5   # 连续5帧对齐才抓（推荐 4~6）

def run_auto_mode(target_box, frame_shape):
    global auto_state, align_count
    global prev_cx, prev_cy, prev_move_x, prev_move_y, stable_count
    global align_stable_count   # ⭐ 加这一行

    h, w = frame_shape[:2]
    target_found = (target_box is not None)

    # ===== 丢目标保护 =====
    if not target_found:
        stable_count = 0
        send_cmd("STOP")
        auto_state = "IDLE"
        return

    # ===== 连续检测（防误检）=====
    stable_count += 1
    if stable_count < STABLE_FRAMES:
        return

    x1, y1, x2, y2 = target_box
    cx_raw = (x1 + x2) / 2
    cy_raw = (y1 + y2) / 2

    # ===== 位置滤波 =====
    if prev_cx is None:
        prev_cx, prev_cy = cx_raw, cy_raw

    cx = ALPHA * prev_cx + (1 - ALPHA) * cx_raw
    cy = ALPHA * prev_cy + (1 - ALPHA) * cy_raw
    prev_cx, prev_cy = cx, cy

    dx = cx - w / 2
    dy = cy - h / 2

    # ===== 死区（防抖）=====
    if abs(dx) < DEAD_ZONE:
        dx = 0
    if abs(dy) < DEAD_ZONE:
        dy = 0

   # ===== 对齐稳定判断 =====
    if abs(dx) < PIXEL_THRESHOLD and abs(dy) < PIXEL_THRESHOLD:
        align_stable_count += 1
        print(f"[AUTO] 对齐中 {align_stable_count}/{REQUIRED_STABLE}")

        if align_stable_count >= REQUIRED_STABLE:
            print("[AUTO] ✅ 稳定对齐完成 -> 抓取")
            send_cmd("A1")
            time.sleep(1)

            align_stable_count = 0
            stable_count = 0
            return
    else:
        align_stable_count = 0

    # ===== 映射控制 =====
    move_x_raw = (dx / (w/2)) * 25
    move_y_raw = (-dy / (h/2)) * 25

    # ===== 控制滤波 =====
    move_x = SMOOTH_BETA * prev_move_x + (1 - SMOOTH_BETA) * move_x_raw
    move_y = SMOOTH_BETA * prev_move_y + (1 - SMOOTH_BETA) * move_y_raw
    prev_move_x, prev_move_y = move_x, move_y

    # ===== 限幅 =====
    move_x = max(min(move_x, MAX_MOVE), -MAX_MOVE)
    move_y = max(min(move_y, MAX_MOVE), -MAX_MOVE)

    send_cmd(f"M{move_x:.1f},{move_y:.1f}")

# ================= 主循环 =================
print("=== 视觉伺服测试（无串口）===")
print("  M键：切换 MANUAL/AUTO")
print("  手动模式下按键：")
print("    A/D → 发送 LEFT/RIGHT")
print("    W/S → 发送 UP/DOWN")
print("    G   → 发送 GRAB")
print("    Q   → 发送 STOP")
print("  自动模式下自动计算并打印 M 和 A 指令")
print("  ESC 退出")

# 后台开启网页服务，不阻塞主程序
# ✅ 改成完整正确写法（必须赋值+start）
web_thread = threading.Thread(target=start_web, daemon=True)
web_thread.start()

while True:
    ret, frame = cap.read()
    if not ret:
        time.sleep(0.01)
        continue

    # 推理
    blob, ratio, pad = preprocess(frame)
    outputs = session.run(None, {input_name: blob})
    box, score, cls_id = postprocess(outputs, frame.shape, ratio, pad)

    target_detected = False
    target_box = None
    if box is not None:
        target_detected = True
        x1, y1, x2, y2 = map(int, box)
        target_box = (x1, y1, x2, y2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, ((x1+x2)//2, (y1+y2)//2), 5, (0, 0, 255), -1)

    # 键盘控制
    key = cv2.waitKey(1) & 0xFF

    # 模式切换
    if key == ord('m'):
        mode = "AUTO" if mode == "MANUAL" else "MANUAL"
        print(f"\n=== 切换模式为 {mode} ===\n")
        if mode == "AUTO":
            auto_state = "IDLE"
            align_count = 0
        continue

    # 手动模式：键盘模拟指令
    if mode == "MANUAL":
        if key == ord('a'):
            send_cmd("LEFT")
        elif key == ord('d'):
            send_cmd("RIGHT")
        elif key == ord('w'):
            send_cmd("UP")
        elif key == ord('s'):
            send_cmd("DOWN")
        elif key == ord('g'):
            send_cmd("GRAB")
        elif key == ord('q'):
            send_cmd("STOP")

    # 自动模式：运行状态机
    if mode == "AUTO":
        run_auto_mode(target_box, frame.shape)

    # 绘制界面
    h, w = frame.shape[:2]
    cv2.line(frame, (w//2, 0), (w//2, h), (255, 0, 0), 2)   # 垂直中线
    cv2.line(frame, (0, h//2), (w, h//2), (255, 0, 0), 2)   # 水平中线

    mode_text = f"MODE: {mode}"
    if mode == "AUTO":
        mode_text += f" | STATE: {auto_state}"
    cv2.putText(frame, mode_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    

    if key == 27:   # ESC
        break


cap.release()
cv2.destroyAllWindows()
print("程序退出")