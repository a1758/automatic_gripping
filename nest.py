import serial
import time
from ultralytics import YOLO
import cv2
import numpy as np

# ========= 配置参数 =========
SERIAL_RX_PORT = '/dev/ttyUSB0'
SERIAL_TX_PORT = '/dev/ttyUSB1'
BAUD_RATE = 115200
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 320

# 视觉伺服参数
PIXEL_THRESHOLD = 10.0      # 对准阈值（像素）
MAX_STEPS = 30              # 最大调整步数
SEND_INTERVAL = 0.1         # 串口发送间隔（秒）
MAX_SERVO_DEG = 30          # 最大舵机调整角度（度）
MAX_PIXEL_ERROR = 160       # 最大像素误差（半画面宽度）

# ========= 初始化串口 =========
ser_rx = serial.Serial(SERIAL_RX_PORT, BAUD_RATE, timeout=0.05)
ser_tx = serial.Serial(SERIAL_TX_PORT, BAUD_RATE, timeout=0.05)
last_send_time = 0

# ========= 初始化YOLO模型 =========
model = YOLO("/home/x/桌面/yolov8/use/runs/detect/train/weights/best.pt")

# ========= 初始化摄像头 =========
cap = cv2.VideoCapture(0)
cap.set(3, CAMERA_WIDTH)
cap.set(4, CAMERA_HEIGHT)

# ========= 状态变量 =========
mode = "MANUAL"          # MANUAL / AUTO
last_cmd = "STOP"        # 上次发送的指令（避免重复，用于手动模式）
center_x = CAMERA_WIDTH // 2
center_y = CAMERA_HEIGHT // 2

# 自动模式状态机
state = "IDLE"           # IDLE, ALIGNING, GRABBING, DONE
align_count = 0

def send_auto_cmd(cmd_type, val1=0, val2=0):
    """自动模式专用：发送新格式指令（M角度X,角度Y 或 A夹取）"""
    global last_send_time
    current_time = time.time()
    if current_time - last_send_time < SEND_INTERVAL:
        return
    last_send_time = current_time

    if cmd_type == 'M':
        # 限制角度范围，保留一位小数
        val1 = max(-MAX_SERVO_DEG, min(MAX_SERVO_DEG, round(val1, 1)))
        val2 = max(-MAX_SERVO_DEG, min(MAX_SERVO_DEG, round(val2, 1)))
        msg = f"M{val1},{val2}\n"
    elif cmd_type == 'A':
        msg = f"A{int(val1)}\n"
    else:
        return

    try:
        ser_tx.write(msg.encode())
        print(f"[AUTO TX] {msg.strip()}")
    except Exception as e:
        print(f"[ERR] 串口发送失败: {e}")

def pixel_to_servo(pixel_error, max_pixel=MAX_PIXEL_ERROR, max_deg=MAX_SERVO_DEG):
    """像素误差 -> 舵机角度（带死区）"""
    if abs(pixel_error) < 5:
        return 0.0
    return (pixel_error / max_pixel) * max_deg

# ========= 主循环 =========
while True:
    # ----- 1. 串口接收（模式切换 + 手动CMD）-----
    if ser_rx.in_waiting:
        data = ser_rx.readline().decode(errors='ignore').strip()
        print("RX:", data)

        if data == "MODE:MANUAL":
            mode = "MANUAL"
            state = "IDLE"          # 退出自动状态机
            align_count = 0
            print("切换到手动模式")
        elif data == "MODE:AUTO":
            mode = "AUTO"
            state = "IDLE"          # 重置状态机
            align_count = 0
            print("切换到自动模式")
        elif data.startswith("CMD:") and mode == "MANUAL":
            cmd = data.split(":")[1]
            if cmd != last_cmd:
                ser_tx.write((cmd + "\n").encode())
                last_cmd = cmd
                print(f"[MANUAL TX] {cmd}")

    # ----- 2. 视觉检测 -----
    ret, frame = cap.read()
    if not ret:
        continue

    results = model(frame, verbose=False)

    target_detected = False
    target_cx = target_cy = None

    for box in results[0].boxes:
        # 取置信度最高的第一个目标（可根据需要修改类别过滤）
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        target_detected = True
        target_cx, target_cy = cx, cy
        # 绘制检测框
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        break   # 只处理第一个目标

    # ----- 3. 自动模式状态机（整合自夹取代码）-----
    if mode == "AUTO":
        # 绘制准星
        cv2.line(frame, (center_x, 0), (center_x, CAMERA_HEIGHT), (255, 0, 0), 1)
        cv2.line(frame, (0, center_y), (CAMERA_WIDTH, center_y), (255, 0, 0), 1)

        if state == "IDLE":
            if target_detected:
                cv2.putText(frame, "AUTO: Target found, press SPACE to align", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            else:
                cv2.putText(frame, "AUTO: No target", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        elif state == "ALIGNING":
            if target_detected:
                # 计算XY误差
                dx = target_cx - center_x
                dy = target_cy - center_y
                # 映射为舵机角度（Y方向反向）
                move_x = pixel_to_servo(dx)
                move_y = pixel_to_servo(-dy)

                if abs(dx) < PIXEL_THRESHOLD and abs(dy) < PIXEL_THRESHOLD:
                    print("✅ 对齐完成")
                    state = "GRABBING"
                else:
                    if align_count < MAX_STEPS:
                        print(f"调整中: dx={dx:.1f}, dy={dy:.1f} -> M{move_x:.1f},{move_y:.1f}")
                        send_auto_cmd('M', move_x, move_y)
                        align_count += 1
                    else:
                        print("⚠️ 达到最大调整步数")
                        state = "GRABBING"
            else:
                print("❌ 目标丢失")
                state = "IDLE"
                align_count = 0

        elif state == "GRABBING":
            print("🤖 发送夹取指令")
            send_auto_cmd('A', 1)
            time.sleep(1)       # 等待夹取动作完成
            state = "DONE"

        elif state == "DONE":
            cv2.putText(frame, "TASK DONE", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            time.sleep(2)
            state = "IDLE"
            align_count = 0

        # 显示当前状态
        cv2.putText(frame, f"STATE:{state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    else:   # MANUAL 模式显示
        cv2.putText(frame, f"MODE:{mode}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.line(frame, (center_x, 0), (center_x, CAMERA_HEIGHT), (255, 0, 0), 2)

    # ----- 4. 键盘控制（空格启动对齐，ESC退出）-----
    key = cv2.waitKey(1) & 0xFF
    if key == 27:   # ESC
        break
    if key == ord(' ') and mode == "AUTO" and state == "IDLE" and target_detected:
        print("开始对齐流程")
        state = "ALIGNING"
        align_count = 0

    # 显示画面
    cv2.imshow("YOLO + Auto Servo", frame)

# ========= 释放资源 =========
cap.release()
ser_rx.close()
ser_tx.close()
cv2.destroyAllWindows()