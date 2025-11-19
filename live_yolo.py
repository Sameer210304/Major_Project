import cv2
import os
from datetime import datetime
from ultralytics import YOLO
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from database import init_db, insert_detection
import threading

# --- global stop flag for manual exit ---
stop_flag = False

def check_key_press():
    """Thread function to detect 'q' pressed in console"""
    global stop_flag
    print("▶ Type 'q' and press Enter in this console to stop live detection safely.")
    while True:
        key = input().strip().lower()
        if key == "q":
            stop_flag = True
            print("🛑 Stop command received.")
            break

# --- Initialize YOLO + Database ---
init_db()
model = YOLO("yolov8s.pt")

EWASTE_CLASSES = {
    "cell phone": "Mobile Phone",
    "laptop": "Laptop",
    "keyboard": "Keyboard",
    "mouse": "Computer Mouse",
    "tv": "Television",
    "monitor": "Computer Monitor",
    "remote": "Remote Control",
    "router": "Wi-Fi Router",
    "printer": "Printer",
    "refrigerator": "Refrigerator",
    "microwave": "Microwave",
}

def run_live(conf_threshold=0.4):
    global stop_flag
    stop_flag = False

    os.makedirs("logs", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("⚠️ Unable to access webcam")
        return

    threading.Thread(target=check_key_press, daemon=True).start()

    print("📹 Live detection started... Type 'q' in console to stop.")
    detections = {}
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]

        for box in results.boxes:
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf = float(box.conf[0])
            if cls_name in EWASTE_CLASSES and conf > conf_threshold:
                label = EWASTE_CLASSES[cls_name]
                detections[label] = detections.get(label, 0) + 1
                insert_detection(label, conf, "live")

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf*100:.1f}%", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Smart E-Waste Analyzer - Live Detection", frame)
        frame_count += 1

        if frame_count % 100 == 0:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"logs/live_snapshot_{ts}.jpg", frame)

        # Check for console input stop
        if stop_flag:
            print("🛑 Live detection stopped by user.")
            break

        if cv2.waitKey(10) & 0xFF == 27:  # ESC fallback
            print("🛑 Stopped using ESC key.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if detections:
        generate_live_report(detections)
    else:
        print("⚠️ No detections recorded during session.")

def generate_live_report(detections):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    pie_path = f"logs/live_pie_{ts}.png"
    pdf_path = f"reports/Live_Report_{ts}.pdf"

    try:
        labels, counts = list(detections.keys()), list(detections.values())
        plt.figure(figsize=(4,4))
        plt.pie(counts, labels=labels, autopct='%1.0f%%', startangle=90)
        plt.title("Live Session - E-Waste Item Distribution")
        plt.savefig(pie_path, bbox_inches='tight')
        plt.close()

        c = canvas.Canvas(pdf_path, pagesize=A4)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(100, 800, "Smart E-Waste Analyzer - Live Detection Report")
        c.setFont("Helvetica", 12)
        y = 760
        total = sum(detections.values())
        c.drawString(100, y, f"Total Items Detected: {total}")
        y -= 20
        for lbl, cnt in detections.items():
            c.drawString(120, y, f"{lbl}: {cnt}")
            y -= 18
        if os.path.exists(pie_path):
            c.drawImage(pie_path, 200, 400, width=250, height=250)
        c.setFont("Helvetica-Oblique", 10)
        c.drawString(100, 100, f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
        c.save()
        print(f"✅ Live Session Report Generated: {pdf_path}")
    except Exception as e:
        print("⚠️ Error creating live report:", e)
