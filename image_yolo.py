import cv2
import os
from ultralytics import YOLO
from datetime import datetime
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
import matplotlib.pyplot as plt
from database import init_db, insert_detection

# --- Initialize YOLO + DB ---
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

def detect_image(image_path, conf_threshold=0.4):
    # --- Verify input ---
    if not os.path.exists(image_path):
        print("⚠️ Image not found:", image_path)
        return

    # --- Ensure folders exist ---
    os.makedirs("logs", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    print("🔍 Running detection on:", image_path)
    img = cv2.imread(image_path)
    results = model(img, verbose=False)[0]
    detections = {}

    # --- Perform detection ---
    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])

        if cls_name in EWASTE_CLASSES and conf > conf_threshold:
            label = EWASTE_CLASSES[cls_name]
            detections[label] = detections.get(label, 0) + 1
            insert_detection(label, conf, "image")

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{label} {conf*100:.1f}%", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = f"logs/image_detected_{ts}.jpg"
    cv2.imwrite(out_path, img)
    print(f"🖼️ Detections saved to: {out_path}")

    if not detections:
        print("⚠️ No e-waste items detected in the image.")
        cv2.imshow("Smart E-Waste Analyzer - No Detection", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    # --- Create pie chart ---
    try:
        labels, counts = list(detections.keys()), list(detections.values())
        plt.figure(figsize=(4, 4))
        plt.pie(counts, labels=labels, autopct='%1.0f%%', startangle=90)
        plt.title("E-Waste Item Distribution")
        pie_path = f"logs/pie_{ts}.png"
        plt.savefig(pie_path, bbox_inches="tight")
        plt.close()
        print(f"📊 Pie chart saved: {pie_path}")
    except Exception as e:
        print("⚠️ Pie chart generation error:", e)
        pie_path = None

    # --- Generate PDF Report ---
    try:
        pdf_path = f"reports/EWaste_Report_{ts}.pdf"
        c = canvas.Canvas(pdf_path, pagesize=A4)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(100, 800, "Smart E-Waste Analyzer - Detection Report")

        y = 760
        c.setFont("Helvetica", 12)
        total = sum(detections.values())
        c.drawString(100, y, f"Total Items Detected: {total}")
        y -= 20

        for lbl, cnt in detections.items():
            c.drawString(120, y, f"{lbl}: {cnt}")
            y -= 18

        if os.path.exists(out_path):
            c.drawImage(out_path, 80, 300, width=400, height=300)
        if pie_path and os.path.exists(pie_path):
            c.drawImage(pie_path, 300, 450, width=250, height=250)

        c.setFont("Helvetica-Oblique", 10)
        c.drawString(100, 100, f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
        c.save()

        print(f"✅ PDF Report Generated: {pdf_path}")
    except Exception as e:
        print("⚠️ Error generating PDF:", e)

    # --- Display final image ---
    cv2.imshow("Smart E-Waste Analyzer - Detections", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
