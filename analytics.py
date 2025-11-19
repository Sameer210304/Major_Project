import matplotlib.pyplot as plt
from datetime import datetime
from database import get_summary, get_timeline

def open_analytics():
    data = get_summary()
    if not data:
        print("No detections in database yet.")
        return

    items = [d[0] for d in data]
    counts = [d[1] for d in data]

    plt.figure(figsize=(7, 4))
    plt.bar(items, counts, color="seagreen")
    plt.title("E-Waste Items Detected")
    plt.xlabel("Item Type")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(5, 5))
    plt.pie(counts, labels=items, autopct="%1.0f%%")
    plt.title("Category Distribution")
    plt.show()

    times = get_timeline()
    if times:
        x = [datetime.strptime(t, "%Y-%m-%d %H:%M:%S") for t in times]
        y = range(1, len(x) + 1)
        plt.figure(figsize=(7, 3))
        plt.plot(x, y, marker="o", color="dodgerblue")
        plt.title("Detections Over Time")
        plt.xlabel("Timestamp")
        plt.ylabel("Cumulative Detections")
        plt.tight_layout()
        plt.show()
