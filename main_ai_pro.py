import customtkinter as ctk
from tkinter import filedialog
import threading
from analytics import open_analytics
from live_yolo import run_live
from video_yolo import run_video
from image_yolo import detect_image

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

app = ctk.CTk()
app.title("Smart E-Waste Analyzer - Engineer Edition")
app.geometry("1100x700")

sidebar = ctk.CTkFrame(app, width=240, corner_radius=0)
sidebar.pack(side="left", fill="y")

def run_live_thread(): threading.Thread(target=run_live, daemon=True).start()
def run_video_thread():
    path = filedialog.askopenfilename(filetypes=[("Videos","*.mp4 *.avi")])
    if path: threading.Thread(target=lambda: run_video(path), daemon=True).start()
def run_image_thread():
    path = filedialog.askopenfilename(filetypes=[("Images","*.jpg *.jpeg *.png")])
    if path: detect_image(path)
def open_hist(): open_analytics()

buttons = [
    ("Live Detection", run_live_thread, "#16A34A"),
    ("Analyze Video", run_video_thread, "#F59E0B"),
    ("Image Report", run_image_thread, "#06B6D4"),
    ("Analytics", open_hist, "#8B5CF6"),
]

for text, cmd, color in buttons:
    ctk.CTkButton(sidebar, text=text, fg_color=color, font=("Segoe UI", 13, "bold"),
                  corner_radius=12, command=cmd, height=45).pack(pady=15, padx=20, fill="x")

main = ctk.CTkFrame(app, fg_color="#0F1722")
main.pack(side="left", fill="both", expand=True)
label = ctk.CTkLabel(main, text="Ready for Detection", font=("Segoe UI", 24, "bold"))
label.pack(pady=60)
app.mainloop()
