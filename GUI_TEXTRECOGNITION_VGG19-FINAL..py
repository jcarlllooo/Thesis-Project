import cv2
import numpy as np
import time, libcamera
from picamera2 import Picamera2, Preview
import tkinter as tk
from tkinter import messagebox, LabelFrame
from PIL import ImageTk, Image
from tensorflow.keras.models import load_model

def capture_image():
    try:
        picam = Picamera2()
        config = picam.create_preview_configuration(main={"size": (600, 480)})
        config["transform"] = libcamera.Transform(hflip=1, vflip=1)
        picam.configure(config)
        picam.start_preview(Preview.QTGL)
        picam.start()
        time.sleep(8)
        image_path = "/home/cordero-galicia/Desktop/CNN/image1.jpg"
        picam.capture_file(image_path)
        picam.close()
        return image_path
    except Exception as e:
        messagebox.showerror("Error", str(e))
        return None

def display_image_in_box(image_path, frame, max_size=(300, 300)):
    image_pil = Image.open(image_path)
    image_pil.thumbnail(max_size, Image.ANTIALIAS)
    image_tk = ImageTk.PhotoImage(image_pil)
    label = tk.Label(frame, image=image_tk)
    label.image = image_tk
    label.pack(expand=True, fill="both")

def classify_image():
    global original_image_frame

    image_path = capture_image()
    if image_path is None:
        return

    img = cv2.imread(image_path)
    resized_img = cv2.resize(img, (224, 224))
    input_img = resized_img / 255.0
    input_img = np.expand_dims(input_img, axis=0)

    new_model = load_model('HANUNOO RECOGNITION_VGG19_PART2--classifier.h5')
    predictions = new_model.predict(input_img)

    classification_results = [
        "a", "ba", "bi", "bu", "da", "di", "du", "i", "ka", "ki", "ku", "u"
    ]

    result_text = "Unknown"
    for i, class_name in enumerate(classification_results):
        if predictions[0][i] > 0.5:
            result_text = f"Predicted Vowel: {class_name}"
            break

    messagebox.showinfo("Classification Result", result_text)

    for widget in original_image_frame.winfo_children():
        widget.destroy()

    display_image_in_box(image_path, original_image_frame)

def exit_program():
    root.destroy()

root = tk.Tk()
root.title("Hanunoo Character Identification")
root.attributes("-fullscreen", True)

# load the image file
image = Image.open("mapua.png")
resized_image = image.resize((100, 100))
photo = ImageTk.PhotoImage(resized_image)

# display the logo
header_frame= tk.Frame(root)
header_frame.pack(pady=20)

logo_label= tk.Label(header_frame, image=photo)
logo_label.image = photo
logo_label.pack(side="left", padx = 10)

title_text = "Hanunoo Character Identification Using CNN"
title_font = ("Times New Roman", 24, "bold")
title_label = tk.Label(header_frame, text=title_text, font=title_font, bg="red", pady=20)
title_label.pack(fill="x")

image_frame = tk.Frame(root, bg="yellow")
image_frame.pack(fill="both", expand=True, padx=15, pady=10)

original_image_frame = LabelFrame(image_frame, text="Captured Image", font=("Times New Roman", 18), padx=10, pady=10)
original_image_frame.pack(side="left", fill="y", expand=True, padx=10, pady=10)

button_frame = tk.Frame(root, bg="yellow")
button_frame.pack(side="bottom", fill="x", pady=20)

capture_button = tk.Button(button_frame, text="Capture Image", command=classify_image, font=("Times New Roman", 18), padx=20, pady=10,  bg="yellow", activebackground="yellow", fg="black")
capture_button.pack(side="left", padx=20)

exit_button = tk.Button(button_frame, text="Exit", command=exit_program, font=("Times New Roman", 18), padx=20, pady=10, bg="yellow", activebackground="yellow", fg="black")
exit_button.pack(side="right", padx=20)

root.mainloop()
