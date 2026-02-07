import cv2
import numpy as np
import time, libcamera
from picamera2 import Picamera2, Preview
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import messagebox, LabelFrame
from PIL import ImageTk, Image
from tensorflow.keras.models import load_model

import pickle
from Spectral_Residual_Saliency_CREATE_MODEL import SpectralResidualSaliency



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
    
    


def apply_saliency_to_image(image_path, output_path, output_size=(224, 224)):
    try:
        # Load the saved model
        with open("saliency_model.pkl", "rb") as f:
            loaded_model = pickle.load(f)

        
        # Load the image in BGR format
        img = cv2.imread(image_path)

        if img is None:
            raise ValueError("Image could not be loaded.")
        
        saliency_map = loaded_model.compute_saliency(img)

        # Save the processed image
        cv2.imwrite(output_path, saliency_map)

        return output_path
    except Exception as e:
        raise RuntimeError(f"Saliency processing failed: {e}")

def display_image_in_box(image_path, frame, max_size=(300, 300)):
    # Load the image using PIL
    image_pil = Image.open(image_path)

    # Resize the image while maintaining aspect ratio
    image_pil.thumbnail(max_size, Image.ANTIALIAS)

    # Convert to ImageTk format
    image_tk = ImageTk.PhotoImage(image_pil)

    # Create a label to display the image
    label = tk.Label(frame, image=image_tk)
    label.image = image_tk
    label.pack(expand=True, fill="both")

def classify_image():
    global original_image_frame, saliency_image_frame

    image_path = capture_image()
    if image_path is None:
        return

    saliency_image_path = "/home/cordero-galicia/Desktop/CNN/saliency_image.jpg"
    try:
        apply_saliency_to_image(image_path, saliency_image_path)
    except Exception as e:
        messagebox.showerror("Error", f"Saliency processing failed: {e}")
        return

    # Load and preprocess the image for classification
    img = cv2.imread(saliency_image_path)
    resized_img = cv2.resize(img, (224, 224))
    input_img = resized_img / 255.0
    input_img = np.expand_dims(input_img, axis=0)

    new_model = load_model('HANUNOO RECOGNITION_PART8--classifier.h5')
    predictions = new_model.predict(input_img)

    classification_results = [
        "a",
        "ba",
        "bi",
        "bu",
        "da",
        "di",
        "du",
        "i",
        "ka",
        "ki",
        "ku",
        "u"
    ]

    result_text = "Unknown"
    for i, class_name in enumerate(classification_results):
        if predictions[0][i] > 0.5:
            result_text = f"Predicted Vowel:  {class_name}"
            break

    messagebox.showinfo("Classification Result", result_text)

    # Clear existing images in frames
    for widget in original_image_frame.winfo_children():
        widget.destroy()
    for widget in saliency_image_frame.winfo_children():
        widget.destroy()

    # Display the images in the respective frames
    display_image_in_box(image_path, original_image_frame)
    display_image_in_box(saliency_image_path, saliency_image_frame)

def exit_program():
    root.destroy()

# GUI setup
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


title_text = "Hanunoo Character Identification Using Visual Saliency"
title_font = ("Times New Roman", 24, "bold")
title_label = tk.Label(header_frame, text=title_text, font=title_font, bg="yellow", pady=20)
title_label.pack(side="left", padx = 10)

image_frame = tk.Frame(root, bg="red")
image_frame.pack(fill="both", expand=True, padx=15, pady=10)

original_image_frame = LabelFrame(image_frame, text="Original Image", font=("Times New Roman", 18), padx=10, pady=10)
original_image_frame.pack(side="left", fill="y", expand=True, padx=10, pady=10)

saliency_image_frame = LabelFrame(image_frame, text="Saliency Image", font=("Times New Roman", 18), padx=10, pady=10)
saliency_image_frame.pack(side="left", fill="y", expand=True, padx=15, pady=15)

button_frame = tk.Frame(root, bg="red")
button_frame.pack(side="bottom", fill="x", pady=20)

capture_button = tk.Button(button_frame, text="Capture Image", command=classify_image, font=("Times New Roman", 18), padx=20, pady=10, bg="red", activebackground="yellow", fg="white")
capture_button.pack(side="left", padx=20)

exit_button = tk.Button(button_frame, text="Exit", command=exit_program, font=("Times New Roman", 18), padx=20, pady=10, bg="red", activebackground="yellow", fg="white")
exit_button.pack(side="right", padx=20)

root.mainloop()

