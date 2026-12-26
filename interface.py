import base64
import tkinter as tk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from tkinter import filedialog

import cv2
import detector
import image_processing
import settings

PREVIEW_SIZE = 360

selected_path = ""
file_label = None
original_label = None
result_label = None
message_label = None


def make_photo(image):
    height = image.shape[0]
    width = image.shape[1]
    scale = min(PREVIEW_SIZE / width, PREVIEW_SIZE / height)
    new_size = (int(width * scale), int(height * scale))
    resized = cv2.resize(image, new_size)

    success, buffer = cv2.imencode(".png", resized)
    data = base64.b64encode(buffer)
    return tk.PhotoImage(data=data)


def show_picture(label, image):
    photo = make_photo(image)
    label.config(image=photo, text="")
    label.image = photo


def clear_picture(label, message):
    label.config(image="", text=message)
    label.image = None


def draw_result(image, blocks):
    picture = image.copy()
    size = settings.BLOCK_SIZE
    gray_color = (160, 160, 160)
    red_color = (0, 0, 255)

    for row in range(len(blocks)):
        for col in range(len(blocks[0])):
            start = (col * size + 1, row * size + 1)
            end = ((col + 1) * size - 2, (row + 1) * size - 2)
            result = blocks[row][col]["result"]

            if result == "suspicious":
                cv2.rectangle(picture, start, end, red_color, 2)
            elif result == "not checked":
                cv2.rectangle(picture, start, end, gray_color, 1)

    # Mark the leftover strips as Not Checked
    height = image.shape[0]
    width = image.shape[1]
    blocks_height = len(blocks) * size
    blocks_width = len(blocks[0]) * size

    if blocks_width < width:
        cv2.rectangle(picture, (blocks_width + 1, 1),
                      (width - 2, blocks_height - 2), gray_color, 1)
    if blocks_height < height:
        cv2.rectangle(picture, (1, blocks_height + 1),
                      (width - 2, height - 2), gray_color, 1)

    return picture


result_info_label = None

LIMITATIONS = (
    "LIMITATIONS\n"
    "Experimental student project. It cannot prove that an image is real or fake.\n"
    "Thresholds and decision rules are our experimental choices, not lecture formulas.\n"
    "\"Not Checked\" areas were not judged.\n"
    "Careful edits may be missed, and normal anatomy may be flagged.\n"
    "It was not designed to detect fully AI-generated images.\n"
    "Not for medical decisions."
)


def upload_image():
    global selected_path

    path = filedialog.askopenfilename(
        title="Choose a medical image",
        filetypes=[("Images", "*.png *.jpg *.jpeg")]
    )

    if path != "":
        selected_path = path
        file_label.config(text=path)
        clear_picture(result_label, "")
        message_label.config(text="")
        result_info_label.config(text="")
        image = image_processing.load_image(path)

        if image is None:
            clear_picture(original_label,
                          "Cannot Analyze: the image could not be loaded.")
        else:
            show_picture(original_label, image)


def analyze_image():
    if selected_path == "":
        message_label.config(text="Please upload an image first.")
        return

    result = detector.analyze(selected_path)
    text = result["label"] + "\n" + result["reason"]

    if "blocks" in result:
        picture = draw_result(result["image"], result["blocks"])
        show_picture(result_label, picture)
        message_label.config(
            text="Red: suspicious | Gray box: Not Checked | "
                 "No box: no signs found by this rule")

        checked_percent = round(result["coverage"] * 100, 1)
        other_percent = round(100 - checked_percent, 1)
        text = (text + "\nSuspicious blocks: " + str(result["flagged"])
                + " | Compared: " + str(result["checked"])
                + " of " + str(result["total"])
                + "\nImage area checked: " + str(checked_percent) + "%"
                + " | Not checked: " + str(other_percent) + "%")
    else:
        clear_picture(result_label, "")
        message_label.config(text="")

    color = "black"
    if result["label"] == "Possibly Fake":
        color = "red"
    elif result["label"] == "Cannot Analyze":
        color = "darkorange"

    result_info_label.config(text=text, fg=color)


def start_app():
    global file_label, original_label, result_label
    global message_label, result_info_label

    window = tk.Tk()
    window.title("Medical Image Fake Detection")
    window.geometry("900x750+100+0")

    # Packed first at the bottom, so it is always visible
    tk.Label(window, text=LIMITATIONS, justify="center",
             relief="groove", padx=10, pady=5).pack(side="bottom", pady=5)

    title = tk.Label(window, text="Medical Image Fake Detection",
                     font=("Arial", 18, "bold"))
    title.pack(pady=5)

    buttons = tk.Frame(window)
    buttons.pack()
    tk.Button(buttons, text="Upload Image",
              command=upload_image).pack(side="left", padx=5)
    tk.Button(buttons, text="Analyze",
              command=analyze_image).pack(side="left", padx=5)
    tk.Button(buttons, text="Residual",
              command=show_residual).pack(side="left", padx=5)
    tk.Button(buttons, text="Canny",
              command=show_canny).pack(side="left", padx=5)
    tk.Button(buttons, text="Laplacian",
              command=show_laplacian).pack(side="left", padx=5)
    tk.Button(buttons, text="Histogram",
              command=show_histogram).pack(side="left", padx=5)
    tk.Button(buttons, text="Segmentation",
              command=show_segmentation).pack(side="left", padx=5)

    file_label = tk.Label(window, text="No image selected", wraplength=850)
    file_label.pack()

    pictures = tk.Frame(window)
    pictures.pack()
    tk.Label(pictures, text="Original").grid(row=0, column=0)
    tk.Label(pictures, text="Analysis").grid(row=0, column=1)
    original_label = tk.Label(pictures)
    original_label.grid(row=1, column=0, padx=10)
    result_label = tk.Label(pictures)
    result_label.grid(row=1, column=1, padx=10)

    message_label = tk.Label(window, text="", wraplength=850)
    message_label.pack()

    result_info_label = tk.Label(window, text="", font=("Arial", 11, "bold"))
    result_info_label.pack()

    window.mainloop()


def load_gray():
    if selected_path == "":
        message_label.config(text="Please upload an image first.")
        return None

    image = image_processing.load_image(selected_path)
    if image is None:
        message_label.config(text="The image could not be loaded.")
        return None

    return image_processing.convert_to_gray(image)


def open_image_window(title, image):
    popup = tk.Toplevel()
    popup.title(title)
    photo = make_photo(image)
    label = tk.Label(popup, image=photo)
    label.image = photo
    label.pack(padx=10, pady=10)


def show_residual():
    gray = load_gray()
    if gray is None:
        return
    filtered = image_processing.apply_median(gray)
    residual = image_processing.get_residual(gray, filtered)
    shown = image_processing.residual_for_display(residual)
    open_image_window("Residual x10 (display only)", shown)


def show_canny():
    gray = load_gray()
    if gray is None:
        return
    edges = image_processing.get_edges(gray)
    open_image_window("Canny edges", edges)


def show_laplacian():
    gray = load_gray()
    if gray is None:
        return
    shown = image_processing.get_laplacian_for_display(gray)
    open_image_window("Laplacian (display only)", shown)


def show_histogram():
    gray = load_gray()
    if gray is None:
        return

    popup = tk.Toplevel()
    popup.title("Histogram (display only)")

    figure = Figure(figsize=(6, 4))
    plot = figure.add_subplot(1, 1, 1)
    plot.hist(gray.ravel(), bins=256, range=(0, 256))
    plot.set_title("Gray-level histogram")
    plot.set_xlabel("Intensity")
    plot.set_ylabel("Number of pixels")
    figure.tight_layout()

    canvas = FigureCanvasTkAgg(figure, master=popup)
    canvas.draw()
    canvas.get_tk_widget().pack()


def show_segmentation():
    gray = load_gray()
    if gray is None:
        return
    threshold = image_processing.iterative_threshold(gray)
    shown = image_processing.segment_for_display(gray, threshold)
    title = "Segmentation, T = " + str(round(float(threshold), 1)) + " (display only)"
    open_image_window(title, shown)