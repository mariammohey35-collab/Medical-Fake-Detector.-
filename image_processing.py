import cv2
import numpy as np
import settings


def load_image(path):
    image = cv2.imread(path)
    return image


def convert_to_gray(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray


def apply_median(gray):
    filtered = cv2.medianBlur(gray, settings.MEDIAN_SIZE)
    return filtered


def get_residual(gray, filtered):
    gray_signed = gray.astype(np.int16)
    filtered_signed = filtered.astype(np.int16)
    residual = gray_signed - filtered_signed
    return residual


def residual_for_display(residual):
    bright = np.abs(residual) * 10
    bright = np.clip(bright, 0, 255)
    return bright.astype(np.uint8)


def get_edges(gray):
    size = settings.GAUSSIAN_SIZE
    smoothed = cv2.GaussianBlur(gray, (size, size), 0)
    edges = cv2.Canny(smoothed, settings.CANNY_LOW, settings.CANNY_HIGH)
    return edges


def get_laplacian_for_display(gray):
    laplacian = cv2.Laplacian(gray, cv2.CV_16S, ksize=1)
    result = np.clip(np.abs(laplacian), 0, 255)
    return result.astype(np.uint8)


def iterative_threshold(gray):
    threshold = float(np.mean(gray))
    while True:
        group1 = gray[gray > threshold]
        group2 = gray[gray <= threshold]
        if group1.size == 0 or group2.size == 0:
            break
        new_threshold = (np.mean(group1) + np.mean(group2)) / 2
        difference = abs(new_threshold - threshold)
        threshold = new_threshold
        if difference < 0.5:
            break
    return threshold


def segment_for_display(gray, threshold):
    result = np.where(gray > threshold, 255, 0)
    return result.astype(np.uint8)