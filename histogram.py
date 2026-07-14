import cv2
import matplotlib.pyplot as plt


def show_histogram(img):
    if img is None:
        return

    plt.figure("Histogram")
    plt.hist(
        img.ravel(),
        bins=256,
        range=[0, 256]
    )

    plt.title("Image Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Number of Pixels")
    plt.grid(True)

    plt.show()


def histogram_equalization(img):
    if img is None:
        return None

    return cv2.equalizeHist(img)