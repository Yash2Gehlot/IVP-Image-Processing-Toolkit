import cv2
import numpy as np


def sobel(img):
    if img is None:
        return None

    sobel_x = cv2.Sobel(
        img,
        cv2.CV_64F,
        1,
        0,
        ksize=3
    )

    sobel_y = cv2.Sobel(
        img,
        cv2.CV_64F,
        0,
        1,
        ksize=3
    )

    magnitude = cv2.magnitude(
        sobel_x,
        sobel_y
    )

    magnitude = np.uint8(
        np.absolute(magnitude)
    )

    return magnitude


def prewitt(img):
    if img is None:
        return None

    kernel_x = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ])

    kernel_y = np.array([
        [-1, -1, -1],
        [0, 0, 0],
        [1, 1, 1]
    ])

    prewitt_x = cv2.filter2D(
        img,
        cv2.CV_64F,
        kernel_x
    )

    prewitt_y = cv2.filter2D(
        img,
        cv2.CV_64F,
        kernel_y
    )

    magnitude = cv2.magnitude(
        prewitt_x,
        prewitt_y
    )

    magnitude = np.uint8(
        np.absolute(magnitude)
    )

    return magnitude


def canny(img):
    if img is None:
        return None

    edges = cv2.Canny(
        img,
        100,
        200
    )

    return edges