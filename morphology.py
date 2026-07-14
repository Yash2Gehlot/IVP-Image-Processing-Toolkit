import cv2
import numpy as np
from skimage.morphology import skeletonize


kernel = np.ones((5, 5), np.uint8)


def dilation(img):
    if img is None:
        return None

    return cv2.dilate(img, kernel, iterations=1)


def erosion(img):
    if img is None:
        return None

    return cv2.erode(img, kernel, iterations=1)


def opening(img):
    if img is None:
        return None

    return cv2.morphologyEx(
        img,
        cv2.MORPH_OPEN,
        kernel
    )


def closing(img):
    if img is None:
        return None

    return cv2.morphologyEx(
        img,
        cv2.MORPH_CLOSE,
        kernel
    )


def hit_and_miss(img):
    if img is None:
        return None

    _, binary = cv2.threshold(
        img,
        127,
        255,
        cv2.THRESH_BINARY
    )

    kernel_hm = np.array([
        [0, 1, 0],
        [1, -1, 1],
        [0, 1, 0]
    ], dtype=np.int8)

    result = cv2.morphologyEx(
        binary,
        cv2.MORPH_HITMISS,
        kernel_hm
    )

    return result


def skeleton(img):
    if img is None:
        return None

    _, binary = cv2.threshold(
        img,
        127,
        255,
        cv2.THRESH_BINARY
    )

    binary = binary // 255

    skel = skeletonize(binary)

    skel = (skel * 255).astype(np.uint8)

    return skel