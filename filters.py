import cv2
import numpy as np


def mean_filter(img):
    """
    Apply Mean Filter.
    """
    if img is None:
        return None

    return cv2.blur(img, (5, 5))


def median_filter(img):
    """
    Apply Median Filter.
    """
    if img is None:
        return None

    return cv2.medianBlur(img, 5)


def gaussian_filter(img):
    """
    Apply Gaussian Filter.
    """
    if img is None:
        return None

    return cv2.GaussianBlur(img, (5, 5), 0)


def laplacian_filter(img):
    """
    Apply Laplacian Filter.
    """
    if img is None:
        return None

    lap = cv2.Laplacian(img, cv2.CV_64F)

    lap = np.absolute(lap)

    lap = np.uint8(lap)

    return lap