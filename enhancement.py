import numpy as np


def contrast_enhancement(img):
    """
    Perform contrast stretching.
    """

    if img is None:
        return None

    min_val = np.min(img)
    max_val = np.max(img)

    # Prevent division by zero
    if max_val == min_val:
        return img.copy()

    enhanced = ((img - min_val) /
                (max_val - min_val)) * 255

    return enhanced.astype(np.uint8)