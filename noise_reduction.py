import cv2


def bilateral_filter(img):
    """
    Reduce noise while preserving edges.
    """

    if img is None:
        return None

    return cv2.bilateralFilter(
        img,
        d=9,
        sigmaColor=75,
        sigmaSpace=75
    )


def non_local_means(img):
    """
    Remove noise using Non-Local Means Denoising.
    """

    if img is None:
        return None

    return cv2.fastNlMeansDenoising(
        img,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21
    )