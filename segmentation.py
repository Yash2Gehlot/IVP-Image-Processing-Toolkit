import cv2
import numpy as np
from sklearn.cluster import KMeans


def kmeans_segmentation(img, k=3):
    if img is None:
        return None

    pixels = img.reshape((-1, 1))

    kmeans = KMeans(
        n_clusters=k,
        random_state=0,
        n_init=10
    )

    kmeans.fit(pixels)

    centers = np.uint8(kmeans.cluster_centers_)

    segmented = centers[kmeans.labels_.flatten()]

    segmented = segmented.reshape(img.shape)

    return segmented


def region_growing(img, seed=None, threshold=10):
    if img is None:
        return None

    rows, cols = img.shape

    if seed is None:
        seed = (rows // 2, cols // 2)

    segmented = np.zeros_like(img)

    visited = np.zeros_like(img, dtype=bool)

    seed_value = int(img[seed])

    stack = [seed]

    while stack:
        x, y = stack.pop()

        if x < 0 or x >= rows or y < 0 or y >= cols:
            continue

        if visited[x, y]:
            continue

        visited[x, y] = True

        if abs(int(img[x, y]) - seed_value) <= threshold:
            segmented[x, y] = 255

            stack.append((x + 1, y))
            stack.append((x - 1, y))
            stack.append((x, y + 1))
            stack.append((x, y - 1))

    return segmented