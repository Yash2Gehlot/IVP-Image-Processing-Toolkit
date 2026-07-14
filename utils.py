from PIL import Image, ImageTk
import numpy as np


def display_image(img, label):
    """Safely display a numpy image in a Tkinter label.

    Handles None input, converts OpenCV BGR->RGB for color images,
    and ensures the image is a uint8 numpy array before creating a
    PIL Image.
    """

    # If there's no image, clear the label and return
    if img is None:
        label.config(image="")
        label.image = None
        return

    arr = np.asarray(img)

    # Ensure correct dtype
    if arr.dtype != np.uint8:
        # Try to scale/convert floats in [0,1] to 0-255, otherwise cast
        if np.issubdtype(arr.dtype, np.floating):
            arr = (255 * np.clip(arr, 0.0, 1.0)).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)

    # Convert BGR (OpenCV) to RGB for 3-channel images
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr[..., ::-1]

    image = Image.fromarray(arr)
    image.thumbnail((500, 500))

    photo = ImageTk.PhotoImage(image)

    label.config(image=photo)

    label.image = photo