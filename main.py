import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import utils
import filters
import derivatives
import enhancement
import histogram
import morphology
import segmentation
import noise_reduction


class IVPApp:
    def __init__(self, root):
        self.root = root
        self.root.title("IVP Image Processing Toolkit")
        self.root.geometry("1100x650")
        self.root.configure(bg="white")

        # Variables
        self.original_image = None
        self.processed_image = None

        # Create Menu
        self.create_menu()

        # ================= IMAGE AREA =================

        self.image_frame = tk.Frame(
            root,
            bg="white"
        )
        self.image_frame.pack(
            expand=True,
            pady=20
        )

        # Original Image Frame
        self.left_frame = tk.Frame(
            self.image_frame,
            bg="white"
        )
        self.left_frame.pack(
            side="left",
            padx=40
        )

        # Processed Image Frame
        self.right_frame = tk.Frame(
            self.image_frame,
            bg="white"
        )
        self.right_frame.pack(
            side="right",
            padx=40
        )


        # Titles
        tk.Label(
            self.left_frame,
            text="Original Image",
            font=("Arial", 14, "bold"),
            bg="white"
        ).pack(pady=10)

        tk.Label(
            self.right_frame,
            text="Processed Image",
            font=("Arial", 14, "bold"),
            bg="white"
        ).pack(pady=10)

        # Image Labels
        self.original_label = tk.Label(
            self.left_frame,
            bg="white"
        )
        self.original_label.pack()

        self.processed_label = tk.Label(
            self.right_frame,
            bg="white"
        )
        self.processed_label.pack()

        # ================= BUTTONS =================

        button_frame = tk.Frame(
            root,
            bg="white"
        )

        button_frame.pack(
            pady=20
        )

        tk.Button(
            button_frame,
            text="Close Original",
            width=18,
            command=self.close_original
        ).pack(
            side="left",
            padx=15
        )

        tk.Button(
            button_frame,
            text="Close Processed",
            width=18,
            command=self.close_processed
        ).pack(
            side="left",
            padx=15
        )

        tk.Button(
            button_frame,
            text="Clear All",
            width=18,
            command=self.clear_all
        ).pack(
            side="left",
            padx=15
        )

    # ================= MENU =================

    def create_menu(self):
        menubar = tk.Menu(self.root)

        # File Menu
        file_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        file_menu.add_command(
            label="Open Image",
            command=self.open_image
        )
        file_menu.add_command(
            label="Save Processed Image",
            command=self.save_processed_image
        )

        file_menu.add_separator()

        file_menu.add_command(
            label="Exit",
            command=self.root.quit
        )

        menubar.add_cascade(
            label="File",
            menu=file_menu
        )

        # Filters Menu
        filter_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        filter_menu.add_command(
            label="Mean Filter",
            command=self.apply_mean
        )

        filter_menu.add_command(
            label="Median Filter",
            command=self.apply_median
        )

        filter_menu.add_command(
            label="Gaussian Filter",
            command=self.apply_gaussian
        )

        filter_menu.add_command(
            label="Laplacian Filter",
            command=self.apply_laplacian
        )

        menubar.add_cascade(
            label="Filters",
            menu=filter_menu
        )

        # Derivatives Menu
        derivative_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        derivative_menu.add_command(
            label="Sobel",
            command=self.apply_sobel
        )

        derivative_menu.add_command(
            label="Prewitt",
            command=self.apply_prewitt
        )

        derivative_menu.add_command(
            label="Canny",
            command=self.apply_canny
        )

        menubar.add_cascade(
            label="Derivatives",
            menu=derivative_menu
        )

        # Enhancement Menu
        enhancement_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        enhancement_menu.add_command(
            label="Contrast Enhancement",
            command=self.apply_contrast
        )

        menubar.add_cascade(
            label="Enhancement",
            menu=enhancement_menu
        )

        # Histogram Menu
        histogram_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        histogram_menu.add_command(
            label="Show Histogram",
            command=self.show_histogram
        )

        histogram_menu.add_command(
            label="Histogram Equalization",
            command=self.apply_histogram_equalization
        )

        menubar.add_cascade(
            label="Histogram",
            menu=histogram_menu
        )

        # Morphology Menu
        morph_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        morph_menu.add_command(
            label="Dilation",
            command=self.apply_dilation
        )

        morph_menu.add_command(
            label="Erosion",
            command=self.apply_erosion
        )

        morph_menu.add_command(
            label="Opening",
            command=self.apply_opening
        )

        morph_menu.add_command(
            label="Closing",
            command=self.apply_closing
        )

        morph_menu.add_command(
            label="Hit and Miss",
            command=self.apply_hitmiss
        )

        morph_menu.add_command(
            label="Skeletonization",
            command=self.apply_skeleton
        )

        menubar.add_cascade(
            label="Morphology",
            menu=morph_menu
        )
        # Segmentation Menu
        segment_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        segment_menu.add_command(
            label="K-Means",
            command=self.apply_kmeans
        )

        segment_menu.add_command(
            label="Region Growing",
            command=self.apply_region
        )

        menubar.add_cascade(
            label="Segmentation",
            menu=segment_menu
        )

        # Noise Reduction Menu
        noise_menu = tk.Menu(
            menubar,
            tearoff=0
        )

        noise_menu.add_command(
            label="Bilateral Filter",
            command=self.apply_bilateral
        )

        noise_menu.add_command(
            label="Non-Local Means",
            command=self.apply_non_local
        )

        menubar.add_cascade(
            label="Noise Reduction",
            menu=noise_menu
        )

        self.root.config(menu=menubar)

    # ================= OPEN IMAGE =================

    def open_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp")
            ]
        )

        if file_path:

            # Read RGB image
            color_img = cv2.imread(file_path)

            if color_img is None:
                messagebox.showerror(
                    "Open Image",
                    "Failed to open image file."
                )
                return

            self.close_processed()

            # Convert RGB to Grayscale
            self.original_image = cv2.cvtColor(
                color_img,
                cv2.COLOR_BGR2GRAY
            )

            # Display grayscale image
            utils.display_image(
                self.original_image,
                self.original_label
            )

    # ================= FILTERS =================

    def apply_mean(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = filters.mean_filter(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_median(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = filters.median_filter(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_gaussian(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = filters.gaussian_filter(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_laplacian(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = filters.laplacian_filter(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_sobel(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = derivatives.sobel(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_prewitt(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = derivatives.prewitt(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_canny(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = derivatives.canny(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_contrast(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = enhancement.contrast_enhancement(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def show_histogram(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        histogram.show_histogram(
            self.original_image
        )

    def apply_histogram_equalization(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = histogram.histogram_equalization(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_dilation(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = morphology.dilation(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_erosion(self):
        if self.original_image is None:
            return

        self.processed_image = morphology.erosion(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_opening(self):
        if self.original_image is None:
            return

        self.processed_image = morphology.opening(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_closing(self):
        if self.original_image is None:
            return

        self.processed_image = morphology.closing(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_hitmiss(self):
        if self.original_image is None:
            return

        self.processed_image = morphology.hit_and_miss(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_skeleton(self):
        if self.original_image is None:
            return

        self.processed_image = morphology.skeleton(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_kmeans(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = segmentation.kmeans_segmentation(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_region(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = segmentation.region_growing(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_bilateral(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = noise_reduction.bilateral_filter(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def apply_non_local(self):
        if self.original_image is None:
            messagebox.showwarning(
                "Warning",
                "Please open an image first."
            )
            return

        self.processed_image = noise_reduction.non_local_means(
            self.original_image
        )

        utils.display_image(
            self.processed_image,
            self.processed_label
        )

    def save_processed_image(self):

        if self.processed_image is None:
            messagebox.showwarning(
                "Warning",
                "No processed image available."
            )
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg"),
                ("Bitmap Image", "*.bmp")
            ]
        )

        if file_path:
            cv2.imwrite(
                file_path,
                self.processed_image
            )

            messagebox.showinfo(
                "Success",
                "Image saved successfully."
            )

    # ================= BUTTONS =================

    def close_original(self):
        self.original_label.config(image="")
        self.original_label.image = None
        self.original_image = None

    def close_processed(self):
        self.processed_label.config(image="")
        self.processed_label.image = None
        self.processed_image = None
        self.processed_rgb = None

    def clear_all(self):
        self.close_original()
        self.close_processed()


# ================= MAIN =================

root = tk.Tk()

app = IVPApp(root)

root.mainloop()