import cv2
import os
import numpy as np

INPUT_DIR = "data/raw"
OUTPUT_DIR = "data/lines"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def segment_lines(image_path, output_prefix):
    img = cv2.imread(image_path, 0)

    # 🔥 Step 1: Preprocessing
    img = cv2.GaussianBlur(img, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        10
    )

    # 🔥 Step 2: Break vertical connections
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.erode(thresh, kernel, iterations=1)

    # 🔥 Step 3: Horizontal projection
    projection = np.sum(thresh, axis=1).astype(np.float32)

    # 🔥 Step 4: Smooth projection
    projection = cv2.GaussianBlur(
        projection.reshape(-1, 1),
        (1, 15),
        0
    ).flatten()

    # 🔥 Step 5: Detect line regions
    threshold = np.max(projection) * 0.2

    lines = []
    start = None

    for i, val in enumerate(projection):
        if val > threshold and start is None:
            start = i
        elif val <= threshold and start is not None:
            end = i

            # filter noise
            if end - start > 20:
                lines.append((start, end))

            start = None

    # 🔥 Step 6: Save lines with padding
    count = 0

    for i, (y1, y2) in enumerate(lines):
        # ✅ padding (IMPORTANT for Malayalam vowels)
        pad = int((y2 - y1) * 0.6)

        y1_p = max(0, y1 - pad)
        y2_p = min(img.shape[0], y2 + pad)

        line_img = img[y1_p:y2_p, :]

        out_path = os.path.join(
            OUTPUT_DIR,
            f"{output_prefix}_line_{i}.png"
        )

        cv2.imwrite(out_path, line_img)
        count += 1

    return count


# 🚀 Run on all images
for file in os.listdir(INPUT_DIR):
    if file.endswith(".png"):
        path = os.path.join(INPUT_DIR, file)
        prefix = file.replace(".png", "")

        n = segment_lines(path, prefix)
        print(f"Processed {file} → {n} lines")