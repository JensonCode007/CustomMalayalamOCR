import cv2
import os
import numpy as np

INPUT_DIR = "data/lines"
OUTPUT_DIR = "data/words"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def segment_words(image_path, output_prefix):
    img = cv2.imread(image_path, 0)
    if img is None: 
        return 0

    thresh = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 15, 10
    )

    # 🔥 Step 2: Dilation (Slightly increased vertical connection)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    bounding_boxes = [b for b in bounding_boxes if b[2] > 10 and b[3] > 10]

    if not bounding_boxes: 
        return 0

    # 🔥 Step 3: Sort left-to-right
    bounding_boxes.sort(key=lambda b: b[0]) 

    # 🔥 Step 4: Vertical Merge Logic (CRITICAL FOR MALAYALAM)
    # This groups symbols (like Chandrakkala) with the letters below them
    merged_boxes = []
    for x, y, w, h in bounding_boxes:
        if not merged_boxes:
            merged_boxes.append([x, y, w, h])
        else:
            prev_x, prev_y, prev_w, prev_h = merged_boxes[-1]
            
            # If the current box overlaps horizontally with the previous box 
            # (meaning it sits above/below it), combine them into one larger box.
            # We add a 5px buffer just in case they are slightly offset.
            if x <= prev_x + prev_w + 5:
                new_x = min(prev_x, x)
                new_y = min(prev_y, y)
                new_w = max(prev_x + prev_w, x + w) - new_x
                new_h = max(prev_y + prev_h, y + h) - new_y
                merged_boxes[-1] = [new_x, new_y, new_w, new_h]
            else:
                merged_boxes.append([x, y, w, h])

    # 🔥 Step 5: Save the merged words
    count = 0
    for i, (x, y, w, h) in enumerate(merged_boxes):
        pad = 5
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img.shape[1], x + w + pad)
        y2 = min(img.shape[0], y + h + pad)

        word_img = img[y1:y2, x1:x2]

        out_path = os.path.join(OUTPUT_DIR, f"{output_prefix}_word_{i}.png")
        cv2.imwrite(out_path, word_img)
        count += 1

    return count

total_words = 0
for file in os.listdir(INPUT_DIR):
    if file.endswith(".png"):
        path = os.path.join(INPUT_DIR, file)
        prefix = file.replace(".png", "")
        
        n = segment_words(path, prefix)
        print(f"Processed {file} → {n} words")
        total_words += n

print(f"\n✅ Success! Extracted {total_words} words total to {OUTPUT_DIR}/")