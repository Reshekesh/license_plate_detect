import cv2
import pytesseract
import numpy as np

# Step 1: Read the license plate image
img = cv2.imread('plate.png')
if img is None:
    print("❌ Error: 'plate.png' not found.")
    exit()

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Step 2: Threshold to get binary image
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Step 3: Find contours (shapes)
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

bounding_boxes = []
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    # Filter only meaningful shapes (possible numbers/letters)
    if 15 < w < 100 and 25 < h < 120:
        bounding_boxes.append((x, y, w, h))
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Step 4: Sort from left to right
bounding_boxes = sorted(bounding_boxes, key=lambda b: b[0])

# Step 5: Use Tesseract OCR to detect text
# Make sure Tesseract is installed (you can install it from: https://github.com/UB-Mannheim/tesseract/wiki)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # <-- update if installed elsewhere

custom_config = r'--oem 3 --psm 6'
detected_text = pytesseract.image_to_string(gray, config=custom_config)
detected_text = detected_text.strip()

# Step 6: Display & save
cv2.imshow("Detected License Plate", img)
cv2.imwrite("result.png", img)

print("✅ Detected boxes:", bounding_boxes)
print("✅ Detected text:", detected_text)
print("✅ Output saved as result.png")

cv2.waitKey(0)
cv2.destroyAllWindows()

# Step 7: Also save text into a file
with open("detected_text.txt", "w") as f:
    f.write(detected_text)
