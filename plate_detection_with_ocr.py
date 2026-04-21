import cv2
import os
from ultralytics import YOLO
import easyocr

# -----------------------------
# SETTINGS
# -----------------------------
MODEL_PATH = "LP-detection.pt"
INPUT_FOLDER = "detected_vehicles"
OUTPUT_FOLDER = "output_images"
CONF_THRESHOLD = 0.5

# -----------------------------
# LOAD MODEL + OCR
# -----------------------------
print("Loading model...")
model = YOLO(MODEL_PATH)

print("Loading OCR...")
reader = easyocr.Reader(['en'], gpu=False)   # GPU is not available on your system

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

valid_extensions = (".jpg", ".jpeg", ".png")

# -----------------------------
# PROCESS IMAGES
# -----------------------------
for filename in os.listdir(INPUT_FOLDER):

    if filename.lower().endswith(valid_extensions):

        print(f"\nProcessing: {filename}")

        image_path = os.path.join(INPUT_FOLDER, filename)
        image = cv2.imread(image_path)

        if image is None:
            print("❌ Could not read image!")
            continue

        h, w = image.shape[:2]

        # -------- YOLO DETECTION --------
        results = model.predict(
            source=image_path,
            conf=CONF_THRESHOLD,
            save=False,
            verbose=False
        )

        if len(results[0].boxes) == 0:
            print("❌ No plate detected!")
            continue

        for box in results[0].boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # -----------------------------
            # ADD PADDING (VERY IMPORTANT)
            # -----------------------------
            pad_x = int((x2 - x1) * 0.15)
            pad_y = int((y2 - y1) * 0.40)

            x1 = max(0, x1 - pad_x)
            y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x)
            y2 = min(h, y2 + pad_y)
            conf = float(box.conf[0])

            # -------- SAFE CROP --------
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            plate_crop = image[y1:y2, x1:x2]

            if plate_crop.size == 0:
                continue

            # -------- RESIZE (VERY IMPORTANT) --------
            plate_crop = cv2.resize(
                plate_crop,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            # -------- OCR PREPROCESSING (INDIAN PLATES) --------
            gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

            gray = cv2.convertScaleAbs(gray, alpha=2, beta=20)

            gray = cv2.GaussianBlur(gray, (5,5), 0)

            thresh = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                35,
                5
            )

            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
            processed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

            # -------- OCR --------
            ocr_results = reader.readtext(
                processed,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            )

            plate_text = ""
            for (_, text, prob) in ocr_results:
                if prob > 0.4:
                    plate_text += text + " "

            plate_text = plate_text.strip()

            print(f"Detected Plate Text: {plate_text}")
            print(f"Confidence: {conf:.2f}")

            # -------- DRAW BOX --------
            cv2.rectangle(image, (x1, y1), (x2, y2),
                          (0,255,0), 2)

            cv2.putText(image, plate_text,
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0,255,0), 2)

        # -------- SAVE OUTPUT --------
        output_path = os.path.join(OUTPUT_FOLDER, filename)
        cv2.imwrite(output_path, image)

print("\n✅ ANPR Processing Completed!")