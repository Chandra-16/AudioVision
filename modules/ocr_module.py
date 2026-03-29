import easyocr
import numpy as np
from PIL import Image
import re
from utils.error_handler import handle_ocr_error

# Load once at module level (expensive operation)
_reader_cache = {}


def get_reader(langs=('en',)):
    key = tuple(sorted(langs))
    if key not in _reader_cache:
        _reader_cache[key] = easyocr.Reader(list(langs), gpu=False)
    return _reader_cache[key]


def extract_text_from_image(uploaded_image, langs=('en',), confidence_threshold=0.3):
    try:
        img = Image.open(uploaded_image).convert("RGB")
        img_np = np.array(img)

        reader = get_reader(langs)
        results = reader.readtext(img_np)

        # Filter by confidence score and extract text
        texts = [
            item[1]
            for item in results
            if item[2] >= confidence_threshold
        ]

        text = " ".join(texts)
        text = re.sub(r"\s+", " ", text).strip()

        if not text:
            return "No text detected in the image."

        return text

    except Exception as e:
        return handle_ocr_error(e)


def extract_text_with_boxes(uploaded_image, langs=('en',)):
    """Returns list of (text, confidence, bounding_box) for visualization."""
    try:
        img = Image.open(uploaded_image).convert("RGB")
        img_np = np.array(img)

        reader = get_reader(langs)
        results = reader.readtext(img_np)

        return [
            {"text": item[1], "confidence": round(item[2] * 100, 1), "box": item[0]}
            for item in results
        ]

    except Exception as e:
        return []

def extract_text_from_array(img_np, langs=('en',), confidence_threshold=0.3):
    """
    Directly process a raw numpy array (like a webcam frame) to save time.
    """
    try:
        reader = get_reader(langs)
        results = reader.readtext(img_np)

        # Filter by confidence score and extract text
        texts = [item[1] for item in results if item[2] >= confidence_threshold]

        text = " ".join(texts)
        text = re.sub(r"\s+", " ", text).strip()

        return text if text else None
    except Exception as e:
        return None