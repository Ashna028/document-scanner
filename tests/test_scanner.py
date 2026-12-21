"""Regression tests for DocScan detection.

Covers the reported bug where a slide-like image came back as a thin
cropped strip because an inner box was mistaken for the page.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scanner import scan_image  # noqa: E402


def encode(image):
    ok, buf = cv2.imencode(".png", image)
    assert ok
    return buf.tobytes()


def slide_like_image():
    """Full-frame slide with heading, inner boxes plus a side picture."""
    img = np.full((720, 1280, 3), 255, np.uint8)
    cv2.rectangle(img, (0, 90), (1280, 98), (0, 120, 240), -1)
    cv2.putText(img, "Conclusion", (540, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    for i, text in enumerate(
            ["Daraz changed shopping habits in Pakistan",
             "Marketing plus trust equals long-term success",
             "Thank you - Questions are welcome"]):
        y = 170 + i * 160
        cv2.rectangle(img, (110, y), (820, y + 120), (225, 240, 252), -1)
        cv2.putText(img, text, (170, y + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (60, 60, 60), 2)
    cv2.circle(img, (1040, 360), 130, (240, 140, 40), -1)
    cv2.circle(img, (1040, 360), 80, (255, 255, 255), -1)
    return img


def tilted_document():
    """White page photographed at an angle on a dark table."""
    img = np.full((900, 1200, 3), (45, 40, 38), np.uint8)
    pts = np.array([[260, 140], [940, 90], [1010, 760], [200, 820]])
    cv2.fillPoly(img, [pts], (250, 250, 250))
    for i in range(9):
        y = 220 + i * 62
        cv2.line(img, (330, y), (880, y - 18), (70, 70, 70), 5)
    return img


def test_slide_shows_full_image_not_strip():
    scanned, _found, _size = scan_image(encode(slide_like_image()))
    h, w = scanned.shape[:2]
    assert h > 500, f"slide came back cropped: {w}x{h}"
    assert abs(w / h - 1280 / 720) < 0.25


def test_tilted_document_is_detected_and_straightened():
    scanned, found, _size = scan_image(encode(tilted_document()))
    h, w = scanned.shape[:2]
    assert found is True
    assert 550 < w < 850 and 550 < h < 800
    assert 0.8 < w / h < 1.35


def test_all_modes_keep_full_slide():
    data = encode(slide_like_image())
    for mode in ("color", "gray", "blackwhite"):
        scanned, _found, _size = scan_image(data, mode)
        assert scanned.shape[0] > 500


def test_bad_bytes_rejected():
    try:
        scan_image(b"not an image")
    except ValueError:
        return
    raise AssertionError("bad bytes should raise ValueError")


if __name__ == "__main__":
    test_slide_shows_full_image_not_strip()
    test_tilted_document_is_detected_and_straightened()
    test_all_modes_keep_full_slide()
    test_bad_bytes_rejected()
    print("ALL TESTS PASSED (4 checks)")
