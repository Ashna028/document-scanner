"""Document Scanner - core image processing.

Detects the document in a photo, fixes the perspective and cleans the
page up so it looks like a proper scan.

Detection is deliberately strict: a candidate four-corner shape is only
accepted when it really looks like a page. It must cover a good share of
the photo, have sensible side lengths, near right-angle corners and a
reasonable aspect ratio. Inner boxes, text blocks or slide decorations
fail these checks, so the full photo is enhanced instead of a thin
cropped strip being returned.
"""

import cv2
import numpy as np


def order_points(pts):
    """Put four corner points in top-left, top-right, bottom-right,
    bottom-left order."""
    rect = np.zeros((4, 2), dtype="float32")
    total = pts.sum(axis=1)
    rect[0] = pts[np.argmin(total)]      # top-left
    rect[2] = pts[np.argmax(total)]      # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]       # top-right
    rect[3] = pts[np.argmax(diff)]       # bottom-left
    return rect


def _side_lengths(rect):
    """Lengths of the top, right, bottom and left sides."""
    tl, tr, br, bl = rect
    return (
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - tr),
        np.linalg.norm(br - bl),
        np.linalg.norm(bl - tl),
    )


def _corner_angles(rect):
    """Interior angle in degrees at each corner."""
    angles = []
    for i in range(4):
        prev = rect[i - 1] - rect[i]
        nxt = rect[(i + 1) % 4] - rect[i]
        denom = np.linalg.norm(prev) * np.linalg.norm(nxt)
        if denom == 0:
            return None
        cos = np.clip(np.dot(prev, nxt) / denom, -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cos)))
    return angles


def _is_valid_document(rect, image_area, image_w, image_h):
    """Check that a four-corner shape plausibly is the whole page."""
    area = cv2.contourArea(rect.astype(np.float32))
    # The page should cover at least 18% of the photo. Anything smaller
    # is almost certainly an inner box, a picture or a text block.
    if area < 0.18 * image_area:
        return False
    top, right, bottom, left = _side_lengths(rect)
    width = max(top, bottom)
    height = max(left, right)
    if width < 80 or height < 80:
        return False
    # Opposite sides of a real page stay broadly similar in length.
    if min(top, bottom) / max(top, bottom) < 0.45:
        return False
    if min(left, right) / max(left, right) < 0.45:
        return False
    # Reject extreme aspect ratios such as thin strips.
    aspect = width / height
    if aspect > 3.2 or aspect < 0.31:
        return False
    # Corners of a page are near right angles, even in perspective.
    angles = _corner_angles(rect)
    if angles is None or any(a < 55 or a > 125 for a in angles):
        return False
    # The shape must be convex and stay inside the photo.
    if not cv2.isContourConvex(rect.astype(np.int32)):
        return False
    if (rect[:, 0].min() < -2 or rect[:, 1].min() < -2
            or rect[:, 0].max() > image_w + 2
            or rect[:, 1].max() > image_h + 2):
        return False
    return True


def four_point_transform(image, pts):
    """Warp the image so the four points become a flat rectangle.

    Output size follows the longer pair of opposite sides, which keeps
    the page aspect ratio instead of stretching it.
    """
    rect = order_points(pts)
    top, right, bottom, left = _side_lengths(rect)
    max_width = max(int(round(top)), int(round(bottom)), 1)
    max_height = max(int(round(left)), int(round(right)), 1)
    dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, matrix, (max_width, max_height))


def find_document_contour(image):
    """Find the page outline, or None when no valid page shape exists.

    Several edge settings are tried and every candidate is validated.
    The largest valid page shape wins.
    """
    image_h, image_w = image.shape[:2]
    image_area = float(image_w * image_h)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    candidates = []
    for low, high in ((75, 200), (50, 150), (30, 100)):
        edges = cv2.Canny(blurred, low, high)
        edges = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
        contours, _ = cv2.findContours(
            edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:12]
        for contour in contours:
            if cv2.contourArea(contour) < 0.18 * image_area:
                continue
            peri = cv2.arcLength(contour, True)
            for eps in (0.02, 0.015, 0.03, 0.01):
                approx = cv2.approxPolyDP(contour, eps * peri, True)
                if len(approx) != 4:
                    continue
                rect = order_points(approx.reshape(4, 2).astype(np.float32))
                if _is_valid_document(rect, image_area, image_w, image_h):
                    candidates.append(
                        (cv2.contourArea(rect), rect))
                    break

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def enhance_page(image, mode):
    """Clean the warped page up. Modes: color, gray, blackwhite."""
    if mode == "blackwhite":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 21, 12)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if mode == "gray":
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    # Gentle contrast lift only. Full histogram equalisation turns
    # pale slide boxes dark brown, so CLAHE with a low clip limit
    # keeps colours natural while cleaning the page up.
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    lab = cv2.merge((l, a, b))
    cleaned = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.convertScaleAbs(cleaned, alpha=1.03, beta=6)


def scan_image(image_bytes, mode="color"):
    """Run the full pipeline on raw image bytes.

    Returns (scanned_image, document_found, original_size).
    scanned_image is a BGR numpy array. When no valid page outline is
    found, the whole photo is enhanced so the full image always shows.
    """
    data = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read this file as an image.")
    contour = find_document_contour(image)
    if contour is not None:
        warped = four_point_transform(image, contour)
        # Final safety net: never return a sliver of the original.
        if warped.shape[0] < 0.25 * image.shape[0] \
                and warped.shape[1] < 0.9 * image.shape[1]:
            warped = image
            found = False
        else:
            found = True
    else:
        warped = image
        found = False
    return enhance_page(warped, mode), found, image.shape[:2]
