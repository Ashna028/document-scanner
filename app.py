"""Document Scanner - a Flask web app.

Upload a photo of a document. The app finds the page, straightens it,
cleans it up and gives you a scan you can download as an image or PDF.
"""

import io
import os

import cv2
from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

from scanner import scan_image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB uploads

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}


def allowed_file(filename):
    return "." in filename and \
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/scan", methods=["POST"])
def scan():
    if "file" not in request.files:
        return jsonify({"error": "No file was uploaded."}), 400
    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Please upload a PNG, JPG, JPEG, WEBP or BMP image."}), 400

    mode = request.form.get("mode", "color")
    if mode not in ("color", "gray", "blackwhite"):
        mode = "color"

    try:
        scanned, found, original_size = scan_image(file.read(), mode)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    ok, encoded = cv2.imencode(".jpg", scanned, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        return jsonify({"error": "Failed to process the image."}), 500

    response = send_file(
        io.BytesIO(encoded.tobytes()),
        mimetype="image/jpeg",
        as_attachment=False,
        download_name="scanned.jpg",
    )
    response.headers["X-Document-Found"] = "yes" if found else "no"
    response.headers["X-Original-Size"] = f"{original_size[1]}x{original_size[0]}"
    response.headers["X-Scanned-Size"] = f"{scanned.shape[1]}x{scanned.shape[0]}"
    return response


@app.route("/scan-pdf", methods=["POST"])
def scan_pdf():
    """Same as /scan, but returns the result as a one-page PDF."""
    if "file" not in request.files:
        return jsonify({"error": "No file was uploaded."}), 400
    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Please upload a PNG, JPG, JPEG, WEBP or BMP image."}), 400

    mode = request.form.get("mode", "color")
    if mode not in ("color", "gray", "blackwhite"):
        mode = "color"

    try:
        scanned, _found, _size = scan_image(file.read(), mode)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    rgb = cv2.cvtColor(scanned, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    pdf_buffer = io.BytesIO()
    pil_image.save(pdf_buffer, "PDF", resolution=200.0)
    pdf_buffer.seek(0)
    return send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="scanned.pdf",
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=True)
