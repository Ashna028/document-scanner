# DocScan — Turn Photos into Clean Scans

DocScan is a small web app that turns a photo of a document into a proper scan. Take a picture of a page, a receipt, a whiteboard note or a form. The app finds the page edges, straightens the perspective and cleans the image up. You get a result that looks like it came from a real scanner.

## What it does

- Finds the four corners of your document with OpenCV edge detection
- Fixes the perspective so a tilted photo becomes a flat rectangle
- Offers three finishes below the scanned result: Color, Grayscale or crisp Black and White. Change the style any time to match your requirement
- Validates every detected page outline. Inner boxes or slide decorations are rejected, so the full image always shows instead of a cropped strip
- Light clean colourful interface with a matching favicon. It works well on desktop plus mobile
- Lets you download the scan as a JPG or as a one-page PDF
- Shows the original photo next to the scanned result so you can compare them
- Saves every scan in the three-dot menu at the top, with thumbnails plus view, download and delete options stored in the browser

## How it works

1. The photo goes through Gaussian blur and Canny edge detection
2. Four-sided contours are validated for page coverage, side lengths, corner angles plus aspect ratio. The largest valid page shape wins
3. A perspective transform warps that contour into a flat rectangle
4. The result is enhanced with histogram equalization or adaptive thresholding

If no clear page edges are found, the app still enhances the whole photo instead of failing.

## Tech used

- Python
- Flask
- OpenCV
- NumPy
- Pillow
- HTML, CSS and JavaScript for the front end

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser. Upload a photo and download your scan.

## Project structure

```
app.py                  Flask app with the scan and PDF routes
scanner.py              Edge detection, perspective fix and enhancement
templates/index.html    The full single-page interface
static/favicon.svg      Matching DocScan favicon
tests/test_scanner.py   Detection regression tests
requirements.txt        Python dependencies
```

## Why I built this

Scanners are slow to set up and phone scanner apps often hide the good features behind a paywall. DocScan does the core job in the browser with plain Python and OpenCV. It is a good example of real computer vision solving an everyday problem.
