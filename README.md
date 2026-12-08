# DocScan — Turn Photos into Clean Scans

DocScan is a small web app that turns a photo of a document into a proper scan. Take a picture of a page, a receipt, a whiteboard note or a form. The app finds the page edges, straightens the perspective and cleans the image up. You get a result that looks like it came from a real scanner.

## What it does

- Finds the four corners of your document with OpenCV edge detection
- Fixes the perspective so a tilted photo becomes a flat rectangle
- Offers three finishes: Color, Grayscale or crisp Black and White
- Lets you download the scan as a JPG or as a one-page PDF
- Shows the original photo next to the scanned result so you can compare them

## How it works

1. The photo goes through Gaussian blur and Canny edge detection
2. The biggest four-sided contour is treated as the page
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
requirements.txt        Python dependencies
```

## Why I built this

Scanners are slow to set up and phone scanner apps often hide the good features behind a paywall. DocScan does the core job in the browser with plain Python and OpenCV. It is a good example of real computer vision solving an everyday problem.
