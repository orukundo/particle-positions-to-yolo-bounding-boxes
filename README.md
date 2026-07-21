# Adenovirus Particle Positions to YOLO Bounding Boxes

This Python script is used for converting adenovirus particle center coordinates into YOLO-compatible object detection annotation bounding boxes.

---

## Features

- Converts particle center coordinates into YOLO annotation files.
- Generates fixed-size bounding boxes for every annotated particle.
- Automatically clips bounding boxes that extend beyond image boundaries.
- Supports multiple image formats (`.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`, `.bmp`).
- Produces visualization images with bounding boxes overlaid for annotation verification.

---

## Input

The script expects:

```
dataset/
│
├── images/
│   ├── image1.tif
│   ├── image2.tif
│   └── ...
│
└── positions/
    ├── image1_particlepositions.txt
    ├── image2_particlepositions.txt
    └── ...
```

Each particle position file contains the image dimensions and the center coordinates of annotated particles.

Example:

```
image size
1376;1032

particleposition
532;487

particleposition
824;312
```

---

## Output

The script creates

```
labels/
```

containing YOLO annotation files

```
class_id x_center y_center width height
```

and

```
highlighted/
```

containing verification images with

- bounding boxes
- particle centers
- particle numbering

---

## Bounding Boxes

A fixed bounding box is generated around every annotated particle center.

The default bounding box size is

```
60 × 60 pixels
```

This size was empirically selected based on the approximate size of adenovirus particles observed in TEM images.

Bounding boxes intersecting the image boundary are automatically clipped to remain within the image before conversion to normalized YOLO coordinates.

---

## Requirements

- Python 3.10+
- OpenCV
- NumPy

Install dependencies with

```bash
pip install opencv-python numpy
```

---

## Running

Edit the folder paths at the beginning of the script and run

```bash
python generate_yolo_annotations.py
```

## Author

Olivier Rukundo, Ph.D.
University of Limerick
