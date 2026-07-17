# -*- coding: utf-8 -*-
"""
Generate YOLO annotation bounding boxes from adenovirus particle
centre coordinates.

The script:
1. Reads particle-position text files.
2. Generates fixed-size bounding boxes.
3. Converts annotations to YOLO format.
4. Produces verification images with drawn bounding boxes.

@author: Olivier.Rukundo, Ph.D., University of Eastern Finland, July 17, 2026
"""

from pathlib import Path
import cv2
import numpy as np

positions_folder = Path(
    r"C:\positions"
)

images_folder = Path(
    r"C:\images"
)

labels_folder = Path(
    r"C:\labels"
)

highlight_folder = Path(
    r"C:\highlighted"
)

class_id = 0
box_width = 60
box_height = 60
line_thickness = 2

position_suffix = "_particlepositions"

image_extensions = {
    ".tif",
    ".tiff",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp"
}

labels_folder.mkdir(parents=True, exist_ok=True)
highlight_folder.mkdir(parents=True, exist_ok=True)

if not positions_folder.exists():
    raise FileNotFoundError(
        f"Positions folder not found: {positions_folder}"
    )

if not images_folder.exists():
    raise FileNotFoundError(
        f"Images folder not found: {images_folder}"
    )

position_files = sorted(
    path
    for path in positions_folder.rglob("*.txt")
    if path.is_file()
)

if not position_files:
    raise FileNotFoundError(
        f"No .txt files found in: {positions_folder}"
    )

all_images = [
    path
    for path in images_folder.rglob("*")
    if path.is_file() and path.suffix.lower() in image_extensions
]

image_lookup = {}

for image_path in all_images:
    image_lookup.setdefault(
        image_path.stem.lower(),
        image_path
    )

processed_count = 0
missing_image_count = 0
failed_count = 0
total_particles = 0

for input_file in position_files:
    print(f"\nProcessing: {input_file.name}")

    image_stem = input_file.stem

    if image_stem.lower().endswith(position_suffix.lower()):
        image_stem = image_stem[:-len(position_suffix)]

    image_path = image_lookup.get(image_stem.lower())

    if image_path is None:
        print(f"Image not found for: {input_file.name}")
        print(f"Expected image name: {image_stem}")
        missing_image_count += 1
        continue

    try:
        lines = [
            line.strip()
            for line in input_file.read_text(
                encoding="utf-8",
                errors="ignore"
            ).splitlines()
            if line.strip()
        ]

        text_image_width = None
        text_image_height = None
        positions = []

        i = 0

        while i < len(lines):
            current_line = lines[i].strip().lower()

            if current_line == "image size":
                if i + 1 >= len(lines):
                    raise ValueError(
                        "Missing values after 'image size'."
                    )

                values = (
                    lines[i + 1]
                    .replace(",", ";")
                    .split(";")
                )

                if len(values) < 2:
                    raise ValueError(
                        f"Invalid image-size line: {lines[i + 1]}"
                    )

                text_image_width = int(
                    round(float(values[0].strip()))
                )

                text_image_height = int(
                    round(float(values[1].strip()))
                )

                i += 2

            elif current_line == "particleposition":
                if i + 1 >= len(lines):
                    raise ValueError(
                        "Missing values after 'particleposition'."
                    )

                values = (
                    lines[i + 1]
                    .replace(",", ";")
                    .split(";")
                )

                if len(values) < 2:
                    raise ValueError(
                        f"Invalid particle-position line: "
                        f"{lines[i + 1]}"
                    )

                center_x = int(
                    round(float(values[0].strip()))
                )

                center_y = int(
                    round(float(values[1].strip()))
                )

                positions.append((center_x, center_y))
                i += 2

            else:
                i += 1

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_UNCHANGED
        )

        if image is None:
            raise ValueError(
                f"Could not read image: {image_path}"
            )

        actual_height, actual_width = image.shape[:2]

        if (
            text_image_width is not None
            and text_image_height is not None
            and (
                text_image_width != actual_width
                or text_image_height != actual_height
            )
        ):
            print(
                f"Warning: text file size is "
                f"{text_image_width}x{text_image_height}, "
                f"but image size is "
                f"{actual_width}x{actual_height}"
            )

        if image.dtype == np.uint16:
            display_image = cv2.normalize(
                image,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

        elif image.dtype == np.uint8:
            display_image = image.copy()

        else:
            display_image = cv2.normalize(
                image,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

        if display_image.ndim == 2:
            highlighted = cv2.cvtColor(
                display_image,
                cv2.COLOR_GRAY2BGR
            )

        elif display_image.shape[2] == 4:
            highlighted = cv2.cvtColor(
                display_image,
                cv2.COLOR_BGRA2BGR
            )

        else:
            highlighted = display_image.copy()

        yolo_labels = []

        for particle_number, position in enumerate(
            positions,
            start=1
        ):
            original_x, original_y = position

            center_x = min(
                max(original_x, 0),
                actual_width - 1
            )

            center_y = min(
                max(original_y, 0),
                actual_height - 1
            )

            x_min = max(
                0,
                center_x - box_width / 2
            )

            y_min = max(
                0,
                center_y - box_height / 2
            )

            x_max = min(
                actual_width,
                center_x + box_width / 2
            )

            y_max = min(
                actual_height,
                center_y + box_height / 2
            )

            clipped_width = x_max - x_min
            clipped_height = y_max - y_min

            clipped_center_x = x_min + clipped_width / 2
            clipped_center_y = y_min + clipped_height / 2

            normalized_center_x = (
                clipped_center_x / actual_width
            )

            normalized_center_y = (
                clipped_center_y / actual_height
            )

            normalized_width = (
                clipped_width / actual_width
            )

            normalized_height = (
                clipped_height / actual_height
            )

            normalized_center_x = min(
                max(normalized_center_x, 0.0),
                1.0
            )

            normalized_center_y = min(
                max(normalized_center_y, 0.0),
                1.0
            )

            normalized_width = min(
                max(normalized_width, 0.0),
                1.0
            )

            normalized_height = min(
                max(normalized_height, 0.0),
                1.0
            )

            yolo_labels.append(
                (
                    class_id,
                    normalized_center_x,
                    normalized_center_y,
                    normalized_width,
                    normalized_height
                )
            )

            draw_x_min = int(round(x_min))
            draw_y_min = int(round(y_min))
            draw_x_max = int(round(x_max)) - 1
            draw_y_max = int(round(y_max)) - 1

            draw_x_max = min(
                max(draw_x_max, 0),
                actual_width - 1
            )

            draw_y_max = min(
                max(draw_y_max, 0),
                actual_height - 1
            )

            cv2.rectangle(
                highlighted,
                (draw_x_min, draw_y_min),
                (draw_x_max, draw_y_max),
                (0, 255, 0),
                line_thickness
            )

            cv2.circle(
                highlighted,
                (center_x, center_y),
                3,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                highlighted,
                str(particle_number),
                (
                    draw_x_min,
                    max(15, draw_y_min - 5)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA
            )

        output_file = labels_folder / f"{image_stem}.txt"

        with output_file.open(
            "w",
            encoding="utf-8"
        ) as file:
            for label in yolo_labels:
                (
                    label_class_id,
                    normalized_center_x,
                    normalized_center_y,
                    normalized_width,
                    normalized_height
                ) = label

                file.write(
                    f"{label_class_id} "
                    f"{normalized_center_x:.6f} "
                    f"{normalized_center_y:.6f} "
                    f"{normalized_width:.6f} "
                    f"{normalized_height:.6f}\n"
                )

        highlighted_image = (
            highlight_folder
            / f"{image_stem}_highlighted.png"
        )

        success = cv2.imwrite(
            str(highlighted_image),
            highlighted
        )

        if not success:
            raise RuntimeError(
                f"Could not save highlighted image: "
                f"{highlighted_image}"
            )

        print(f"Image found: {image_path.name}")
        print(f"Particles found: {len(positions)}")
        print(f"YOLO labels saved: {output_file.name}")
        print(
            f"Highlighted image saved: "
            f"{highlighted_image.name}"
        )

        processed_count += 1
        total_particles += len(positions)

    except Exception as error:
        print(f"Failed: {input_file.name}")
        print(f"Reason: {error}")
        failed_count += 1

print("\nCompleted")
print(f"Processed successfully: {processed_count}")
print(f"Total particles labelled: {total_particles}")
print(f"Missing matching images: {missing_image_count}")
print(f"Failed files: {failed_count}")
print(f"YOLO labels folder: {labels_folder}")
print(f"Highlighted-image folder: {highlight_folder}")