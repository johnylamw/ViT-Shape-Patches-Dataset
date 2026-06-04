import csv
import random
from pathlib import Path
from PIL import Image, ImageDraw

IMAGE_SIZE = 224
PATCH_SIZE = 16
PATCH_GRID_SIZE = IMAGE_SIZE // PATCH_SIZE

MIN_SHAPE_SIZE = 8
MAX_SHAPE_SIZE = 10
CENTER_JITTER = 2

OUTPUT_DIR = Path("./dataset")

# For training dataset only, map shape to it's respective quadrant location
QUADRANT_TRAIN_MAPPING = {
    "square": "top_left",
    "circle": "top_right",
    "triangle": "bottom_left",
    "diamond": "bottom_right",
}

# Uniform patches for each quadrant (4 total 7x7)
PATCH_RANGES = {
    "top_left": ((0, 6), (0, 6)),
    "top_right": ((0, 6), (7, 13)),
    "bottom_left": ((7, 13), (0, 6)),
    "bottom_right": ((7, 13), (7, 13)),
}


def select_random_patch_quadrant(quadrant):
    # randomly select the requested quadrant before converting it to pixels
    row_bounds, col_bounds = PATCH_RANGES[quadrant]
    return (random.randint(*row_bounds), random.randint(*col_bounds))


def get_patch_center_pixel(row, col):
    x = col * PATCH_SIZE + PATCH_SIZE // 2
    y = row * PATCH_SIZE + PATCH_SIZE // 2

    # adds a tiny jitter to deviate from the center pixel 
    x_center = x + random.randint(-CENTER_JITTER, CENTER_JITTER)
    y_center = y + random.randint(-CENTER_JITTER, CENTER_JITTER)

    return (x_center, y_center)


def draw_shape(shape, center, size):
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), "white")
    draw = ImageDraw.Draw(image)

    x, y = center
    radius = size // 2
    bounds = [x - radius, y - radius, x + radius, y + radius]

    if shape == "square":
        draw.rectangle(bounds, fill="black")
    elif shape == "circle":
        draw.ellipse(bounds, fill="black")
    elif shape == "triangle":
        draw.polygon([(x, y - radius), (x - radius, y + radius), (x + radius, y + radius)], fill="black")
    elif shape == "diamond":
        draw.polygon([(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)], fill="black")
    
    return image

def generate_shape_split(split_name, samples_per_shape, placement):
    print(split_name)
    split_dir = OUTPUT_DIR / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    labels_path = OUTPUT_DIR / f"{split_name}_labels.csv"

    LABEL_COLUMNS = [
        "relative_path",
        "label",
        "quadrant",
        "patch_row",
        "patch_col",
        "x",
        "y",
        "shape_size",
        "is_training_quadrant",
    ]

    with labels_path.open("w", newline="") as labels_file:
        writer = csv.DictWriter(labels_file, fieldnames=LABEL_COLUMNS)
        writer.writeheader()

        for shape in ["square", "circle", "triangle", "diamond"]:
            class_dir = split_dir / shape
            class_dir.mkdir(exist_ok=True)

            # retrieve the allowable quadrant for the shape to appear in
            training_quadrant = QUADRANT_TRAIN_MAPPING[shape]
            if placement == "trained_quadrant":
                allowed_quadrants = [training_quadrant]
            elif placement == "untrained_quadrant":
                allowed_quadrants = [
                    quadrant
                    for quadrant in PATCH_RANGES
                    if quadrant != training_quadrant
                ]

            for sample_index in range(samples_per_shape):
                idx = sample_index % len(allowed_quadrants)
                quadrant = allowed_quadrants[idx]
                patch_row, patch_col = select_random_patch_quadrant(quadrant)
                x, y = get_patch_center_pixel(patch_row, patch_col)
                size = random.randint(MIN_SHAPE_SIZE, MAX_SHAPE_SIZE)

                filename = f"{shape}_{sample_index}.png"
                path = Path(split_name) / shape / filename

                image = draw_shape(shape, (x, y), size)
                image.save(OUTPUT_DIR / path)

                writer.writerow(
                    {
                        "relative_path": path.as_posix(),
                        "label": shape,
                        "quadrant": quadrant,
                        "patch_row": patch_row,
                        "patch_col": patch_col,
                        "x": x,
                        "y": y,
                        "shape_size": size,
                        "is_training_quadrant": quadrant == training_quadrant,
                    }
                )

def main():
    random.seed(0)
    OUTPUT_DIR.mkdir(exist_ok=True)

    generate_shape_split("train", samples_per_shape=5000, placement="trained_quadrant")
    generate_shape_split("test_train_quadrant", samples_per_shape=1000, placement="trained_quadrant")
    generate_shape_split("test_out_of_train_quadrant", samples_per_shape=3000, placement="untrained_quadrant")
    print(f"Dataset generated ->: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()