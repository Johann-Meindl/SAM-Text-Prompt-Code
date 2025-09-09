#This code was created with the assistance of OpenAI’s ChatGPT.

import os
import numpy as np
import cv2
import torch
import rasterio
import geopandas as gpd
import matplotlib.pyplot as plt
from PIL import Image
from shapely.geometry import box, Polygon
from torchvision import transforms
from skimage import measure

from groundingdino.util.inference import load_model, predict
from segment_anything import sam_model_registry, SamPredictor

# === Contrast and Gamma adjustment ===
def stretch_contrast_percentile(image, low=1, high=99):
    stretched = np.zeros_like(image, dtype=np.uint8)
    for i in range(3):
        band = image[..., i].astype(np.float32)
        p_low = np.percentile(band, low)
        p_high = np.percentile(band, high)
        if p_high - p_low < 1:
            stretched[..., i] = np.clip(band, 0, 255).astype(np.uint8)
        else:
            norm = (band - p_low) / (p_high - p_low)
            stretched[..., i] = (np.clip(norm, 0, 1) * 255).astype(np.uint8)
    return stretched

def adjust_gamma(image, gamma=1.1):
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(image, table)

# === Geo transformations ===
def pixel_to_geo(coords, transform):
    geo_coords = []
    for x, y in coords:
        geo_x, geo_y = rasterio.transform.xy(transform, y, x)
        geo_coords.append((geo_x, geo_y))
    return geo_coords

def save_boxes_as_shp(boxes, transform, crs, output_path):
    polys = []
    for b in boxes:
        x0, y0, x1, y1 = b
        geo_corners = pixel_to_geo([(x0, y0), (x1, y1)], transform)
        (gx0, gy0), (gx1, gy1) = geo_corners
        polys.append(box(gx0, gy0, gx1, gy1))
    gdf = gpd.GeoDataFrame(geometry=polys, crs=crs)
    gdf.to_file(output_path)

def mask_to_polygons(mask):
    contours = measure.find_contours(mask.astype(np.uint8), 0.5)
    polygons = []
    for contour in contours:
        coords = [(float(c[1]), float(c[0])) for c in contour]
        poly = Polygon(coords)
        if poly.is_valid and poly.area > 10:
            polygons.append(poly)
    return polygons

def save_masks_as_shp(masks, transform, crs, output_path):
    all_polys = []
    for mask in masks:
        pixel_polys = mask_to_polygons(mask)
        for poly in pixel_polys:
            geo_coords = pixel_to_geo(list(poly.exterior.coords), transform)
            geo_poly = Polygon(geo_coords)
            if geo_poly.is_valid:
                all_polys.append(geo_poly)
    gdf = gpd.GeoDataFrame(geometry=all_polys, crs=crs)
    gdf.to_file(output_path)

# === Main function ===
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # === Paths (Replace with your actual paths) ===
    IMAGE_PATH = r"your/path/to/image.tif"
    GD_CONFIG = r"your/path/to/GroundingDINO_config.py"
    GD_CHECKPOINT = r"your/path/to/groundingdino_weights.pth"
    SAM_CHECKPOINT = r"your/path/to/sam_vit_h.pth"
    OUTPUT_DIR = r"your/path/to/output_directory"
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # === Load image ===
    with rasterio.open(IMAGE_PATH) as src:
        transform = src.transform
        crs = src.crs
        bands = [4, 3, 2]
        image = np.stack([src.read(b) for b in bands], axis=2)

    # === Contrast and gamma correction ===
    img_stretched = stretch_contrast_percentile(image)
    img_gamma = adjust_gamma(img_stretched)
    img_rgb = Image.fromarray(img_gamma)

    # === Prepare GroundingDINO ===
    gd_model = load_model(GD_CONFIG, GD_CHECKPOINT)
    gd_model.to(device)
    gd_model.eval()

    transform_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform_tensor(img_rgb).unsqueeze(0).to(device)

    # === Prediction with GroundingDINO ===
    boxes_norm, logits, phrases = predict(
        model=gd_model,
        image=img_tensor.squeeze(0),
        caption="building",
        box_threshold=0.1,
        text_threshold=0.05,
        device=device
    )

    W, H = img_rgb.size
    boxes_px = [[x0 * W, y0 * H, x1 * W, y1 * H] for x0, y0, x1, y1 in boxes_norm]

    # === Prepare SAM ===
    sam = sam_model_registry["vit_h"](checkpoint=SAM_CHECKPOINT)
    sam.to(device)
    predictor = SamPredictor(sam)
    predictor.set_image(np.array(img_rgb))

    masks = []
    for box in boxes_px:
        input_box = np.array(box)
        mask, score, logit = predictor.predict(
            box=input_box[None, :],
            multimask_output=False
        )
        masks.append(mask[0])

    # === Visualization with bounding boxes and masks ===
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(img_rgb)
    for box in boxes_px:
        x0, y0, x1, y1 = box
        rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                             edgecolor='green', facecolor='none', linewidth=2)
        ax.add_patch(rect)
    for mask in masks:
        ax.contour(mask, colors='cyan', linewidths=1)
    ax.set_title("Bounding Boxes (green) + SAM Masks (cyan)")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # === Save shapefiles ===
    save_boxes_as_shp(boxes_px, transform, crs, os.path.join(OUTPUT_DIR, "buildings_boxes.shp"))
    save_masks_as_shp(masks, transform, crs, os.path.join(OUTPUT_DIR, "buildings_masks.shp"))

    print("[✅] Shapefiles saved in:", OUTPUT_DIR)

# === Entry point ===
if __name__ == "__main__":
    main()
