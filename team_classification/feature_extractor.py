import re
import csv
import logging
from pathlib import Path

# PyTorch Imports
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
import numpy as np # Added numpy for robust handling of feature arrays


# =========================
# Configuration & Paths
# =========================

# Setup logging (Better than using multiple print() statements)
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parents[1]
CROPS_ROOT = ROOT / "outputs" / "team_classification" / "crops"
FEATURES_ROOT = ROOT / "outputs" / "team_classification" / "features"

# Constants defined globally
BATCH_SIZE = 32
IMAGE_SIZE = 224
FEATURE_DIMENSION = 512 # ResNet-18 output dimension (before pooling)


# =========================
# Utility Functions
# =========================

def natural_key(name: str):
    """Converts a string to a list of integers and strings for correct sorting."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


# =========================
# Device Setup
# =========================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
logger.info(f"[INFO] Using device: {DEVICE}")


# =========================
# Image Transformation
# =========================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406], # ImageNet means
        std=[0.229, 0.224, 0.225]  # ImageNet stds
    )
])


# =========================
# Model Loading (ResNet18 Feature Extractor)
# =========================

def load_model():
    """Loads and prepares the ResNet18 model for feature extraction."""
    logger.info("Loading ResNet18 model...")
    weights = models.ResNet18_Weights.DEFAULT

    resnet = models.resnet18(weights=weights)

    # Remove the final classification layer (the fully connected layer)
    feature_model = nn.Sequential(*list(resnet.children())[:-1])

    feature_model.to(DEVICE)
    feature_model.eval() # Set to evaluation mode

    logger.info("Model loaded and ready for feature extraction.")
    return feature_model


# =========================
# Feature Extraction Core Logic
# =========================

def extract_batch_features(model, image_paths):
    """Processes a batch of images through the model."""
    images = []

    for path in image_paths:
        try:
            with Image.open(path) as image:
                image_tensor = transform(image.convert("RGB"))
            images.append(image_tensor)
        except OSError as error:
            raise ValueError(f"Unable to read crop image: {path}") from error

    if not images:
        return np.empty((0, FEATURE_DIMENSION))

    batch = torch.stack(images).to(DEVICE)

    with torch.no_grad():
        features = model(batch)

    features = features.squeeze(-2).squeeze(-1)
    if features.shape != (len(image_paths), FEATURE_DIMENSION):
        raise ValueError(
            f"Expected {len(image_paths)} feature vectors of size "
            f"{FEATURE_DIMENSION}, received {tuple(features.shape)}"
        )
    if not torch.isfinite(features).all():
        raise ValueError("Feature extraction produced non-finite values")

    return features.cpu().numpy()


# =========================
# Main Match Processing Function
# =========================

def process_match(match_name: str, model: nn.Module):
    """Reads metadata, batches images, extracts features, and saves results."""
    logger.info("=" * 50)
    logger.info(f"Processing match: {match_name}")
    logger.info("=" * 50)

    metadata_path = CROPS_ROOT / match_name / "crop_metadata.csv"
    output_dir = FEATURES_ROOT / match_name

    # Setup output structure
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "player_features.csv"

    if not metadata_path.exists():
        logger.error(f"Metadata not found: {metadata_path}. Skipping match.")
        return

    # 1. Read Metadata
    try:
        with open(metadata_path, "r", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            metadata = list(reader)
    except Exception as e:
        logger.error(f"Error reading metadata CSV for {match_name}: {e}. Skipping.")
        return

    if not metadata:
        logger.warning("[WARNING] No jersey crops found in metadata.")
        return

    feature_rows = []
    total_crops = len(metadata)
    start_count = 0

    # 2. Batch Feature Extraction Loop
    for start in range(0, total_crops, BATCH_SIZE):
        batch_metadata = metadata[start:start + BATCH_SIZE]

        valid_data_segment = [] # Stores the original row data (metadata)
        image_paths = []       # Stores the paths for this batch segment

        # Pre-validation and collection phase
        for i, row in enumerate(batch_metadata):
            image_path = Path(row.get("crop_path"))

            if not image_path.exists():
                logger.warning(f"[{match_name}] Image missing at index {start+i}: {image_path}")
                continue

            try:
                # Verify the file is a readable image without loading it fully yet
                with Image.open(str(image_path)) as image:
                    image.verify()
                valid_data_segment.append(row)
                image_paths.append(image_path)
            except (OSError, Image.UnidentifiedImageError) as error:
                logger.warning(f"[{match_name}] Invalid image file at index {start+i}: {error}")


        if not image_paths:
            # If the entire batch is invalid, continue to the next chunk
            continue

        # Extract features for the valid images in this batch
        features = extract_batch_features(model, image_paths)
        if len(features) != len(valid_data_segment):
            raise RuntimeError(
                "Feature rows no longer match their crop metadata; "
                f"{len(features)} vectors for {len(valid_data_segment)} crops"
            )

        # 3. Pairing and Structuring Results
        for row, feature_vector in zip(valid_data_segment, features):
            output_row = {
                "frame": row["frame"],
                "image": row["image"],
                "track_id": row["track_id"],
                "crop_path": row["crop_path"],
                "quality_weight": row.get("quality_weight", "1.0"),
                "pitch_line_status": row.get("pitch_line_status", "unknown"),
                "center_x": row.get("center_x", ""),
                "center_y": row.get("center_y", ""),
            }

            # Assigning feature dimensions (Feature_0 to Feature_511)
            for index in range(FEATURE_DIMENSION):
                output_row[f"feature_{index}"] = round(
                    float(feature_vector[index]), 6
                )

            feature_rows.append(output_row)

        current_count = min(start + BATCH_SIZE, total_crops)
        logger.info(f"[PROGRESS] Processed {current_count}/{total_crops} crops.")

    # 4. Save features to CSV
    if not feature_rows:
        logger.warning("[DONE] No valid feature vectors were generated for this match.")
        return

    fieldnames = [
        "frame", "image", "track_id", "crop_path",
        "quality_weight", "pitch_line_status", "center_x", "center_y",
    ] + [
        f"feature_{index}" for index in range(FEATURE_DIMENSION)
    ]

    try:
        with open(output_csv, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(feature_rows)

        logger.info(f"[SUCCESS] Extracted {len(feature_rows)} feature vectors.")
        logger.info(f"[SAVED] Results saved successfully to: {output_csv}")
    except Exception as e:
        logger.error(f"CRITICAL ERROR saving CSV for {match_name}: {e}")


# =========================
# Main Execution Block
# =========================

if __name__ == "__main__":
    try:
        if not CROPS_ROOT.exists():
            logger.critical(f"Crops directory not found: {CROPS_ROOT}. Please check path.")
            raise SystemExit(1)

        # 1. Load Model once for all matches
        model = load_model()

        # 2. Get and sort match names
        matches = sorted(
            [path.name for path in CROPS_ROOT.iterdir() if path.is_dir()],
            key=natural_key
        )

        if not matches:
            logger.critical("[ERROR] No match folders found in the crops directory.")
            raise SystemExit(1)

        # 3. Process each match sequentially
        for match_name in matches:
            process_match(match_name, model)

        logger.info("\n" + "=" * 50)
        logger.info("[FINISHED] Feature extraction pipeline completed successfully.")
        logger.info("=" * 50)

    except SystemExit:
        # Exit gracefully if paths are wrong or no matches found
        pass
    except Exception as e:
        logger.critical(f"\n[FATAL ERROR] An unexpected error occurred during the main execution: {e}")
