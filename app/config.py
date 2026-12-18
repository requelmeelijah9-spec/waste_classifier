"""Configuration for waste categories, recycling guidance, and model settings."""

from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = BASE_DIR / "weights"
CUSTOM_WEIGHTS_PATH = WEIGHTS_DIR / "best.pt"
DEFAULT_WEIGHTS = "yolov8n.pt"

WASTE_CLASSES: List[str] = [
    "Biodegradable",
    "Paper",
    "Plastic",
    "Cardboard",
    "Metal",
    "Glass",
]

# Category metadata aligned with Section 4.1 of the project proposal
CATEGORY_INFO: Dict[str, Dict[str, object]] = {
    "Biodegradable": {
        "examples": "Food scraps, fruit peels, vegetable waste, leaves, organic matter",
        "handling": "Composting or dedicated organic waste bin",
        "bin_type": "Organic / Compost Bin",
        "color_hex": "#22c55e",
        "color_bgr": (94, 197, 34),
        "recyclable": False,
        "compostable": True,
    },
    "Paper": {
        "examples": "Office paper, newspapers, magazines, notebooks, clean paper bags",
        "handling": "Clean, dry paper recycling stream",
        "bin_type": "Paper Recycling Bin",
        "color_hex": "#3b82f6",
        "color_bgr": (246, 130, 59),
        "recyclable": True,
        "compostable": False,
    },
    "Plastic": {
        "examples": "PET bottles, clean food containers, wrappers, plastic cups, jugs",
        "handling": "Plastic recycling bin (rinsed of food residues)",
        "bin_type": "Plastic Recycling Bin",
        "color_hex": "#f59e0b",
        "color_bgr": (11, 158, 245),
        "recyclable": True,
        "compostable": False,
    },
    "Cardboard": {
        "examples": "Shipping boxes, cartons, corrugated packaging, egg trays",
        "handling": "Flattened, clean, dry cardboard recycling stream",
        "bin_type": "Cardboard Recycling Bin",
        "color_hex": "#a855f7",
        "color_bgr": (247, 85, 168),
        "recyclable": True,
        "compostable": False,
    },
    "Metal": {
        "examples": "Aluminum beverage cans, tin food cans, clean foil, bottle caps",
        "handling": "Scrap metal recycling bin",
        "bin_type": "Metal Recycling Bin",
        "color_hex": "#64748b",
        "color_bgr": (139, 116, 100),
        "recyclable": True,
        "compostable": False,
    },
    "Glass": {
        "examples": "Clear/tinted bottles, jars, intact glass containers",
        "handling": "Designated glass recycling bin (sorted per local safety guidelines)",
        "bin_type": "Glass Recycling Bin",
        "color_hex": "#06b6d4",
        "color_bgr": (212, 182, 6),
        "recyclable": True,
        "compostable": False,
    },
}

# Fallback mapping when running out-of-the-box with COCO-pretrained yolov8n.pt
# before custom 6-class weights (weights/best.pt) are trained.
COCO_TO_WASTE_MAP: Dict[str, str] = {
    "banana": "Biodegradable",
    "apple": "Biodegradable",
    "orange": "Biodegradable",
    "broccoli": "Biodegradable",
    "carrot": "Biodegradable",
    "sandwich": "Biodegradable",
    "hot dog": "Biodegradable",
    "pizza": "Biodegradable",
    "donut": "Biodegradable",
    "cake": "Biodegradable",
    "potted plant": "Biodegradable",
    "book": "Paper",
    "bottle": "Plastic",
    "cup": "Plastic",
    "toothbrush": "Plastic",
    "wine glass": "Glass",
    "vase": "Glass",
    "fork": "Metal",
    "knife": "Metal",
    "spoon": "Metal",
    "scissors": "Metal",
}

DEFAULT_CONF_THRESHOLD = 0.35
DEFAULT_IOU_THRESHOLD = 0.45
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # 100 MB
ALLOWED_IMAGE_TYPES: Tuple[str, ...] = ("image/jpeg", "image/png", "image/webp", "image/bmp")
ALLOWED_VIDEO_TYPES: Tuple[str, ...] = (
    "video/mp4",
    "video/avi",
    "video/x-msvideo",
    "video/quicktime",
    "video/webm",
)
