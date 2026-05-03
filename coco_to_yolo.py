import json
import shutil
from pathlib import Path
from tqdm import tqdm

COCO_ROOT = Path("dataset/instance_version")
YOLO_ROOT = Path("yolo_workspace")

TRAIN_IMG = COCO_ROOT / "train"
VAL_IMG = COCO_ROOT / "val"

TRAIN_JSON = COCO_ROOT / "instances_train_trashcan.json"
VAL_JSON = COCO_ROOT / "instances_val_trashcan.json"

TRASHCAN_CLASSES = [
    "rov",
    "plant",
    "animal_fish",
    "animal_starfish",
    "animal_shells",
    "animal_crab",
    "animal_eel",
    "animal_etc",
    "trash_clothing",
    "trash_pipe",
    "trash_bottle",
    "trash_bag",
    "trash_snack_wrapper",
    "trash_can",
    "trash_cup",
    "trash_container",
    "trash_unknown_instance",
    "trash_branch",
    "trash_wreckage",
    "trash_tarp",
    "trash_rope",
    "trash_net",
]

def convert(coco_json, img_dir, split):
    coco = json.loads(Path(coco_json).read_text())

    # Build category_id → YOLO index mapping
    cat_map = {
        c["id"]: TRASHCAN_CLASSES.index(c["name"])
        for c in coco["categories"]
        if c["name"] in TRASHCAN_CLASSES
    }

    images = {img["id"]: img for img in coco["images"]}
    anns = {}
    for a in coco["annotations"]:
        if a["category_id"] in cat_map:
            anns.setdefault(a["image_id"], []).append(a)

    for img_id, img in tqdm(images.items(), desc=split):
        src = img_dir / img["file_name"]
        if not src.exists():
            continue

        (YOLO_ROOT / f"images/{split}").mkdir(parents=True, exist_ok=True)
        (YOLO_ROOT / f"labels/{split}").mkdir(parents=True, exist_ok=True)

        shutil.copy(src, YOLO_ROOT / f"images/{split}" / img["file_name"])

        label_path = YOLO_ROOT / f"labels/{split}" / (Path(img["file_name"]).stem + ".txt")

        with open(label_path, "w") as f:
            for a in anns.get(img_id, []):
                cls = cat_map[a["category_id"]]
                for seg in a["segmentation"]:
                    pts = []
                    for i in range(0, len(seg), 2):
                        pts.append(f"{seg[i]/img['width']} {seg[i+1]/img['height']}")
                    f.write(str(cls) + " " + " ".join(pts) + "\n")

convert(TRAIN_JSON, TRAIN_IMG, "train")
convert(VAL_JSON, VAL_IMG, "val")

print("✅ TrashCan (22-class) conversion complete")