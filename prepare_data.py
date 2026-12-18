"""
Step 1 - Turn the CVAT export(s) into a YOLO dataset with a train/val split.

Export each CVAT task with:  Actions -> Export task dataset -> "CVAT for images 1.1"
("Save images" is NOT needed). Unzip each export and put the annotations.xml files into
the folder  cvat_export/  - rename them so they don't overwrite each other, e.g.
    cvat_export/glioma.xml   cvat_export/meningioma.xml   cvat_export/pituitary.xml
(An "Ultralytics YOLO Segmentation 1.0" export unzipped into cvat_export/ also works.)

The 30 original jpgs are in the folder  images/  (already included).
Run:  python prepare_data.py
Creates MRI/images/{train,val}, MRI/labels/{train,val} and data.yaml
Split: 8 train / 2 val per class  ->  24 train / 6 val
"""
import glob
import os
import random
import shutil
import xml.etree.ElementTree as ET

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
EXPORT = os.path.join(ROOT, "cvat_export")
OUT = os.path.join(ROOT, "MRI")
NAMES = ["glioma", "meningioma", "pituitary"]
N_VAL_PER_CLASS = 2
random.seed(42)

images = {os.path.splitext(os.path.basename(p))[0]: p
          for p in glob.glob(os.path.join(ROOT, "images", "*.jpg"))}

# ---------- read annotations -> {stem: [ (class_id, [(x,y),...] normalised), ... ]}
ann = {}
for xml_path in glob.glob(os.path.join(EXPORT, "**", "*.xml"), recursive=True):
    root = ET.parse(xml_path).getroot()
    for im in root.iter("image"):
        stem = os.path.splitext(os.path.basename(im.get("name")))[0]
        w, h = float(im.get("width")), float(im.get("height"))
        for poly in im.iter("polygon"):
            pts = [tuple(map(float, xy.split(","))) for xy in poly.get("points").split(";")]
            ann.setdefault(stem, []).append(
                (NAMES.index(poly.get("label")), [(x / w, y / h) for x, y in pts]))
        if im.find("mask") is not None:
            print(f"WARNING: {stem} has a MASK shape - turn on 'Convert masks to polygons' and redo it")

yolo_dir = os.path.join(EXPORT, "labels")            # optional: Ultralytics YOLO export
if os.path.isdir(yolo_dir):
    with open(os.path.join(EXPORT, "data.yaml")) as f:
        n = yaml.safe_load(f)["names"]
    n = [n[k] for k in sorted(n)] if isinstance(n, dict) else list(n)
    for lab in glob.glob(os.path.join(yolo_dir, "**", "*.txt"), recursive=True):
        stem = os.path.splitext(os.path.basename(lab))[0]
        for line in open(lab).read().splitlines():
            v = line.split()
            if v:
                xy = list(map(float, v[1:]))
                ann.setdefault(stem, []).append(
                    (NAMES.index(n[int(v[0])]), list(zip(xy[0::2], xy[1::2]))))

if not ann:
    raise SystemExit("No annotations found in cvat_export/ - see the instructions at the top of this file")

# ---------- split per class and write YOLO files
by_class = {n: [] for n in NAMES}
for stem, objs in ann.items():
    if stem not in images:
        print(f"WARNING: no image file for {stem} - skipped")
        continue
    by_class[NAMES[objs[0][0]]].append(stem)

if os.path.exists(OUT):
    shutil.rmtree(OUT)
for split in ("train", "val"):
    os.makedirs(os.path.join(OUT, "images", split))
    os.makedirs(os.path.join(OUT, "labels", split))

print(f"{'class':12s}{'train':>7s}{'val':>6s}")
for cls, stems in by_class.items():
    stems.sort()
    random.shuffle(stems)
    for i, s in enumerate(stems):
        split = "val" if i < N_VAL_PER_CLASS else "train"
        shutil.copy(images[s], os.path.join(OUT, "images", split))
        with open(os.path.join(OUT, "labels", split, s + ".txt"), "w") as f:
            for c, pts in ann[s]:
                f.write(f"{c} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in pts) + "\n")
    print(f"{cls:12s}{max(0, len(stems) - N_VAL_PER_CLASS):7d}{min(len(stems), N_VAL_PER_CLASS):6d}")

with open(os.path.join(ROOT, "data.yaml"), "w") as f:
    yaml.safe_dump({"path": OUT, "train": "images/train", "val": "images/val",
                    "nc": len(NAMES), "names": NAMES}, f, sort_keys=False)
print("\nWrote data.yaml - next: python train.py")
