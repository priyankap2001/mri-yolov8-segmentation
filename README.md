# YOLOv8n-seg brain MRI segmentation (CVAT + PyCharm)

## 1. CVAT
1. Create a project with 3 labels: `glioma`, `meningioma`, `pituitary`. Create a task and upload the 30 images.
2. For each image: open **AI Tools → Interactors → Segment Anything 3**. Turn **OFF** "Use text prompt" and turn **ON** "Convert masks to polygons".
   Pick the label that matches the file name, click **Add visual prompts**, draw the box, press **N**, then press **F** for the next image.
3. Export each task: **Actions → Export task dataset → "CVAT for images 1.1"** ("Save images" not needed).
4. Put each `annotations.xml` into `cvat_export/`, renamed so they don't overwrite each other: `glioma.xml`, `meningioma.xml`, `pituitary.xml`.

## 2. PyCharm
1. Open this folder and create a virtualenv. In the Terminal, run `pip install -r requirements.txt`.
2. Run the scripts in this order:
   - `python prepare_data.py`: splits the data 24 train / 6 val and writes `data.yaml`.
   - `python train.py`: trains for 50 epochs on the CPU (about 10–20 min). Downloads `yolov8n-seg.pt` the first time.
   - `python test.py`: prints mask precision, recall, mAP50 and mAP50-95, and saves the predicted masks.
3. The report figures are created automatically in `runs/segment/train/`:
   `results.png` (loss curves), `MaskPR_curve.png`, `MaskF1_curve.png`, `confusion_matrix.png`, `val_batch0_pred.jpg`.
   Predictions are saved in `runs/segment/predict/`.

Dataset source: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
