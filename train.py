# ---- imports you likely already have ----
import os, time
import logging
import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms.functional as F
from dataset import TBX11KDataset, ComposeDet, ToTensorDet, RandomHorizontalFlipDet
from utils import (detection_collate, train_one_epoch, evaluate_simple, compute_froc, 
                   report_operating_points, gather_predictions, compute_auc_froc)

images_root = "./archive/TBX11K/imgs/"
train_csv_path = "./archive/TBX11K/lists/TBX11K_train.txt"
val_csv_path   = "./archive/TBX11K/lists/all_val.txt"
test_csv_path  = "./archive/TBX11K/lists/all_test.txt"
train_annotations_path = "./archive/TBX11K/annotations/json/all_train.json"
val_annotations_path   = "./archive/TBX11K/annotations/json/all_val.json"
test_annotations_path  = "./archive/TBX11K/annotations/json/all_test.json"

# ========= 3) Datasets & Loaders =========
# (uses your existing TBX11KDataset class above)

# Optional: remap non-contiguous category ids to [1..K]
def coco_num_classes(coco):
    cat_ids = sorted(coco.getCatIds())
    # torchvision heads expect background + contiguous foreground classes
    # If your ids are already 1..K, this is just len(cat_ids)+1
    return len(cat_ids) + 1

train_tfms = ComposeDet([ToTensorDet(), RandomHorizontalFlipDet(0.5)])
eval_tfms  = ComposeDet([ToTensorDet()])

train_set = TBX11KDataset(images_root, train_annotations_path, transforms=train_tfms, keep_empty=True)
val_set   = TBX11KDataset(images_root, val_annotations_path,   transforms=eval_tfms,  keep_empty=True)

train_loader = DataLoader(train_set, batch_size=4, shuffle=True,  num_workers=4, collate_fn=detection_collate, pin_memory=True)
val_loader   = DataLoader(val_set,   batch_size=4, shuffle=False, num_workers=4, collate_fn=detection_collate, pin_memory=True)

print("Train images:", len(train_set), " Val images:", len(val_set))
print("Sample batch shapes:", next(iter(train_loader))[0][0].shape)

# ========= 4) Model =========
num_classes = coco_num_classes(train_set.coco)   # background + your categories
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# --- logging: write key metrics to `training.log` and also output to console
log_file = "training.log"
logger = logging.getLogger("tbx_train")
logger.setLevel(logging.INFO)
if not logger.handlers:
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(ch)

    # File handler (append)
    fh = logging.FileHandler(log_file, mode="a")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(fh)

# ========= 5) Optimizer / Scheduler =========
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.1)
scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())

# ========= 7) Run training =========
num_epochs = 12
best_ckpt = "frcnn_tbx11k_best.pth"

best_val = float("inf")
for epoch in range(1, num_epochs + 1):
    train_loss = train_one_epoch(model, train_loader, optimizer, scaler, epoch, device)
    lr_scheduler.step()

    # quick sanity eval (replace with COCO mAP if needed)
    _ = evaluate_simple(model, val_loader, device)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    all_gt_boxes, all_gt_labels, all_pred_boxes, all_pred_scores, all_pred_labels = \
        gather_predictions(model, val_loader, device, use_labels=True)

    thr, fppi, sens = compute_froc(
        all_gt_boxes, all_gt_labels,
        all_pred_boxes, all_pred_scores, all_pred_labels,
        iou_thresh=0.5,        # choose 0.3–0.5 depending on lesion eval protocol
        match_labels=True      # False if you only care “lesion vs not”
    )

    ops = report_operating_points(fppi, sens, points=(0.5, 1.0, 2.0, 4.0, 8.0))
    auc_froc = compute_auc_froc(fppi, sens, fppi_max=8.0)
    # Log to file and console
    logger.info(f"AUC-FROC: {auc_froc:.4f}")
    logger.info("Sensitivity at FPPI {0.5,1,2,4,8}: %s", ops)



    # save best by train loss (or plug real metric)
    if train_loss < best_val:
        best_val = train_loss
        torch.save({"epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict()}, best_ckpt)
        logger.info(f"Saved checkpoint: {best_ckpt} (epoch {epoch})")
