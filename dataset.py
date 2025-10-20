import os, json, math
from typing import Dict, List, Tuple, Optional, Set
from PIL import Image
from matplotlib import image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
from utils import _clip_box_to_size, _xywh_to_xyxy
from pycocotools.coco import COCO
import matplotlib.pyplot as plot
from matplotlib.patches import Rectangle



class TBX11KDataset(Dataset):
    """
    Returns (image, target) where:
      - image: FloatTensor CxHxW in [0,1]
      - target: {
          boxes: FloatTensor [N,4] (xyxy),
          labels: IntTensor [N],
          image_id: IntTensor [1],
          area: FloatTensor [N],
          iscrowd: UInt8Tensor [N],
          orig_size: IntTensor [2] (H,W),
          file_name: str (optional)
        }
    """
    def __init__(self, images_root_path: str, annotations_path: str,
                 transforms: Optional[callable] = None, keep_empty: bool = True):
        self.images_path = images_root_path
        self.coco = COCO(annotations_path)
        img_ids = sorted(self.coco.getImgIds())
        self.image_ids = img_ids if keep_empty else [i for i in img_ids if len(self.coco.getAnnIds(imgIds=i)) > 0]
        self.transforms = transforms

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = self.image_ids[index]
        img_info = self.coco.loadImgs(image_id)[0]
        image_path = os.path.join(self.images_path, img_info["file_name"])
        img = Image.open(image_path).convert("RGB")
        W, H = img.size

        ann_ids = self.coco.getAnnIds(imgIds=image_id, iscrowd=None)
        anns = self.coco.loadAnns(ann_ids)

        boxes, labels, area, iscrowd = [], [], [], []
        for ann in anns:
            xywh = _clip_box_to_size(ann["bbox"], W, H)  # COCO -> clipped
            if xywh[2] <= 0 or xywh[3] <= 0:
                continue
            xyxy = _xywh_to_xyxy(xywh)                        # torchvision expects xyxy
            boxes.append(xyxy)
            labels.append(int(ann["category_id"]))
            area.append(float(xywh[2] * xywh[3]))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        boxes_t   = torch.tensor(boxes,  dtype=torch.float32) if boxes   else torch.zeros((0,4), dtype=torch.float32)
        labels_t  = torch.tensor(labels, dtype=torch.int64)   if labels  else torch.zeros((0,), dtype=torch.int64)
        area_t    = torch.tensor(area,   dtype=torch.float32) if area    else torch.zeros((0,), dtype=torch.float32)
        iscrowd_t = torch.tensor(iscrowd,dtype=torch.uint8)   if iscrowd else torch.zeros((0,), dtype=torch.uint8)

        target: Dict[str, torch.Tensor] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": area_t,
            "iscrowd": iscrowd_t,
            "orig_size": torch.tensor([H, W], dtype=torch.int64),
            "file_name": img_info["file_name"],
        }

        if self.transforms is not None:
            # Prefer transforms that accept (img, target) -> (img, target)
            try:
                img, target = self.transforms(img, target)
            except TypeError:
                img = self.transforms(img)

        if not isinstance(img, torch.Tensor):
            img = F.to_tensor(img)

        return img, target

class ComposeDet:
    def __init__(self, tfms): self.tfms = tfms
    def __call__(self, img, target): 
        for t in self.tfms: img, target = t(img, target)
        return img, target

class ToTensorDet:
    def __call__(self, img, target):
        return F.to_tensor(img), target

class RandomHorizontalFlipDet:
    def __init__(self, p=0.5): self.p = p
    def __call__(self, img, target):
        if torch.rand(1).item() < self.p:
            # img is Tensor [C,H,W]
            img = torch.flip(img, dims=[2])  # horizontal flip (W dimension)
            boxes = target["boxes"]
            if boxes.numel() > 0:
                H, W = target["orig_size"].tolist()
                x1, y1, x2, y2 = boxes.unbind(-1)
                nx1 = W - x2
                nx2 = W - x1
                target["boxes"] = torch.stack([nx1, y1, nx2, y2], dim=-1)
        return img, target