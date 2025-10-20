# utils.py
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
# ========= Box utilities =========
def _clip_box_to_size(box, W, H):
    x, y, bw, bh = box
    x2, y2 = x + bw, y + bh
    x  = max(0.0, min(float(x),  W))
    y  = max(0.0, min(float(y),  H))
    x2 = max(0.0, min(float(x2), W))
    y2 = max(0.0, min(float(y2), H))
    bw = max(0.0, x2 - x)
    bh = max(0.0, y2 - y)
    return [x, y, bw, bh]

def _xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]

# ========= Collate (detection) =========
def detection_collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)

# ========= One training epoch (with correct autocast API) =========
def train_one_epoch(model, loader, optimizer, scaler, epoch, device):
    model.train()
    running = 0.0
    t0 = time.time()
    for step, (images, targets) in enumerate(loader, 1):
        images = [im.to(device) for im in images]
        targets = [{k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in t.items()} for t in targets]

        optimizer.zero_grad(set_to_none=True)
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        with torch.amp.autocast(device_type=device_type):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running += loss.item()
        if step % 50 == 0:
            print(f"[epoch {epoch} step {step}/{len(loader)}] loss={loss.item():.4f}")

    epoch_loss = running / max(1, len(loader))
    dt = time.time() - t0
    print(f"Epoch {epoch} done | loss={epoch_loss:.4f} | {dt:.1f}s")
    return epoch_loss

# ========= Simple eval stub (counts only) =========
@torch.no_grad()
def evaluate_simple(model, loader, device):
    model.eval()
    n_imgs, n_preds, n_gts = 0, 0, 0
    for images, targets in loader:
        images = [im.to(device) for im in images]
        outputs = model(images)
        n_imgs += len(images)
        n_preds += sum(len(o["boxes"]) for o in outputs)
        n_gts   += sum(len(t["boxes"]) for t in targets)
    print(f"[eval] images={n_imgs} total_preds={n_preds} total_gts={n_gts}")
    return {"images": n_imgs, "preds": n_preds, "gts": n_gts}

# ========= IoU (xyxy) =========
def _box_iou_xyxy(a, b):
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.size(0), b.size(0)))
    tl = torch.max(a[:, None, :2], b[None, :, :2])
    br = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (br - tl).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    union = area_a[:, None] + area_b[None, :] - inter
    iou = torch.where(union > 0, inter / union, torch.zeros_like(inter))
    return iou

# ========= Greedy 1-1 matching (per image) =========
def _match_preds_to_gts(pred_boxes, pred_scores, pred_labels,
                        gt_boxes, gt_labels,
                        iou_thresh=0.5, match_labels=True):
    """
    Returns:
      tp_mask: BoolTensor [N_pred] – which predictions are true positives
      matched_gt: BoolTensor [N_gt] – which GT boxes were matched
    """
    device = pred_boxes.device
    n_pred = pred_boxes.size(0)
    n_gt   = gt_boxes.size(0)

    tp = torch.zeros(n_pred, dtype=torch.bool, device=device)
    matched_gt = torch.zeros(n_gt, dtype=torch.bool, device=device)

    if n_pred == 0 or n_gt == 0:
        return tp, matched_gt

    # sort preds by score (stays on same device)
    order = torch.argsort(pred_scores, descending=True)
    pb = pred_boxes[order]
    pl = pred_labels[order] if pred_labels is not None else None

    iou = _box_iou_xyxy(pb, gt_boxes)  # same-device because _box_iou_xyxy uses a.new_zeros

    for i in range(n_pred):
        cand = (iou[i] >= iou_thresh)
        if match_labels and (pl is not None) and (gt_labels is not None):
            cand &= (pl[i] == gt_labels)
        idxs = cand.nonzero(as_tuple=False).flatten()
        if idxs.numel() == 0:
            continue
        ious = iou[i, idxs]
        for j in torch.argsort(ious, descending=True):
            g = idxs[j]
            if not matched_gt[g]:
                matched_gt[g] = True
                tp[i] = True
                break

    # unsort tp back to original pred order
    inv = torch.empty_like(order)
    inv[order] = torch.arange(n_pred, device=device)
    return tp[inv], matched_gt


# ========= Gather predictions from a loader =========
@torch.no_grad()
def gather_predictions(model, loader, device, use_labels=True):
    model.eval()
    all_gt_boxes, all_gt_labels = [], []
    all_pred_boxes, all_pred_scores, all_pred_labels = [], [], []
    for images, targets in loader:
        images = [im.to(device) for im in images]
        outputs = model(images)
        for out, tgt in zip(outputs, targets):
            # GT
            all_gt_boxes.append(tgt["boxes"].to(device).float())
            all_gt_labels.append(tgt["labels"].to(device).long() if use_labels and ("labels" in tgt) else None)
            # PRED
            all_pred_boxes.append(out["boxes"].to(device).float())
            all_pred_scores.append(out["scores"].to(device).float())
            all_pred_labels.append(out["labels"].to(device).long() if use_labels and ("labels" in out) else None)
    return all_gt_boxes, all_gt_labels, all_pred_boxes, all_pred_scores, all_pred_labels

# ========= Compute FROC (FPPI vs Sensitivity) =========
def compute_froc(all_gt_boxes, all_gt_labels, all_pred_boxes, all_pred_scores, all_pred_labels,
                 iou_thresh=0.5, match_labels=True, max_points=400):
    n_imgs = len(all_gt_boxes)
    total_gts = int(sum(b.size(0) for b in all_gt_boxes))
    # collect thresholds
    if not any(s.numel() > 0 for s in all_pred_scores):
        return np.array([1.0]), np.array([0.0]), np.array([0.0])
    all_scores = torch.cat([s for s in all_pred_scores if s.numel() > 0], dim=0)
    uniq = torch.unique(all_scores)
    if uniq.numel() > max_points:
        thr_sorted = torch.sort(uniq).values
        idx = torch.linspace(0, thr_sorted.numel()-1, steps=max_points).round().long().unique()
        thresholds = thr_sorted[idx]
    else:
        thresholds = uniq
    thresholds, _ = torch.sort(thresholds, descending=True)

    fppis, sens = [], []
    for thr in thresholds:
        TP = 0
        FP = 0
        for gtb, gtl, pb, ps, pl in zip(all_gt_boxes, all_gt_labels, all_pred_boxes, all_pred_scores, all_pred_labels):
            mask = ps >= thr
            pb = pb[mask]
            ps = ps[mask]
            pl = pl[mask] if (pl is not None) and (mask.numel() > 0) else pl
            if pb.numel() == 0:
                continue
            tp_mask, _ = _match_preds_to_gts(pb, ps, pl, gtb, gtl, iou_thresh=iou_thresh, match_labels=match_labels)
            TP += int(tp_mask.sum().item())
            FP += int((~tp_mask).sum().item())
        sensitivity = (TP / total_gts) if total_gts > 0 else 0.0
        fppi = FP / n_imgs
        fppis.append(fppi)
        sens.append(sensitivity)
    return thresholds.cpu().numpy(), np.array(fppis), np.array(sens)



def compute_auc_froc(fppi, sens, fppi_max=8.0):
    """
    Computes normalized Area Under the FROC Curve up to fppi_max.
    Args:
        fppi: np.array of FPPI values (x-axis)
        sens: np.array of sensitivity values (y-axis)
        fppi_max: maximum FPPI to integrate up to
    Returns:
        auc_froc (float)
    """
    # Clip the curve at fppi_max
    mask = fppi <= fppi_max
    if not mask.any():
        return 0.0

    fppi_clipped = np.concatenate(([0.0], fppi[mask]))
    sens_clipped = np.concatenate(([0.0], sens[mask]))

    # Ensure sorted by FPPI ascending
    order = np.argsort(fppi_clipped)
    fppi_sorted = fppi_clipped[order]
    sens_sorted = sens_clipped[order]

    # Integrate using trapezoidal rule
    area = np.trapz(sens_sorted, fppi_sorted)

    # Normalize to [0,1] by dividing by fppi_max
    auc_norm = area / fppi_max
    return auc_norm


# ========= Report common FPPI operating points =========
def report_operating_points(fppi, sens, points=(0.5, 1.0, 2.0, 4.0, 8.0)):
    out = {}
    for p in points:
        mask = fppi <= p
        out[p] = float(sens[mask].max()) if mask.any() else 0.0
    return out

# ========= Plot FROC =========
def plot_froc(fppi, sens, title="FROC (IoU=0.5)"):
    plt.figure(figsize=(6,5))
    order = np.argsort(fppi)
    plt.plot(fppi[order], sens[order], marker='o', linewidth=2)
    plt.xlabel("False Positives per Image (FPPI)")
    plt.ylabel("Sensitivity (Recall)")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()
  