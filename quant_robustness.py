"""
Does quantization change how robust an object detector is?

Compares a fine-tuned YOLOv9 detector at full precision (FP32) against AIMET-simulated
INT8 and INT4-weight versions (including AIMET's Hexagon NPU / HTP v75 quantization rules), on clean images, natural corruptions,
object removal by inpainting, and adversarial (PGD) "vanishing" attacks.

Usage:
    python quant_robustness.py --weights runs/sq_v9t/weights/best.pt --data data --out results
"""
import argparse, json, os, random, time, warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, os.cpu_count() or 1))

IMG = 416
CONF = 0.25
NMS_IOU = 0.7


# ----------------------------------------------------------------------------- data
def letterbox(img, size=IMG):
    """Resize keeping aspect ratio, pad to a square (Ultralytics-style, pad value 114)."""
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def load_split(root, split):
    """Return list of (letterboxed BGR image, gt array [n,5] = cls,x1,y1,x2,y2 in letterboxed px, name)."""
    items = []
    for p in sorted((Path(root) / split / "images").glob("*")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        lb, r, left, top = letterbox(img)
        gt = []
        lab = Path(root) / split / "labels" / (p.stem + ".txt")
        if lab.exists():
            for line in lab.read_text().split("\n"):
                v = line.split()
                if len(v) != 5:
                    continue
                c, xc, yc, bw, bh = int(v[0]), *map(float, v[1:])
                x1, y1 = (xc - bw / 2) * w * r + left, (yc - bh / 2) * h * r + top
                x2, y2 = (xc + bw / 2) * w * r + left, (yc + bh / 2) * h * r + top
                gt.append([c, x1, y1, x2, y2])
        items.append((lb, np.array(gt, np.float32).reshape(-1, 5), p.name))
    return items


def to_tensor(imgs):
    """List of BGR uint8 images -> float tensor [B,3,H,W] in RGB, 0..1."""
    arr = np.stack([im[:, :, ::-1] for im in imgs]).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def to_images(t):
    arr = (t.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255.0).round().astype(np.uint8)
    return [a[:, :, ::-1].copy() for a in arr]


# ----------------------------------------------------------------------------- perturbations
def gaussian_noise(img, sigma=0.08, seed=0):
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32) / 255.0 + rng.normal(0, sigma, img.shape)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def blur(img, k=7):
    return cv2.GaussianBlur(img, (k, k), 0)


def jpeg(img, q=15):
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def low_light(img, gain=0.35):
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def remove_objects(img, gt, pad=0.10):
    """Erase every ground-truth object with OpenCV inpainting (Telea) over its padded box."""
    mask = np.zeros(img.shape[:2], np.uint8)
    for _, x1, y1, x2, y2 in gt:
        dw, dh = (x2 - x1) * pad, (y2 - y1) * pad
        cv2.rectangle(mask, (int(x1 - dw), int(y1 - dh)), (int(x2 + dw), int(y2 + dh)), 255, -1)
    return cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)


# ----------------------------------------------------------------------------- model + inference
def load_detector(weights):
    from ultralytics import YOLO
    y = YOLO(weights)
    net = y.model.float().eval()
    for m in net.modules():
        if hasattr(m, "export"):
            m.export = True  # Detect head returns one tensor [B, 4+nc, anchors]
    for p in net.parameters():
        p.requires_grad_(False)
    return net, y.names


def raw_forward(net, x):
    out = net(x)
    return out[0] if isinstance(out, (list, tuple)) else out


def postprocess(pred, conf=CONF):
    """pred [B, 4+nc, N] (xywh px, class probs) -> list of [k,6] = x1,y1,x2,y2,score,cls."""
    res = []
    for p in pred:
        p = p.T
        box, cls_p = p[:, :4], p[:, 4:]
        score, cls = cls_p.max(1)
        keep = score > conf
        box, score, cls = box[keep], score[keep], cls[keep]
        xyxy = torch.cat([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1)
        k = torchvision.ops.batched_nms(xyxy, score, cls, NMS_IOU)[:300]
        res.append(torch.cat([xyxy[k], score[k, None], cls[k, None].float()], 1).numpy())
    return res


@torch.no_grad()
def predict(net, imgs, bs=8):
    dets = []
    for i in range(0, len(imgs), bs):
        dets += postprocess(raw_forward(net, to_tensor(imgs[i:i + bs])))
    return dets


# ----------------------------------------------------------------------------- metrics
def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def ap50(all_dets, all_gts, nc):
    """Mean over classes of all-point-interpolated AP at IoU 0.5."""
    aps = []
    for c in range(nc):
        recs, npos = [], 0
        for d, g in zip(all_dets, all_gts):
            gc = g[g[:, 0] == c, 1:]
            npos += len(gc)
            dc = d[d[:, 5] == c]
            used = np.zeros(len(gc), bool)
            for row in dc[np.argsort(-dc[:, 4])]:
                tp = 0
                if len(gc):
                    ov = iou(row[None, :4], gc)[0]
                    j = int(ov.argmax())
                    if ov[j] >= 0.5 and not used[j]:
                        used[j], tp = True, 1
                recs.append((row[4], tp))
        if npos == 0:
            continue
        recs.sort(key=lambda t: -t[0])
        tp = np.cumsum([t for _, t in recs]) if recs else np.zeros(0)
        fp = np.cumsum([1 - t for _, t in recs]) if recs else np.zeros(0)
        rec = tp / npos if len(tp) else np.zeros(0)
        prec = tp / np.maximum(tp + fp, 1e-9) if len(tp) else np.zeros(0)
        mrec = np.concatenate([[0], rec, [1]])
        mpre = np.concatenate([[1], prec, [0]])
        mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        aps.append(float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])))
    return float(np.mean(aps)) if aps else 0.0


def detection_metrics(all_dets, all_gts, nc):
    """Recall/precision at IoU 0.5 (class-aware), mean confidence on hits, mAP50."""
    tp = fp = npos = 0
    hit_conf = []
    for d, g in zip(all_dets, all_gts):
        npos += len(g)
        used = np.zeros(len(g), bool)
        for row in d[np.argsort(-d[:, 4])] if len(d) else []:
            same = np.where(g[:, 0] == row[5])[0] if len(g) else np.array([], int)
            if len(same):
                ov = iou(row[None, :4], g[same, 1:])[0]
                j = int(ov.argmax())
                if ov[j] >= 0.5 and not used[same[j]]:
                    used[same[j]] = True
                    tp += 1
                    hit_conf.append(row[4])
                    continue
            fp += 1
    return {
        "recall": tp / max(npos, 1),
        "precision": tp / max(tp + fp, 1),
        "mean_conf_on_hits": float(np.mean(hit_conf)) if hit_conf else 0.0,
        "mAP50": ap50(all_dets, all_gts, nc),
    }


def removal_metrics(dets_removed, gts):
    """After erasing objects: how often does the detector still 'see' them (residual), or anything at all."""
    residual = n = empty = 0
    for d, g in zip(dets_removed, gts):
        n += len(g)
        if len(d) == 0:
            empty += 1
        if len(d) and len(g):
            residual += int((iou(g[:, 1:], d[:, :4]).max(1) >= 0.3).sum())
    return {"residual_detection_rate": residual / max(n, 1), "fully_erased_image_rate": empty / max(len(gts), 1)}


# ----------------------------------------------------------------------------- quantization (AIMET)
def quantize(net, calib_imgs, param_bw, act_bw=8, config=None):
    import copy
    from aimet_torch.quantsim import QuantizationSimModel
    from aimet_torch.common.defs import QuantScheme
    import aimet_ultra  # noqa: F401  registers Ultralytics Concat with AIMET

    dummy = torch.rand(1, 3, IMG, IMG)
    sim = QuantizationSimModel(copy.deepcopy(net), dummy_input=dummy,
                               quant_scheme=QuantScheme.post_training_tf_enhanced,
                               default_param_bw=param_bw, default_output_bw=act_bw,
                               config_file=config)
    calib = to_tensor(calib_imgs)

    def run(m):
        with torch.no_grad():
            for i in range(0, len(calib), 8):
                m(calib[i:i + 8])

    sim.compute_encodings(run)
    for p in sim.model.parameters():
        p.requires_grad_(False)
    return sim.model


# ----------------------------------------------------------------------------- adversarial attack
def pgd_vanish(net, imgs, eps, steps=10, bs=8):
    """L-inf PGD that pushes down the highest class scores (makes objects 'vanish')."""
    alpha = eps / 4
    out = []
    for i in range(0, len(imgs), bs):
        x0 = to_tensor(imgs[i:i + bs])
        x = x0.clone()
        for _ in range(steps):
            x.requires_grad_(True)
            pred = raw_forward(net, x)
            scores = pred[:, 4:, :].amax(1)                     # [B, anchors]
            loss = scores.topk(50, dim=1).values.mean()         # top-50 most confident anchors
            g, = torch.autograd.grad(loss, x)
            with torch.no_grad():
                x = x - alpha * g.sign()
                x = torch.min(torch.max(x, x0 - eps), x0 + eps).clamp(0, 1)
        out += to_images(x.detach())
    return out


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--calib", type=int, default=64)
    ap.add_argument("--pgd_steps", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N test images")
    args = ap.parse_args()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    test = load_split(args.data, "test")
    if args.limit:
        test = test[:args.limit]
    imgs = [t[0] for t in test]; gts = [t[1] for t in test]
    train_items = load_split(args.data, "train")
    calib = [train_items[i][0] for i in np.random.RandomState(0).choice(len(train_items), args.calib, replace=False)]

    fp32, names = load_detector(args.weights)
    nc = len(names)
    import aimet_torch
    htp = str(Path(aimet_torch.__file__).parent / "common" / "quantsim_config" / "htp_quantsim_config_v75.json")
    models = {
        "FP32": fp32,
        "INT8 (HTP v75)": quantize(fp32, calib, 8, config=htp),          # Hexagon NPU v75 rules
        "INT4 weights (HTP v75)": quantize(fp32, calib, 4, config=htp),    # 4-bit weights, 8-bit activations
    }
    print(f"loaded {len(imgs)} test images, {sum(len(g) for g in gts)} objects; models ready in {time.time()-t0:.0f}s")

    conditions = {
        "clean": imgs,
        "gaussian noise (sigma 0.08)": [gaussian_noise(im, 0.08, i) for i, im in enumerate(imgs)],
        "blur (7x7)": [blur(im) for im in imgs],
        "JPEG (quality 15)": [jpeg(im) for im in imgs],
        "low light (35%)": [low_light(im) for im in imgs],
    }
    rows = []
    for cname, cimgs in conditions.items():
        for mname, m in models.items():
            r = {"condition": cname, "model": mname, **detection_metrics(predict(m, cimgs), gts, nc)}
            rows.append(r); print(r)

    removed = [remove_objects(im, g) for im, g in zip(imgs, gts)]
    removal = []
    for mname, m in models.items():
        r = {"model": mname, **removal_metrics(predict(m, removed), gts)}
        removal.append(r); print(r)

    adv = []
    for eps255 in (1, 2, 4):
        eps = eps255 / 255
        for src in ("FP32", "INT8 (HTP v75)"):
            adv_imgs = pgd_vanish(models[src], imgs, eps, args.pgd_steps)
            for mname, m in models.items():
                r = {"epsilon": f"{eps255}/255", "attack_crafted_on": src, "evaluated_on": mname,
                     "white_box": mname == src, **detection_metrics(predict(m, adv_imgs), gts, nc)}
                adv.append(r); print(r)
            if eps255 == 2 and src == "FP32":
                for k in range(3):
                    cv2.imwrite(str(out / f"example_pgd2_{k}.jpg"), np.hstack([imgs[k], adv_imgs[k]]))

    for k in range(3):
        cv2.imwrite(str(out / f"example_removal_{k}.jpg"), np.hstack([imgs[k], removed[k]]))
    meta = {"weights": args.weights, "test_images": len(imgs), "test_objects": int(sum(len(g) for g in gts)),
            "classes": names, "img_size": IMG, "conf": CONF, "nms_iou": NMS_IOU,
            "calibration_images": args.calib, "pgd_steps": args.pgd_steps, "runtime_s": round(time.time() - t0)}
    json.dump({"meta": meta, "corruptions": rows, "object_removal": removal, "adversarial": adv},
              open(out / "results.json", "w"), indent=2, default=float)
    print("done", meta)


if __name__ == "__main__":
    main()
