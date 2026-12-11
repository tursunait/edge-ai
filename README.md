# Does Quantization Change How Robust an Edge Detector Is?

**Robustness of a YOLOv9 object detector before and after AIMET quantization for Qualcomm's Hexagon NPU**

Edge AI runs quantized models. This experiment asks a security question about that step: *when a detector is compressed to INT8 or INT4 for an edge NPU, does it become easier or harder to fool?*

I fine-tuned a YOLOv9 detector on a squirrel/rabbit dataset, then used Qualcomm's **AIMET** to simulate INT8 and INT4 quantization with the **Hexagon NPU (HTP v75) quantization rules**. I tested every version on clean images, natural corruptions (noise, blur, JPEG, low light), object removal by inpainting, and **adversarial PGD attacks**, including attacks crafted on one precision and transferred to another.

This extends my earlier project, [Photorealistic Inpainting Perturbation-Based Explanations](https://github.com/tursunait/Photorealistic-Inpainting-Perturbation-Based-Explanations), which stress-tested the full-precision detector with SAM and Stable Diffusion edits.

## Key findings

| | FP32 | INT8 (HTP v75) | INT4 weights (HTP v75) |
|---|---|---|---|
| Clean mAP50 | 0.885 | **0.887** | 0.468 |
| Clean recall | 88.4% | 88.4% | 37.2% |
| Recall after invisible PGD attack (ε = 1/255), crafted on FP32 | 5.8% | 5.8% | 14.0% |

1. **INT8 quantization with Hexagon NPU rules cost no accuracy.** mAP50 was 0.887 vs. 0.885 at full precision. Under natural corruptions, INT8 stayed within about 4 points of FP32 recall.
2. **INT8 gave no protection against adversarial attacks.** A perturbation of 1/255 per pixel, invisible to the eye, dropped recall from 88% to about 6%. Attacks crafted on the FP32 model **transferred to the INT8 model with the same effect**. An attacker doesn't need access to the deployed quantized model; the full-precision weights are enough.
3. **INT4 post-training quantization halved accuracy** (mAP50 0.468). INT4 appears slightly harder to fool (14% recall under attack), but that's mostly because it starts from a much lower clean recall and has a transfer gap. It isn't a real defense.
4. **Object removal:** after objects were inpainted away, FP32 still reported a detection at the erased spot for 23% of objects, a sign it relies on scene context. INT8 did this 17% of the time, a difference of about five objects.

![results](results/robustness.png)

*Left: the detector finds the squirrel (confidence 0.84). Right: the same image after a 2/255 PGD attack, saved as JPEG. The detector finds nothing. All three saved examples behave the same way.*

![pgd example](results/example_pgd2_0.jpg)

Full tables: [results/summary.md](results/summary.md). Raw numbers: [results/results.json](results/results.json).

## Setup

| | |
|---|---|
| Detector | YOLOv9-tiny (Ultralytics), fine-tuned 14 epochs on CPU; validation mAP50 0.888 |
| Data | Squirrel/rabbit dataset (Roboflow, CC BY 4.0) from the original project: 1,176 train / 70 val / 79 test images |
| Quantization | AIMET 2.45 `QuantizationSimModel`, `tf_enhanced` post-training quantization, 64 calibration images; Hexagon `htp_quantsim_config_v75.json` (per-channel conv weights, op fusion). W8A8 and W4A8 |
| Corruptions | Gaussian noise (σ = 0.08), 7×7 blur, JPEG quality 15, 35% brightness |
| Object removal | OpenCV inpainting over each ground-truth box (+10% padding) |
| Attack | L∞ PGD, 10 steps, ε ∈ {1, 2, 4}/255, minimizing the 50 highest class scores ("make objects vanish"); white-box and transfer |
| Metrics | Recall and precision at IoU 0.5, mAP50, confidence on hits; image size 416, confidence 0.25 |

AIMET's default config and the HTP v75 config both quantize conv weights per output channel, so they gave identical INT4 results. One INT4 variant is reported.

## Limitations and next steps

- **Small test set:** 79 images, 86 objects, so one object is about 1.2% recall. Treat differences of a few points as noise.
- **Simulated quantization:** this uses AIMET's simulation of the NPU's math, not on-device runs. Next: export to QNN/QAIRT and measure on a Snapdragon device.
- **Weak INT4 baseline:** INT4 used plain post-training quantization. Next: AIMET **AdaRound** and **quantization-aware training** to recover INT4 accuracy, then retest robustness.
- **Defenses:** adversarial fine-tuning, and checking whether quantization-aware training changes how well attacks transfer.
- **Stand-in model:** the original project fine-tuned a larger YOLOv9c on GPU. This experiment re-trained YOLOv9-tiny on CPU with the same data.

## Reproduce

```bash
pip install -r requirements.txt
# dataset: training_images/ from the original repo, with absolute paths in data/data_abs.yaml
python train.py 20          # initial fine-tune (stopped at epoch 6 here)
python train2.py            # 8 more epochs from that checkpoint -> yolov9t_squirrel_best.pt
python quant_robustness.py --weights yolov9t_squirrel_best.pt --data data --out results
python make_report.py results
python check_granularity.py  # confirms per-channel weight quantizers
```

`aimet_ultra.py` registers Ultralytics' `Concat` layer with AIMET, which is needed for AIMET to simulate the YOLO graph.

Runtime: about 18 minutes on a 2-core CPU for the full experiment.
# edge-ai-quantization-robustness
