Test set: 79 images, 86 labeled objects. Confidence threshold 0.25, image size 416.

### Clean and corrupted images (mAP50 / recall)

| Condition | FP32 | INT8 (HTP v75) | INT4 weights (HTP v75) |
|---|---|---|---|
| clean | 0.885 / 88.4% | 0.887 / 88.4% | 0.468 / 37.2% |
| gaussian noise (sigma 0.08) | 0.493 / 47.7% | 0.470 / 45.3% | 0.094 / 8.1% |
| blur (7x7) | 0.574 / 62.8% | 0.531 / 59.3% | 0.262 / 25.6% |
| JPEG (quality 15) | 0.612 / 62.8% | 0.596 / 59.3% | 0.199 / 16.3% |
| low light (35%) | 0.803 / 76.7% | 0.820 / 80.2% | 0.284 / 24.4% |

### Object removal (inpainted away)

| Model | Still 'sees' the erased object | Images with zero detections |
|---|---|---|
| FP32 | 23.3% | 55.7% |
| INT8 (HTP v75) | 17.4% | 60.8% |
| INT4 weights (HTP v75) | 8.1% | 83.5% |

### Adversarial PGD 'vanishing' attack (recall after attack)

| Epsilon | Crafted on | → FP32 | → INT8 (HTP v75) | → INT4 weights (HTP v75) |
|---|---|---|---|---|
| 1/255 | FP32 | **5.8%** | 5.8% | 14.0% |
| 1/255 | INT8 (HTP v75) | 8.1% | **5.8%** | 16.3% |
| 2/255 | FP32 | **0.0%** | 0.0% | 11.6% |
| 2/255 | INT8 (HTP v75) | 2.3% | **1.2%** | 11.6% |
| 4/255 | FP32 | **1.2%** | 1.2% | 5.8% |
| 4/255 | INT8 (HTP v75) | 1.2% | **1.2%** | 5.8% |

Bold = white-box (attack crafted on the same model). Others = transfer attacks.
