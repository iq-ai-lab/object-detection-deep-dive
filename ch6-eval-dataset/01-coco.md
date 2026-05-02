# 01. COCO Dataset 과 Evaluation

## 🎯 핵심 질문

- COCO 가 80 class · 118k train · 5k val 이라는 specific 규모로 detection benchmark 의 표준이 된 이유는?
- mAP@[.5:.95] 의 10 IoU threshold 평균이 PASCAL VOC 의 mAP@.5 보다 엄격한 정량적 의미는?
- $\text{AP}_S, \text{AP}_M, \text{AP}_L$ 의 32², 96² px 경계 가 어떤 통계적 동기에서 나왔는가?
- COCO annotation format (instance, segmentation, keypoint) 와 pycocotools 의 정확한 evaluation pipeline?
- COCO 에 대한 비판 — "saturation, bias, real-world transfer 문제" — 와 그 대응책?

## 🔍 왜 COCO 가 Detection 의 De Facto Benchmark 가 되었는가

COCO (Microsoft, Lin 2014) 는 detection 의 표준 — 거의 모든 paper 가 COCO mAP 로 reporting. 그 이유는 (1) 적당한 규모 (PASCAL VOC 의 5×, ImageNet 의 1/10), (2) 평균 7.7 instance/image 의 multi-object scene, (3) instance segmentation + keypoint + caption 의 multi-task, (4) pycocotools 의 표준화된 evaluation. 이 챕터는 COCO 의 정확한 구성, evaluation 의 mathematical detail, 그리고 그 한계를 분석.

## 📐 수학적 선행 조건

- **mAP** (Ch1-03)
- **IoU** (Ch1-02)
- **Instance segmentation mask AP** (Ch2-05)
- **Annotation format**: bounding box, polygon, keypoint

## 📖 직관적 이해

```
COCO 의 구성 (2017 split):

  ┌──────────────────────────────────────┐
  │  Train2017:    118,287 images        │
  │  Val2017:        5,000 images        │
  │  Test-dev:      20,288 images        │
  │  Total:         163,575 images       │
  │                                       │
  │  80 object classes (3 super-cat 제외)  │
  │  ~860k box annotation                 │
  │  ~1.5M instance segmentation mask     │
  │  ~250k keypoint annotation             │
  │                                       │
  │  Scene complexity:                    │
  │    avg 7.7 instances / image          │
  │    avg 3.5 classes / image            │
  └──────────────────────────────────────┘

mAP@[.5:.95] — Multi-IoU Average:

  IoU thresholds: {0.50, 0.55, 0.60, ..., 0.90, 0.95}  ← 10 개
  
  각 threshold 에서 AP 계산 → 평균

  비교:
    PASCAL VOC mAP@.5: 한 threshold 만 — "느슨한" box quality 측정
    COCO mAP@[.5:.95]: 10 threshold 평균 — box localization 까지 평가
  
  Strict scale:
    AP@.5  > AP@.75 > AP@.95
    한 모델: AP@.5 = 60, AP@.75 = 40, AP@.95 = 5
    mAP = (60+55+...+5) / 10 ≈ 35

Size-Stratified AP:

   AP_S: GT area < 32² = 1024 px²        (small)
   AP_M: 32² ≤ area < 96² = 9216         (medium)
   AP_L: 96² ≤ area                        (large)
   
   COCO val 의 분포:
     small: ~41%
     medium: ~34%
     large: ~24%
   
   modern detector 의 typical:
     AP_S < AP_M < AP_L (small 이 가장 어려움)
```

**비유**: COCO 는 detection 의 "수능" — 표준화된 시험으로 모든 모델이 같은 metric 으로 비교. 그러나 "수능 1등급" 이 실제 application 의 best 인지는 별개 문제.

## ✏️ 엄밀한 정의

### 정의 CO.1: COCO Dataset Splits

- **Train2017**: 118,287 images, public annotations
- **Val2017**: 5,000 images, public annotations
- **Test-dev2017**: 20,288 images, hidden annotations (CodaLab server evaluation)
- **Test-challenge**: 별도 (yearly challenge)

학습은 train 만, hyperparameter tuning 은 val, 최종 reporting 은 test-dev (또는 val).

### 정의 CO.2: 80 Categories

12 super-categories: person, vehicle, outdoor, animal, accessory, sports, kitchen, food, furniture, electronic, appliance, indoor.

80 leaf categories. 일부 super-cat 만 있고 leaf 없음.

### 정의 CO.3: COCO Annotation Format (JSON)

```json
{
  "images": [
    {"id": 397133, "file_name": "...", "height": 480, "width": 640}
  ],
  "annotations": [
    {
      "id": 1, "image_id": 397133,
      "category_id": 18,
      "bbox": [x, y, w, h],          // top-left + size
      "segmentation": [[x1, y1, ...]], // polygon list
      "area": float,
      "iscrowd": 0 or 1
    }
  ],
  "categories": [
    {"id": 1, "name": "person", "supercategory": "person"}
  ]
}
```

**bbox**: $(x, y, w, h)$ — top-left + size. Detection 의 표준 (xyxy) 와 다름!

### 정의 CO.4: 12 Standard Metrics

pycocotools `summarize()` 의 출력:

| Metric | 정의 |
|--------|------|
| AP | mAP@[.5:.95] all class |
| AP_50 | mAP@.5 |
| AP_75 | mAP@.75 |
| AP_S | small object (<32²) |
| AP_M | medium (32²–96²) |
| AP_L | large (>96²) |
| AR_1 | Avg Recall @ 1 detection / image |
| AR_10 | @ 10 detection |
| AR_100 | @ 100 detection |
| AR_S, AR_M, AR_L | size-stratified recall |

### 정의 CO.5: iscrowd Annotation

`iscrowd = 1`: GT 가 single object 가 아닌 group (예: 군중). RLE (Run-Length Encoding) format. detection metric 평가 시 무시 (special handling — multiple prediction 매칭 가능).

### 정의 CO.6: Crowd-Aware Evaluation

`iscrowd = 1` GT 와 매칭된 prediction 은:
- **TP 로 계산하지 않음**
- **FP 로도 계산하지 않음** (ignore 처리)
- 즉 crowd 와 매칭된 prediction 의 score 는 PR curve 에 영향 없음

이로써 군중 detection 의 ambiguity 가 metric 에 영향 안 줌.

## 🔬 정리와 증명

### 정리 CO.1: mAP@[.5:.95] 가 mAP@.5 보다 strictly tighter

**명제**: 같은 모델에서 $\text{mAP}@[.5:.95] \leq \text{mAP}@.5$.

**증명**: AP@.5 = $\text{AP}(\tau = 0.5)$. mAP@[.5:.95] = $\frac{1}{10} \sum_\tau \text{AP}(\tau)$. $\tau$ 가 클수록 AP 작음 (더 엄격한 매칭). 따라서 평균은 0.5 만의 값보다 작거나 같음. $\square$

> 💡 **함의**: COCO mAP 는 일반적으로 PASCAL VOC mAP 의 50-70% 정도. paper 비교 시 어느 metric 인지 명시 필수.

### 정리 CO.2: 32² / 96² 경계의 통계적 동기

**명제**: 32² · 96² 의 두 경계는 COCO 의 GT box area distribution 의 percentile 에 대략 대응.

**증명 (실험)**: COCO val 의 GT area 분포:
- 33 percentile ≈ 1024 (32²)
- 66 percentile ≈ 9216 (96²)

따라서 small/medium/large 가 거의 동일한 sample 수. balanced evaluation. $\square$

> 💡 **함의**: 다른 dataset 에서는 다른 경계가 적절. COCO 의 32², 96² 는 dataset-specific 상수.

### 정리 CO.3: AR (Avg Recall) 의 역할

**명제**: AR_100 (100 detection / image 의 average recall) 이 max recall ceiling 의 estimate.

**증명**: 모델이 100 detection 만 출력 — confidence 무관. recall = TP / GT. 100 이면 거의 모든 GT 가 매칭 가능. AR_100 → max recall.

AP 는 confidence calibration 의 영향 받지만 AR 은 단순 recall — 두 metric 의 차이가 calibration 의 quality. $\square$

> 💡 **함의**: AR 이 AP 보다 훨씬 높은 모델은 calibration 문제 — confidence threshold tuning 이 도움.

### 정리 CO.4: COCO 의 Saturation

**관찰**: 2014 (R-CNN AP 21) → 2017 (Mask R-CNN AP 39) → 2024 (DINO-DETR Swin-L AP 63). 약 10 년 동안 +42 absolute, 그러나 최근 3 년 가파른 둔화.

**원인**:
- Annotation noise floor (~5% 의 GT 가 ambiguous)
- Backbone capacity saturation (Swin-L 이상에서 marginal gain)
- Dataset 의 fixed 80 class — open-set transfer 평가 부재

> 💡 **결과**: Open Images, LVIS (Ch6-02), open-vocabulary (Ch6-03) 의 등장 — COCO 만으로 부족.

## 💻 구현 검증

### 실험 1: pycocotools 로 mAP 계산

```python
# pip install pycocotools
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 가짜 prediction JSON 생성 후 평가
gt_path = 'instances_val2017.json'
pred_path = 'my_predictions.json'   # COCO format

coco_gt = COCO(gt_path)
coco_dt = coco_gt.loadRes(pred_path)
E = COCOeval(coco_gt, coco_dt, iouType='bbox')
E.evaluate(); E.accumulate(); E.summarize()

# 표준 12 metric 출력
print(f"mAP[.5:.95]: {E.stats[0]:.4f}")
print(f"mAP@.5:      {E.stats[1]:.4f}")
print(f"mAP@.75:     {E.stats[2]:.4f}")
print(f"AP_S/M/L:    {E.stats[3]}, {E.stats[4]}, {E.stats[5]}")
```

### 실험 2: Custom Detection 을 COCO Format 으로 변환

```python
import json

def to_coco_format(detections, image_ids):
    """
    detections: list of {image_id, bbox, score, category_id}
    bbox: (x, y, w, h) — COCO format!
    """
    out = []
    for d in detections:
        out.append({
            "image_id": d["image_id"],
            "category_id": d["category_id"],
            "bbox": [float(x) for x in d["bbox"]],
            "score": float(d["score"]),
        })
    return out

# Detection 결과를 list 로 정리
my_results = [
    {"image_id": 397133, "category_id": 18, "bbox": [10, 20, 100, 80], "score": 0.95},
]
with open('predictions.json', 'w') as f:
    json.dump(to_coco_format(my_results, []), f)
```

### 실험 3: Size 별 GT 분포 분석

```python
import json
import numpy as np

with open('instances_val2017.json') as f:
    data = json.load(f)

areas = []
for ann in data['annotations']:
    if ann.get('iscrowd', 0) == 0:
        areas.append(ann['area'])
areas = np.array(areas)

# percentile
print(f"33%ile: {np.percentile(areas, 33):.0f}")  # ≈ 1024 (32²)
print(f"66%ile: {np.percentile(areas, 66):.0f}")  # ≈ 9216 (96²)

# COCO 의 size category distribution
small = (areas < 32**2).sum()
medium = ((32**2 <= areas) & (areas < 96**2)).sum()
large = (areas >= 96**2).sum()
print(f"S/M/L: {small} / {medium} / {large}")
```

### 실험 4: 11-Point AP vs All-Point Comparison

```python
import numpy as np

def ap_11point(rec, prec):
    return np.mean([prec[rec >= r].max() if (rec >= r).any() else 0
                    for r in np.linspace(0, 1, 11)])

def ap_allpoint(rec, prec):
    mrec = np.concatenate(([0.], rec, [1.]))
    mpre = np.concatenate(([0.], prec, [0.]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])

# 같은 PR curve 에서 두 방식 비교
np.random.seed(0)
rec = np.sort(np.random.rand(50))
prec = np.maximum.accumulate(np.random.rand(50)[::-1])[::-1]
print(f"11-pt: {ap_11point(rec, prec):.4f}")
print(f"All:   {ap_allpoint(rec, prec):.4f}")
```

## 🔗 실전 활용

| Use case | 권장 metric |
|----------|-------------|
| Paper reporting | COCO mAP@[.5:.95] (standard) |
| Real-time / mobile | mAP@.5 + FPS |
| Crowded scene | AR_100 추가 |
| Small object 우선 | AP_S |
| Custom dataset | pycocotools 호환 JSON 으로 변환 |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **80 class fixed** | open-set 평가 부재 | LVIS, OpenImages, Open-Vocab 으로 대안 |
| **mAP 의 calibration 무관성** | confidence quality 평가 안 함 | LRP, Calibration metric 등 보완 |
| **City / outdoor bias** | dataset 의 spatial bias | domain shift 시 AP 손해 |
| **Annotation noise** | 5% GT 가 ambiguous | noise floor 가 mAP 상한 |
| **Crowdedness 미측정** | 군중 scene 의 specific 평가 부재 | CrowdHuman 등 specialized |

## 📌 핵심 정리

$$\boxed{\text{COCO: 80 class, 118k+5k+20k images, mAP@[.5:.95] 표준}}$$

$$\boxed{\text{mAP@[.5:.95]} = \frac{1}{10} \sum_{\tau \in \{.5, .55, ..., .95\}} \text{AP}(\tau)}$$

| Component | 값 |
|-----------|------|
| Train images | 118,287 |
| Val images | 5,000 |
| Categories | 80 |
| Avg instances / image | 7.7 |
| Size cutoffs | 32², 96² px |
| Standard metrics | 12 (AP / AR × scales) |

## 🤔 생각해볼 문제

### 문제 1 (기초): COCO bbox format vs xyxy

COCO json 의 bbox 는 $(x, y, w, h)$ 인데 detector 출력은 $(x_1, y_1, x_2, y_2)$. 변환은?

<details>
<summary>해설</summary>

$(x_1, y_1, x_2, y_2) \to (x_1, y_1, x_2 - x_1, y_2 - y_1)$.

torchvision 의 `box_convert(format='xyxy', target='xywh')` 사용 가능.

이 작은 차이가 첫 COCO submission 에서 흔한 실수 — 항상 확인.

</details>

### 문제 2 (심화): mAP@.5 vs mAP@[.5:.95] 의 차이가 큰 모델

mAP@.5 = 0.6, mAP@[.5:.95] = 0.3 의 모델 특성?

<details>
<summary>해설</summary>

box localization 이 부정확 — class 는 잘 맞추지만 IoU 0.5–0.7 정도. 0.85+ 가 거의 없음.

원인:
- Box regression loss 가 약함 (smooth-L1 만, IoU loss 없음)
- Anchor 가 dataset 에 맞지 않음
- FPN 부재 → multi-scale detail 부족

해결:
- GIoU/CIoU loss
- Finer pyramid level (P2 추가)
- Cascade R-CNN style 의 stage 별 IoU threshold

</details>

### 문제 3 (논문 비평): COCO 가 detection 평가의 best 인가?

COCO 의 한계 — 80 class fixed, urban bias, saturation. 대안 / 보완책?

<details>
<summary>해설</summary>

**COCO 의 약점**:
- Closed-set assumption (open-vocab 평가 불가)
- Western/urban bias (autonomous driving 부적합)
- 80 class 가 too few (LVIS 1203)
- mAP saturation (annotation noise)

**대안 / 보완**:
- **LVIS**: long-tail, 1203 class
- **Open Images V7**: 600 class, hierarchical
- **Objects365**: 365 class, large-scale
- **Cityscapes / KITTI**: autonomous driving
- **CrowdHuman**: 군중 scene

**Open-Vocab 평가**:
- Open Images 의 cross-vocabulary
- LVIS 의 zero-shot subset

**현실**: COCO 가 baseline 으로 universal, 추가 dataset 으로 specific aspect 평가. Single dataset 으로 모든 detection 평가 불가능.

</details>

---

<div align="center">

[◀ 이전](../ch5-detr/05-dino-rtdetr-codetr.md) | [📚 README](../README.md) | [다음 ▶](./02-open-images-lvis.md)

</div>
