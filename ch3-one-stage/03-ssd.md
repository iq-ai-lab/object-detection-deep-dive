# 03. SSD — Single Shot Detector (Liu 2016)

## 🎯 핵심 질문

- SSD 가 YOLO 와 같은 시기 (2016) one-stage detector 였는데, 왜 multi-scale prediction 을 먼저 시도했는가?
- Default box (SSD 의 anchor) 가 Faster R-CNN 의 anchor 와 어떻게 다른가? aspect ratio 분배의 정확한 정의는?
- Multi-feature-map prediction 이 single-scale 의 어떤 한계를 해결했고, 결과 FPN 과 어떻게 다른가?
- Hard negative mining 의 1:3 ratio 가 왜 효율적이고 Focal Loss 와 어떻게 다른가?
- SSD 가 PASCAL VOC 74.3 mAP @ 59 FPS 의 trade-off 로 어떤 application 에 적합했는가?

## 🔍 왜 SSD 가 one-stage detection 의 두 번째 축이 되었는가

YOLO (Ch3-01) 가 single feature map 의 grid prediction 이라면, SSD 는 **여러 feature map 의 다양한 scale 에서 prediction** 을 시도한 first one-stage detector. 이는 FPN (Lin 2017) 의 prequel — backbone 의 다른 깊이의 feature map 이 다른 receptive field 를 가지므로 자연스럽게 multi-scale prediction. PASCAL VOC mAP 74.3 (당시 Faster R-CNN 에 근접) + 59 FPS 의 균형이 mobile / real-time application 에 적합. YOLOv3 의 multi-scale 도 이 idea 의 영향.

## 📐 수학적 선행 조건

- **Default box (anchor 변형)**: feature cell 마다 scale × aspect ratio 의 fixed reference box
- **Hard negative mining** (Felzenszwalb 2010): 손실이 큰 negative sample 우선 학습
- **Multi-task loss** (Ch2-02 정의 F.2)
- **Anchor parameterization** (Ch2-03 정의 FR.3)

## 📖 직관적 이해

```
SSD 300 architecture:

  Image (300×300×3)
    ↓
  VGG-16 backbone (truncated, conv4_3 까지)
    ↓ feature: conv4_3 (38×38×512)        ← prediction 1
    ↓
  conv7 (FC 변형, 19×19×1024)              ← prediction 2
    ↓
  conv8_2 (10×10×512)                       ← prediction 3
    ↓
  conv9_2 (5×5×256)                         ← prediction 4
    ↓
  conv10_2 (3×3×256)                        ← prediction 5
    ↓
  conv11_2 (1×1×256)                        ← prediction 6

각 feature map 에서:
  - default box 4 또는 6 종류 (aspect ratio + size)
  - 각 box 마다 (4 + C+1) prediction 출력
  - C+1 = class (background 포함)

Default box 의 scale 분포 (image 300, 6 feature maps):
  scale s_k = s_min + (s_max - s_min) * (k-1)/(m-1)
  s_min = 0.2, s_max = 0.9, m = 6
  → scale = [0.2, 0.34, 0.48, 0.62, 0.76, 0.9]
  
  각 scale 에서 aspect ratio = {1, 2, 3, 1/2, 1/3} (+ extra at ratio=1)

Hard Negative Mining:
  - positive: GT 와 IoU > 0.5
  - negative 후보: 모든 default box 중 background
  - top-K 의 negative (loss 큰 순) 만 학습 사용
  - positive : negative = 1 : 3
```

**비유**: YOLO 가 "한 사진을 한 격자로 나눠 본다" 면, SSD 는 "사진을 여러 줌 레벨 (38×38, 19×19, 10×10, ..., 1×1) 에서 동시에 보는" 방식. 각 줌 레벨이 다른 크기의 객체에 자연 적합.

## ✏️ 엄밀한 정의

### 정의 SSD.1: Multi-Feature-Map Prediction

backbone 의 layer $\ell$ 에서 feature map $F_\ell \in \mathbb{R}^{C_\ell \times H_\ell \times W_\ell}$. SSD 는 $m$ 개의 layer $\{\ell_1, \ldots, \ell_m\}$ 에서 prediction (paper: $m = 6$).

각 feature map 에 두 개의 3×3 conv head: cls (per-default-box class score) + loc (per-default-box bbox offset).

### 정의 SSD.2: Default Box Scale 와 Aspect Ratio

feature map $\ell_k$ ($k = 1, \ldots, m$) 의 default box scale:
$$s_k = s_{\min} + \frac{s_{\max} - s_{\min}}{m - 1}(k - 1), \quad s_{\min} = 0.2, s_{\max} = 0.9$$

scale 은 image 비례: $s_k = 0.2$ → 60×60 px (image 300).

Aspect ratio: $a_r \in \{1, 2, 3, 1/2, 1/3\}$. 각 ratio 마다 default box (w, h) = $(s_k \sqrt{a_r}, s_k / \sqrt{a_r})$.

aspect ratio 1 에서는 추가 box: scale = $\sqrt{s_k s_{k+1}}$.

총 default box per cell: 4 (ratio 1, 2, 1/2, extra) 또는 6 (위 + 3, 1/3).

### 정의 SSD.3: Default Box 와 GT 매칭

각 GT box 가:
1. **Best match**: IoU 가 가장 높은 default box 와 매칭 (보장)
2. **Threshold match**: IoU $\geq 0.5$ 인 모든 default box 와 매칭 (multi-positive)

이로써 한 GT 가 여러 default box 와 매칭 — Faster R-CNN 의 single-positive 와 다름.

### 정의 SSD.4: Hard Negative Mining

배치 의 모든 negative default box 중 confidence loss 큰 순으로 정렬, top-$3 \times N_{\text{pos}}$ 만 사용:
- $N_{\text{pos}}$: positive 매칭 수
- positive 와 hard negative 만 backprop

이로써 positive : negative = 1 : 3.

### 정의 SSD.5: SSD Total Loss

$$L = \frac{1}{N_{\text{pos}}} (L_{\text{conf}} + \alpha L_{\text{loc}})$$

- $L_{\text{conf}}$: cross-entropy on (positive + hard negative)
- $L_{\text{loc}}$: smooth-L1 on positive only
- $\alpha = 1$

## 🔬 정리와 증명

### 정리 SSD.1: Multi-Feature-Map 이 Receptive Field 를 자연 multi-scale 화

**명제**: backbone 의 깊은 layer 일수록 effective receptive field 가 커지므로, 각 layer 가 자연스럽게 다른 size 의 object 에 적합.

**증명 (정성적)**: VGG-16 의 conv4_3 receptive field $\approx 92 \times 92$ px, conv11_2 의 receptive field $\approx$ image 전체. 따라서:
- conv4_3 (38×38): small object (~30 px) — 한 cell 의 receptive field 가 객체 + 주변 context
- conv11_2 (1×1): large object (~300 px) — 한 cell 이 image 전체

각 feature map 의 default box scale 이 receptive field 와 매칭되도록 설정 ($s_k$). $\square$

> 💡 **함의**: FPN 의 top-down 없이도 multi-scale detection 가능. 그러나 깊은 layer 의 spatial detail 약함 → small object 가 conv4_3 만으로 부족 → FPN 의 top-down 이 보강.

### 정리 SSD.2: Hard Negative Mining 의 효과

**명제**: 모든 negative 의 background loss 를 학습하면 noobj loss 가 obj loss 의 ~$10^4 \times$ → 학습 불가능. Hard negative mining 은 positive : negative = 1:3 으로 제한해 안정.

**증명**: SSD 300 의 default box 수: $38^2 \cdot 4 + 19^2 \cdot 6 + 10^2 \cdot 6 + 5^2 \cdot 6 + 3^2 \cdot 4 + 1^2 \cdot 4 \approx 8732$. 한 image 의 GT 보통 5개 → positive ~30 (multi-positive 매칭 후), negative ~8700. ratio $\approx 290 : 1$ → 1:3 으로 줄이면 $\sim 100 \times$ 감소. $\square$

> 💡 **결과**: 학습 안정 + 빠른 수렴. 그러나 hyperparameter (1:3) 는 dataset specific. Focal Loss (Ch3-04) 가 이를 자동화.

### 정리 SSD.3: SSD vs YOLOv1 의 mAP 차이의 원인

**관찰**: SSD300 mAP 74.3 vs YOLOv1 mAP 63.4 (PASCAL VOC). +11 absolute 향상.

**원인 분해**:
1. **Multi-scale (vs single-scale)**: ~+5 mAP (small object recall)
2. **Multi-positive matching (vs single-positive)**: ~+2 mAP (학습 신호 풍부)
3. **VGG-16 backbone (vs custom)**: ~+2 mAP (feature 강도)
4. **Hard negative mining (vs $\lambda_{\text{noobj}}$)**: ~+2 mAP (class imbalance)

> 💡 **결론**: SSD 의 mAP 향상은 architectural choice + training trick 의 결합. YOLOv2/v3 가 이 lesson 흡수.

### 정리 SSD.4: SSD 의 Small Object 약점

**명제**: SSD 의 conv4_3 가 small object 에 책임이지만, VGG-16 의 conv4_3 feature 가 deep semantic 약함 → small object 의 classification 부정확.

**증명 (실험적)**: COCO 의 AP_S — SSD300: 6.6, Faster R-CNN+FPN: 18.2. 격차 ~12 — multi-scale 자체가 아니라 deep semantic + spatial detail 의 결합 (FPN 의 top-down) 이 critical. $\square$

> 💡 **결과**: SSD 는 historical importance 가 크지만 small object 에 약점. FPN 이후 modern detector 가 이 한계 극복.

## 💻 구현 검증

### 실험 1: Default Box 생성

```python
import torch, math

def gen_default_boxes(feat_sizes, scales, ratios_per_layer, image_size=300):
    """
    feat_sizes: list of (H_k, W_k)
    scales: list of s_k (image 비례)
    ratios_per_layer: list of list of aspect ratios
    """
    all_boxes = []
    for k, (Hk, Wk) in enumerate(feat_sizes):
        s_k = scales[k]
        s_k_next = scales[k + 1] if k + 1 < len(scales) else 1.0
        ratios = ratios_per_layer[k]
        for i in range(Hk):
            for j in range(Wk):
                cx = (j + 0.5) / Wk
                cy = (i + 0.5) / Hk
                # ratio 별 default box
                for r in ratios:
                    w = s_k * math.sqrt(r)
                    h = s_k / math.sqrt(r)
                    all_boxes.append([cx, cy, w, h])
                # extra at ratio = 1
                if 1 in ratios:
                    s_extra = math.sqrt(s_k * s_k_next)
                    all_boxes.append([cx, cy, s_extra, s_extra])
    return torch.tensor(all_boxes) * image_size

feat_sizes = [(38, 38), (19, 19), (10, 10), (5, 5), (3, 3), (1, 1)]
scales = [0.2, 0.34, 0.48, 0.62, 0.76, 0.9]
ratios = [[1, 2, 1/2]] * 6  # 단순화
db = gen_default_boxes(feat_sizes, scales, ratios)
print(f"Total default boxes: {len(db)}")
```

### 실험 2: GT-Default Box 매칭

```python
def match_default_boxes(default_boxes, gt_boxes, iou_thresh=0.5):
    """
    default_boxes: (M, 4) cxcywh
    gt_boxes: (N, 4) cxcywh
    return: (M,) — 각 default box 의 GT idx 또는 -1 (background)
    """
    # cxcywh → xyxy
    db_xyxy = torch.cat([default_boxes[:, :2] - default_boxes[:, 2:]/2,
                         default_boxes[:, :2] + default_boxes[:, 2:]/2], 1)
    gt_xyxy = torch.cat([gt_boxes[:, :2] - gt_boxes[:, 2:]/2,
                         gt_boxes[:, :2] + gt_boxes[:, 2:]/2], 1)
    # IoU 계산 (실험 Ch1-02 의 box_iou 사용)
    from torchvision.ops import box_iou
    ious = box_iou(db_xyxy, gt_xyxy)  # (M, N)
    
    matches = -torch.ones(len(default_boxes), dtype=torch.long)
    # 1. Threshold match
    max_iou, max_idx = ious.max(dim=1)
    matches[max_iou >= iou_thresh] = max_idx[max_iou >= iou_thresh]
    # 2. Best match for each GT (overrides)
    _, best_for_gt = ious.max(dim=0)
    matches[best_for_gt] = torch.arange(len(gt_boxes))
    return matches

# 가짜 GT
gts = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]]) * 300
db_subset = db[:1000]
m = match_default_boxes(db_subset, gts)
print(f"Matched positives: {(m >= 0).sum().item()}")
```

### 실험 3: Hard Negative Mining

```python
import torch.nn.functional as F

def hard_neg_mining(cls_logits, matches, neg_ratio=3):
    """
    cls_logits: (M, C+1)
    matches: (M,) — GT idx or -1 (negative)
    neg_ratio: keep at most neg_ratio × N_pos negatives
    """
    pos_mask = matches >= 0
    neg_mask = ~pos_mask
    N_pos = pos_mask.sum().item()
    N_keep_neg = int(neg_ratio * N_pos)
    # negative 의 background CE loss (background = class 0 가정)
    neg_loss = -F.log_softmax(cls_logits, dim=-1)[:, 0]  # background score 의 -log p
    neg_loss[pos_mask] = -1  # pos 는 ranking 에서 제외
    _, top_neg_idx = neg_loss.sort(descending=True)
    keep_neg = top_neg_idx[:N_keep_neg]
    keep_mask = pos_mask.clone()
    keep_mask[keep_neg] = True
    return keep_mask

logits = torch.randn(1000, 21)
m = torch.tensor([3 if i in [10, 50, 100] else -1 for i in range(1000)])
keep = hard_neg_mining(logits, m)
print(f"Pos: {(m >= 0).sum()}, Kept neg: {keep.sum() - (m >= 0).sum()}")
```

### 실험 4: SSD Total Loss 손 구현

```python
def ssd_loss(loc_pred, cls_pred, default_boxes, gt_boxes, gt_labels, alpha=1.0):
    """
    loc_pred: (M, 4)
    cls_pred: (M, C+1)
    """
    matches = match_default_boxes(default_boxes, gt_boxes)
    pos_mask = matches >= 0
    keep_mask = hard_neg_mining(cls_pred, matches)
    # Class label: positive 는 GT class, negative 는 background (0)
    cls_target = torch.zeros(len(default_boxes), dtype=torch.long)
    cls_target[pos_mask] = gt_labels[matches[pos_mask]]
    L_conf = F.cross_entropy(cls_pred[keep_mask], cls_target[keep_mask], reduction='sum')
    # Loc loss: positive only, encode 사용 (Ch2-03)
    if pos_mask.any():
        # encode 는 Ch2-03 의 함수 사용 가정 (간략)
        L_loc = F.smooth_l1_loss(loc_pred[pos_mask], torch.zeros_like(loc_pred[pos_mask]),
                                 reduction='sum')
    else:
        L_loc = torch.tensor(0.)
    N = max(pos_mask.sum().item(), 1)
    return (L_conf + alpha * L_loc) / N
```

## 🔗 실전 활용

- **TorchVision SSD300**: 표준 구현, mobile/edge 의 baseline
- **MobileNet-SSD**: VGG 대신 MobileNet — edge device 친화적
- **DSSD (Deconvolutional SSD)**: top-down pathway 추가 (FPN 와 유사)
- **RefineDet**: two-stage style refinement, SSD 위에 build
- **이후 영향**: YOLOv3 의 multi-scale, EfficientDet 의 BiFPN 등 모두 SSD idea 의 진화

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Small object 약점** | conv4_3 의 deep semantic 부족 | FPN/PAN 으로 보강 필요 |
| **Default box 6 종류** | hyperparameter 많음 | k-means anchor 보다 manual |
| **Hard negative mining** | 1:3 ratio | dataset 마다 tuning |
| **VGG-16 dependency** | parameter 많고 무거움 | MobileNet/EfficientNet 으로 대체 |
| **Multi-scale 의 information silo** | feature map 간 정보 공유 부재 | FPN 의 top-down 으로 해결 |

## 📌 핵심 정리

$$\boxed{\text{SSD: } m \text{ feature maps} \times \text{default boxes per cell}}$$

$$\boxed{s_k = s_{\min} + \frac{s_{\max} - s_{\min}}{m - 1}(k - 1), \quad \text{Hard negative pos:neg} = 1:3}$$

| 혁신 | 효과 |
|------|------|
| **Multi-feature-map prediction** | first one-stage multi-scale |
| **Default box (anchor 변형)** | scale + aspect 분배 |
| **Multi-positive matching** | 학습 신호 풍부 |
| **Hard negative mining** | class imbalance 의 explicit handling |

## 🤔 생각해볼 문제

### 문제 1 (기초): Default box 수 손 계산

SSD 300 의 layer 별 (HxW, n_box): (38², 4), (19², 6), (10², 6), (5², 6), (3², 4), (1², 4). 총 default box 수는?

<details>
<summary>해설</summary>

$38^2 \cdot 4 + 19^2 \cdot 6 + 10^2 \cdot 6 + 5^2 \cdot 6 + 3^2 \cdot 4 + 1 \cdot 4$
$= 5776 + 2166 + 600 + 150 + 36 + 4 = 8732$.

이 8732 box 의 대다수가 background (negative). hard negative mining 으로 1:3 비율 학습.

</details>

### 문제 2 (심화): Multi-positive matching 의 trade-off

SSD 는 한 GT 와 IoU > 0.5 인 모든 default box 를 positive — 한 GT 가 여러 box 와 매칭. 장점·단점?

<details>
<summary>해설</summary>

**장점**:
- 학습 신호 풍부 (positive sample 수 증가)
- 비슷한 box 가 multiple cell 에서 학습 → robust

**단점**:
- Inference 시 NMS 가 필수 (여러 매칭된 box 가 모두 high confidence)
- 한 GT 의 multiple box 들이 동일 prediction 학습 → redundancy

**대안**:
- Faster R-CNN: 정확히 한 anchor 에 매칭 (top-1) — 단순, 그러나 학습 신호 적음
- DETR (Ch5): bipartite matching → 정확히 한 prediction → NMS 불필요

**결론**: multi-positive 는 학습 효율 / inference cost 의 trade-off — 대부분 modern detector 가 채택.

</details>

### 문제 3 (논문 비평): SSD 가 production 에서 살아남았나?

2016 SSD 후, 2017 RetinaNet, 2018 YOLOv3, 2020 YOLOv4 등이 등장. SSD 는 production 에서 거의 사용 안 됨. 어떤 특성이 SSD 를 obsolete 하게 만들었나?

<details>
<summary>해설</summary>

**SSD 의 약점**:
- VGG-16 backbone 무거움 (~140M param) — modern은 ResNet/CSPNet 이 efficient
- Small object 약점 (conv4_3 의 semantic 부족)
- Hard negative mining manual tuning — Focal Loss 가 자동화
- 추가 feature map 6 개 의 manual design

**대체된 점**:
- YOLOv3+: 동일 idea (multi-scale) + better backbone + sigmoid + better anchor
- RetinaNet: FPN + Focal Loss → small object 강
- YOLOv5/v8: lightweight + production-ready

**SSD 의 legacy**:
- Multi-feature-map prediction 은 모든 modern detector 의 default
- Default box / anchor parameterization 의 표준 정립
- Mobile-SSD 가 edge 시장에서 일부 활용

**결론**: SSD 는 historical milestone 이지만 production 에는 후속 detector 가 압도. 그러나 그 idea 는 흡수되어 살아남았다.

</details>

---

<div align="center">

[◀ 이전](./02-yolov2-v3.md) | [📚 README](../README.md) | [다음 ▶](./04-focal-loss.md)

</div>
