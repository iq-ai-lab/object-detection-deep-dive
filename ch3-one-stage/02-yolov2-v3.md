# 02. YOLOv2/v3 — Anchor + Multi-Scale (Redmon 2017, 2018)

## 🎯 핵심 질문

- YOLOv1 의 per-cell B=2 box 한계와 coarse 7×7 grid 를 anchor 도입이 어떻게 해결하는가?
- k-means clustering 으로 anchor 학습 — IoU 기반 distance $d = 1 - \text{IoU}$ 의 동기는?
- Darknet-19 → Darknet-53 의 architectural 진화: residual connection, 1×1 bottleneck 의 역할?
- YOLOv3 의 3-scale prediction (stride 8, 16, 32) 이 FPN 과 어떻게 다르고 같은가?
- Sigmoid objectness + multi-label sigmoid class 의 motivation 은 (softmax 대신)?

## 🔍 왜 YOLOv2/v3 이 YOLO 의 first major upgrade 였는가

YOLOv1 의 mAP 63.4 → YOLOv2 76.8 → YOLOv3 (COCO mAP 33) 는 3 가지 핵심 변경의 결과:
1. **Anchor box** (k-means 학습) → cell 당 box 수 9, recall 95%+
2. **Darknet 의 residual + multi-scale** → backbone capacity + small object
3. **Sigmoid + 3-scale prediction** → multi-label 자연 처리, FPN-like 효과

이 셋이 합쳐져 modern YOLO 의 template 이 정립. YOLOv4/v5/v8 의 모든 변경은 이 3 가지 위의 세부 개선이다.

## 📐 수학적 선행 조건

- **k-means clustering**: $\min \sum_i \|x_i - \mu_{k_i}\|^2$
- **IoU-based distance**: $d(b_1, b_2) = 1 - \text{IoU}(b_1, b_2)$
- **Anchor parameterization** (Ch2-03 정의 FR.3)
- **Residual block** (ResNet, He 2016)
- **FPN** (Ch2-04)

## 📖 직관적 이해

```
YOLOv2 의 anchor (k-means 학습):

  Training set 의 모든 GT box (w, h) 분포:
   
    h ┃    ●●           ← 일부 GT 는 tall (사람)
      ┃  ●●●● ●          ← 일부 wide (차)
      ┃ ●●●●●●● ●        ← 일부 square (소품)
      ┃●●●●●●●●●●        
      ┃●●●●●●●●●         
      ┗━━━━━━━━━━━━━━━━━ w
      
  k-means (k = 5) → 5 cluster centroid:
                   = 5 anchor!
  거리 = 1 - IoU(GT, anchor)
  → 작은 GT 와 큰 GT 가 다른 weight 갖지 않음 (Euclidean 의 box-size bias 회피)

YOLOv3 의 3-scale prediction:

  Image (416×416)
    ↓
  Darknet-53
    ↓
   ┌──────────────┬──────────────┬──────────────┐
   │ stride 32    │ stride 16    │ stride 8     │
   │ 13×13 grid   │ 26×26 grid   │ 52×52 grid   │
   │ 3 anchor     │ 3 anchor     │ 3 anchor     │
   │ (large box)  │ (mid box)    │ (small box)  │
   └──────────────┴──────────────┴──────────────┘
   
   각 scale 의 anchor:
     stride 32: (116,90), (156,198), (373,326)   ← 큰 anchor
     stride 16: (30,61),  (62,45),   (59,119)
     stride 8 : (10,13),  (16,30),   (33,23)     ← 작은 anchor
   
   k-means 로 9 anchor 학습 → 3 scale × 3 anchor 분배

YOLOv3 prediction 구조 (per anchor):
  σ(t_x), σ(t_y)        ← cell-relative center (sigmoid 로 [0, 1])
  exp(t_w) · p_w         ← anchor 의 w 에 곱하기
  exp(t_h) · p_h         ← anchor 의 h 에 곱하기
  σ(obj)                 ← objectness (sigmoid, not softmax)
  σ(class_1, ..., class_C)  ← per-class sigmoid (multi-label)
```

**비유**: YOLOv1 이 "각 격자에 box 2개 던지기" 였다면, v2/v3 는 "각 격자에 9 종류 box 의 sticker 를 미리 깔아 두고, 학습은 sticker 를 GT 에 fit 하도록 옮기는" 것. anchor 의 형태가 dataset 분포에 자동 맞춰짐 (k-means).

## ✏️ 엄밀한 정의

### 정의 Y2.1: k-Means Anchor Learning

Training set 의 모든 GT box $\{b_i\}$ 의 (w, h) 만 추출. distance 함수:
$$d(b_i, c_k) := 1 - \text{IoU}(b_i, c_k)$$

여기서 두 box 의 center 를 동일하게 두고 (w, h) 만으로 IoU 계산. k-means iteration:
1. 각 $b_i$ 를 가장 가까운 cluster $c_{k_i}$ 에 할당
2. 각 cluster 의 medoid 를 $b_i$ 들의 평균 (w, h) 로 갱신
3. 수렴할 때까지 반복

YOLOv3: $k = 9$, COCO 학습 결과 9 anchor 위 그림 참조.

### 정의 Y2.2: YOLOv2 Box Encoding (cell-relative)

Cell $(c_x, c_y)$ (feature coord), anchor $(p_w, p_h)$ (image coord):
$$b_x = \sigma(t_x) + c_x, \quad b_y = \sigma(t_y) + c_y$$
$$b_w = p_w \cdot e^{t_w}, \quad b_h = p_h \cdot e^{t_h}$$

$\sigma$ 가 cell 안 (0, 1) 로 제한 — **box center 가 cell 을 벗어나지 못함**, training instability 회피.

### 정의 Y2.3: Darknet-53 Architecture

53 conv layer 의 backbone (YOLOv3):
- Initial: 3×3 conv 32 ch → 1× downsample
- 5 residual stage: $(1\times, 2\times, 8\times, 8\times, 4\times)$ residual block
- 각 residual block: 1×1 conv → 3×3 conv + identity
- 최종 stride 32, output 1024 ch

ResNet-style residual + 1×1 bottleneck — VGG-style 의 large kernel stack 보다 efficient.

### 정의 Y2.4: Sigmoid Objectness + Multi-Label Class

YOLOv1: softmax over $C$ class — mutually exclusive 가정.
YOLOv3: per-class sigmoid → 한 box 가 여러 class 를 가질 수 있음 (예: "person" + "athlete").

$$p_c = \sigma(\hat z_c), \quad L_{\text{cls}} = \sum_c \text{BCE}(p_c, p_c^*)$$

### 정의 Y2.5: YOLOv3 3-Scale Anchor Distribution

9 anchor 를 area 순으로 정렬, 3 scale 에 분배:
- Smallest 3 anchor → stride 8 feature map (작은 object)
- Middle 3 → stride 16
- Largest 3 → stride 32 (큰 object)

각 scale 의 output: $S \times S \times 3 \times (4 + 1 + C)$.

## 🔬 정리와 증명

### 정리 Y2.1: IoU-based Distance 가 Box-Size Bias 를 회피한다

**명제**: Euclidean distance $d_E(b_1, b_2) = (w_1 - w_2)^2 + (h_1 - h_2)^2$ 는 box size 에 비례한 weighting 을 가지지만, IoU-distance 는 scale-invariant.

**증명**: $b_1 = (10, 10), b_2 = (20, 20)$ (small) vs $b_1' = (100, 100), b_2' = (200, 200)$ (large). $d_E = 200$ vs 20000 — 100× 차이. 그러나 IoU 는 둘 다 $25/(100+400-25)/100... $ 계산해보면 둘 다 동일 IoU 0.25 → $d_{\text{IoU}} = 0.75$ 동일. $\square$

> 💡 **함의**: k-means with Euclidean 은 large box cluster 가 압도 → small object 의 anchor 부족. IoU-distance 가 scale uniformity.

### 정리 Y2.2: $\sigma(t_x), \sigma(t_y)$ 가 학습 안정성에 결정적

**명제**: YOLOv1 은 $b_x = t_x + c_x$ — $t_x$ 가 unbounded → 초기 학습 시 box center 가 멀리 떨어진 cell 로 이동 가능. YOLOv2 의 $\sigma(t_x)$ 는 box center 를 cell 내부 강제.

**증명 (정성적)**: 학습 초기 random init → $|t_x| \sim O(1)$. Unbounded 면 $b_x = c_x + t_x$ 가 인접 cell 로 침범 → other cell 의 책임 box 와 conflict → unstable gradient. $\sigma$ 는 $(0, 1)$ 로 제한 → cell 간 spatial decoupling 보장. $\square$

> 💡 **결과**: YOLOv2 부터 학습 안정성 크게 향상. 모든 후속 YOLO 의 default.

### 정리 Y2.3: 3-Scale Prediction 의 AP_S 향상 mechanism

**명제**: YOLOv2 (single-scale) → YOLOv3 (3-scale) 의 COCO AP_S 가 약 +6–8 포인트.

**원인 분해**:
1. **Stride 8 feature**: 작은 object (16 px) 가 2×2 feature → adequate localization
2. **3-scale anchor 분배**: 작은 anchor 가 finer level 에 집중 → recall 향상
3. **Top-down lateral connection**: deep semantic 을 finer level 로 전파

YOLOv3 의 multi-scale 은 FPN 의 simplified version — top-down upsample + concat (FPN 의 1×1 lateral + add 와 비슷).

> 💡 **결과**: Single-scale 의 systematic 한계가 multi-scale 로 해결. 모든 modern detector 의 multi-scale 흐름.

### 정리 Y2.4: Sigmoid (Multi-Label) 의 정당성

**명제**: 한 box 가 여러 class 를 가질 수 있는 dataset (Open Images, multi-attribute) 에서 softmax 는 부적합.

**증명**: softmax $p = e^{z}/\sum e^{z}$ 는 $\sum p = 1$ — mutually exclusive. "person" + "wearing-hat" 같은 multi-label 은 표현 불가. Per-class sigmoid 는 각 class 가 independent → multi-label 자연. $\square$

> 💡 **함의**: COCO 같은 single-label dataset 에서도 sigmoid 가 약간 우위 — class 간 weak coupling 회피, training 안정.

## 💻 구현 검증

### 실험 1: k-Means Anchor Learning

```python
import torch

def iou_wh(box1, box2):
    """w, h 만의 IoU (center 정렬 가정)"""
    w1, h1 = box1.unbind(-1); w2, h2 = box2.unbind(-1)
    inter = torch.minimum(w1, w2) * torch.minimum(h1, h2)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union.clamp(1e-9)

def kmeans_anchors(boxes_wh, k=9, n_iter=100):
    """boxes_wh: (N, 2)"""
    N = boxes_wh.size(0)
    idx = torch.randperm(N)[:k]
    centroids = boxes_wh[idx].clone()
    for _ in range(n_iter):
        dist = 1 - iou_wh(boxes_wh[:, None], centroids[None])  # (N, k)
        assign = dist.argmin(dim=1)
        for j in range(k):
            mask = assign == j
            if mask.any():
                centroids[j] = boxes_wh[mask].mean(0)
    return centroids

# 가짜 GT box
torch.manual_seed(0)
gt_wh = torch.cat([
    torch.rand(300, 2) * 50 + 10,    # small
    torch.rand(200, 2) * 200 + 100,  # large
    torch.rand(100, 2) * torch.tensor([30, 100]) + torch.tensor([20, 50]),
], 0)
anchors = kmeans_anchors(gt_wh, k=9)
print("Learned 9 anchors (w, h):")
print(anchors)
```

### 실험 2: YOLOv2 Box Encoding/Decoding

```python
def yolov2_decode(t, anchor_wh, cell_xy, stride):
    """
    t: (4,) (t_x, t_y, t_w, t_h)
    anchor_wh: (2,)
    cell_xy: (2,) feature coord of cell
    stride: image / feature size ratio
    """
    bx = (torch.sigmoid(t[0]) + cell_xy[0]) * stride
    by = (torch.sigmoid(t[1]) + cell_xy[1]) * stride
    bw = anchor_wh[0] * torch.exp(t[2])
    bh = anchor_wh[1] * torch.exp(t[3])
    return torch.tensor([bx - bw/2, by - bh/2, bx + bw/2, by + bh/2])

t = torch.tensor([0.2, -0.5, 0.1, 0.3])
anc = torch.tensor([60., 40.])
print(yolov2_decode(t, anc, torch.tensor([6., 4.]), stride=32))
```

### 실험 3: 3-Scale Anchor Distribution

```python
# 9 anchor 를 area 순 정렬 후 3 scale 에 분배
def distribute_anchors(anchors_wh):
    areas = anchors_wh.prod(-1)
    order = areas.argsort()  # ascending
    sorted_anc = anchors_wh[order]
    stride8  = sorted_anc[0:3]   # smallest
    stride16 = sorted_anc[3:6]
    stride32 = sorted_anc[6:9]   # largest
    return stride8, stride16, stride32

s8, s16, s32 = distribute_anchors(anchors)
print(f"stride 8 (small): areas {s8.prod(-1).tolist()}")
print(f"stride 16 (mid):  areas {s16.prod(-1).tolist()}")
print(f"stride 32 (large):areas {s32.prod(-1).tolist()}")
```

### 실험 4: Sigmoid vs Softmax — Multi-Label Demo

```python
import torch.nn.functional as F

logits = torch.tensor([2.0, 1.5, -1.0, -2.0])  # 4 class
soft = F.softmax(logits, dim=-1)
sig  = torch.sigmoid(logits)
print(f"Softmax: {soft} (sum={soft.sum():.3f})")  # 1.0 (mutually exclusive)
print(f"Sigmoid: {sig} (sum={sig.sum():.3f})")    # > 1 (multi-label 가능)

# Multi-label dataset 에서 BCE
gt = torch.tensor([1., 1., 0., 0.])  # 2 class 동시 active
print(f"BCE loss (sigmoid): {F.binary_cross_entropy_with_logits(logits, gt):.4f}")
```

## 🔗 실전 활용

- **Ultralytics YOLOv5/v8**: YOLOv3 의 anchor + multi-scale + sigmoid 모두 계승
- **YOLOv4 (Bochkovskiy 2020)**: PANet (FPN+bottom-up), Mosaic augmentation 추가 — 다음 문서 (Ch3-05)
- **YOLOX (Ge 2021)**: anchor-free 변형 (FCOS 영감)
- **EfficientDet**: BiFPN + compound scaling, YOLOv3 의 multi-scale 영향
- **RTMDet (Lyu 2023)**: anchor-free, large-kernel depthwise — anchor 의존성 완전 제거

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **k-means anchor** | training set 분포 학습 | dataset shift 시 재학습 필요 |
| **9 anchor** | balanced choice | 더 많아도 marginal return |
| **Hard scale assignment** | size 별 single level | ambiguous size 의 box 처리 약함 |
| **Sigmoid noobj 처리** | $\lambda_{\text{noobj}}$ 여전히 필요 | Focal Loss (Ch3-04) 가 자동화 |
| **Anchor design burden** | 9 hyperparameter | anchor-free (Ch4) 가 제거 |

## 📌 핵심 정리

$$\boxed{\text{YOLOv2 box: } b_x = \sigma(t_x) + c_x, \quad b_w = p_w e^{t_w}}$$

$$\boxed{\text{k-means: } \min \sum_i (1 - \text{IoU}(b_i, c_{k_i}))}$$

| 변경 | 해결한 한계 |
|------|------------|
| **Anchor box** | per-cell B=2 한계 (→ B=9) |
| **k-means anchor** | dataset-specific scale prior |
| **Sigmoid center** | training instability |
| **Darknet-53 residual** | backbone capacity |
| **3-scale prediction** | small object (FPN-like) |
| **Sigmoid class** | multi-label 자연 처리 |

## 🤔 생각해볼 문제

### 문제 1 (기초): k-means 의 결과가 random init 에 의존

같은 GT 분포에서 random init 다르면 anchor 가 약간 다름. paper 에서는 어떻게 처리?

<details>
<summary>해설</summary>

여러 random init 을 실행 후 평균 IoU (모든 GT 와 가장 가까운 anchor 의 IoU 평균) 가 가장 큰 것을 선택. 보통 5–10 회 restart.

또는 k-means++ initialization (확률적으로 분포된 init) 사용 — paper 에서는 명시 안 됐지만 실용적으로 안정.

Modern (YOLOv5/v8) 은 k-means + genetic algorithm 으로 anchor 추가 미세조정.

</details>

### 문제 2 (심화): Anchor 9 개 vs 더 많이?

k=15, 30 으로 늘리면 어떤 효과? marginal return 의 saturation point?

<details>
<summary>해설</summary>

Average Best IoU (ABI) 측정:
- k=1: 0.55
- k=3: 0.62
- k=5: 0.66
- k=9: 0.70
- k=15: 0.71
- k=30: 0.72

**Saturation 약 k=9 부근**. 더 늘려도 marginal +0.01 ABI, 그러나 anchor 수 증가로 inference cost 증가. trade-off 의 sweet spot.

Modern detector (anchor-free) 는 anchor 자체를 제거 — saturation 의 본질적 해결.

</details>

### 문제 3 (논문 비평): YOLOv3 의 multi-scale 이 정말 FPN 과 동등한가?

YOLOv3 의 3-scale prediction 은 simple upsample + concat. Faster R-CNN+FPN 의 1×1 lateral + add 보다 단순. 어떤 trade-off?

<details>
<summary>해설</summary>

**YOLOv3 multi-scale (paper)**:
- Upsample + concat (channel 확장)
- 단순 구현, fast inference
- mAP 33 on COCO

**Faster R-CNN + FPN**:
- 1×1 lateral + add (channel 보존)
- Shared head across scales
- mAP 36 on COCO (ResNet-50 기준)

**결론**: YOLOv3 의 simpler multi-scale 은 detection-specific tuning 으로 대체. FPN 의 element-wise sum 이 cleaner 하지만 channel 처리에 따라 우위 미세함.

YOLOv4 부터는 PAN (FPN + bottom-up extra path) 채택 — FPN 의 영향 명시적.

</details>

---

<div align="center">

[◀ 이전](./01-yolov1.md) | [📚 README](../README.md) | [다음 ▶](./03-ssd.md)

</div>
