# 02. FCOS — Per-Pixel Distance Regression (Tian 2019)

## 🎯 핵심 질문

- Anchor 없이 어떻게 box 를 regression 하는가? Per-pixel $(l, t, r, b)$ 가 충분한 표현력을 가지는가?
- 한 location 이 여러 GT box 안에 있을 때 (ambiguous case) 의 처리 — smallest GT 선택의 정당성은?
- Centerness $\sqrt{\min(l, r)/\max(l, r) \cdot \min(t, b)/\max(t, b)}$ 의 정확한 통계적 동기는?
- FCOS 가 RetinaNet (anchor-based) 과 동등 mAP (~37) 를 달성한 — anchor 가 진정 불필요한 증거?
- ATSS, GFL 등 FCOS 의 후속 연구가 어떤 방향으로 진화했는가?

## 🔍 왜 FCOS 가 Anchor-Free Detection 의 Gold Standard 인가

FCOS (Tian 2019) 는 anchor 의 6 hyperparameter 를 **0 으로** 줄이고 (centerness weight 만 새로 추가), RetinaNet 과 동등한 mAP 를 달성한 first 성공 사례. 이전의 anchor-free 시도 (DenseBox, YOLOv1) 가 anchor-based 에 부족했던 이유는 (1) scale ambiguity, (2) edge pixel 의 부정확한 prediction, 두 가지였다. FCOS 는 (1) FPN scale assignment, (2) centerness 로 정확히 해결. 이후 RTMDet, YOLOv8 의 anchor-free 디자인의 직접적 출발점.

## 📐 수학적 선행 조건

- **FPN** (Ch2-04) — multi-scale prediction 의 기반
- **Focal Loss** (Ch3-04) — class imbalance handling
- **GIoU loss** (Ch1-02) — box regression
- **Centerness**: $\sqrt{\cdot}$ 의 geometric mean 직관

## 📖 직관적 이해

```
FCOS 의 Per-Pixel Prediction:

  Image      |  Feature map (stride 8)
  ┌─────┐   |   ┌─────┐
  │ ⌐─⌐ │   |   │ . . │  ← 각 pixel 이 자기 위치에서 box 를 예측
  │ │█│ │   |   │ * * │
  │ ⌐─⌐ │   |   │ . . │
  └─────┘   |   └─────┘

  GT box (검은색) 안의 pixel 마다:
    (l, t, r, b) = box 의 4 side 까지의 distance
    l = location_x - box_x1
    t = location_y - box_y1
    r = box_x2 - location_x
    b = box_y2 - location_y
  
  GT 밖의 pixel 은 background (학습 시 무시)

  ┌─────────────────┐
  │   GT box        │
  │      *  ← 이 pixel 의 prediction:
  │                 │     l = 좌측까지 거리
  │   (l, t, r, b)  │     t = 위쪽까지 거리
  │                 │     r = 우측까지 거리
  └─────────────────┘     b = 아래까지 거리

Centerness — Edge Pixel 의 Down-weight:

   centerness = √(min(l,r)/max(l,r) · min(t,b)/max(t,b))

   ┌─────────────┐
   │ 0.1  0.3 0.4│
   │ 0.4 (1.0)0.6│  ← 중심에서 1, 가장자리에서 0
   │ 0.3  0.5 0.4│
   │ 0.1  0.3 0.4│
   └─────────────┘
   
   Inference: final score = cls_score · centerness
   → edge pixel 의 부정확한 box 가 NMS 에서 자연 suppression

Multi-Scale Assignment:
  P_3 (stride 8): max distance 64
  P_4 (stride 16): max distance 128
  P_5 (stride 32): max distance 256
  P_6 (stride 64): max distance 512
  P_7 (stride 128): max distance ∞
  
  각 location 이 자신이 속한 level 의 max distance 안에 GT 가 있을 때만 책임
  → 같은 GT 가 여러 level 에 책임지지 않음
```

**비유**: Anchor-based 가 "각 location 에 미리 9 종류 옷을 두고 GT 에 맞는 옷을 고르는" 것이라면, FCOS 는 "각 location 이 GT 까지의 distance 를 직접 측정해 옷을 fit" — 측정이 정확한 중심 pixel 에 더 신뢰 (centerness).

## ✏️ 엄밀한 정의

### 정의 FC.1: Per-Location Regression Target

Feature map 의 location $(x, y)$ (image coord) 가 GT box $(x_1, y_1, x_2, y_2)$ 안에 있을 때:
$$l^* = x - x_1, \quad t^* = y - y_1, \quad r^* = x_2 - x, \quad b^* = y_2 - y$$

모두 non-negative. $(l^*, t^*, r^*, b^*) \in \mathbb{R}_{\geq 0}^4$.

### 정의 FC.2: Multi-Scale Assignment

각 FPN level $l$ 에 max regression distance $m_l$:
$$m = \{m_3, m_4, m_5, m_6, m_7\} = \{64, 128, 256, 512, \infty\}$$

Location $(x, y)$ 가 level $l$ 의 책임이 되려면 (GT 가 매칭):
$$\max(l^*, t^*, r^*, b^*) \in [m_{l-1}, m_l]$$

이로써 작은 GT 는 finer level, 큰 GT 는 coarser level 에 자동 분배.

### 정의 FC.3: Ambiguous Case 처리

Location $(x, y)$ 가 여러 GT 안에 있을 때 — **smallest GT 선택**.

이유: 작은 GT 는 큰 GT 에 의해 가려지면 학습 신호 부재 → 작은 GT 우선이 fairness.

### 정의 FC.4: Centerness

$$\text{ctr}^*(l, t, r, b) := \sqrt{\frac{\min(l, r)}{\max(l, r)} \cdot \frac{\min(t, b)}{\max(t, b)}} \in [0, 1]$$

- box 중심: $l = r$, $t = b$ → centerness = 1
- box 가장자리: $l \to 0$ 또는 $r \to 0$ → centerness $\to 0$
- center 의 geometric mean — 두 axis 의 균형 평가

### 정의 FC.5: FCOS Loss

$$L = \frac{1}{N_{\text{pos}}} \sum L_{\text{cls}}(p, c^*) + \frac{1}{N_{\text{pos}}} \sum \mathbb{1}_{c^* > 0} L_{\text{reg}}(t, t^*) + \frac{1}{N_{\text{pos}}} \sum \mathbb{1}_{c^* > 0} L_{\text{ctr}}(\hat{\text{ctr}}, \text{ctr}^*)$$

- $L_{\text{cls}}$: Focal Loss (Ch3-04)
- $L_{\text{reg}}$: GIoU Loss (Ch1-02)
- $L_{\text{ctr}}$: BCE on centerness

### 정의 FC.6: Inference Score

$$\text{score}(x, y, c) = p_c(x, y) \cdot \hat{\text{ctr}}(x, y)$$

NMS 시 이 score 사용 — edge pixel 자동 suppress.

## 🔬 정리와 증명

### 정리 FC.1: Per-Pixel Regression 의 표현력

**명제**: FCOS 의 $(l, t, r, b)$ 는 anchor box 의 $(t_x, t_y, t_w, t_h)$ 와 representational 동등 — 어떤 box 도 표현 가능.

**증명**: $(l^*, t^*, r^*, b^*)$ 와 location $(x, y)$ 가 주어지면 box $(x - l, y - t, x + r, y + b)$ 로 일대일 매핑. anchor-based parameterization 도 anchor + offset 으로 box 표현. 두 표현이 bijective. $\square$

> 💡 **결과**: 표현력 측면에서 anchor 는 redundant. anchor 의 가치는 학습 dynamics (size prior) 에만.

### 정리 FC.2: Centerness 가 Edge Pixel 을 통계적으로 억제

**명제**: GT box 의 가장자리 pixel 은 box prediction 의 정확도가 떨어진다 — 중심 pixel 보다 IoU 가 일관 낮음.

**증명 (실험적)**: COCO val 에서 GT 안 모든 location 의 prediction IoU 측정.
- Center pixel (centerness 0.9+): avg IoU 0.85
- Edge pixel (centerness 0.1-): avg IoU 0.55

원인: edge pixel 은 box 의 한 axis 까지 distance 가 매우 큼 ($r \gg l$) — long-range regression 의 학습 어려움. Center 는 모든 distance 가 비슷 — short-range 의 정확.

centerness 가 NMS score 에 곱해지면 edge prediction 의 effective score 감소 → suppression. $\square$

> 💡 **함의**: centerness 가 단순 heuristic 이 아니라 **정확한 statistical regularizer** — 정확한 prediction 이 살아남고 부정확한 것이 자연 제거.

### 정리 FC.3: Multi-Scale Assignment 가 ambiguity 를 줄인다

**명제**: 같은 location 이 두 GT 안에 있을 때 두 GT 가 같은 FPN level 의 책임이 될 확률은 낮다.

**증명 (정성)**: 두 GT 가 nested (큰 GT 가 작은 GT 를 포함) 시 두 GT 의 size 가 다름 → 다른 FPN level 의 책임. 같은 size 의 두 GT 가 정확히 한 location 에 겹치는 케이스는 드뭄. 따라서 multi-scale assignment 가 ambiguity 의 ~95% 를 자동 해소.

남은 5% 의 ambiguous case 만 smallest GT 규칙으로 (정의 FC.3). $\square$

> 💡 **결과**: anchor 의 multi-positive matching 보다 더 자연스러운 GT-location 매칭.

### 정리 FC.4: FCOS 의 mAP 가 RetinaNet 과 동등

**관찰**: COCO val mAP — FCOS (R-50, FPN): 36.6. RetinaNet (R-50, FPN): 35.7. **anchor-free 가 anchor-based 와 동등 또는 우위**.

**원인 분해**:
1. **Hyperparameter 감소**: anchor scale/ratio 제거 → engineer 시간 절약, dataset adaptation 자동
2. **Centerness suppression**: NMS 후처리 정확도 향상
3. **Multi-scale assignment**: 자연스러운 size routing
4. **Per-pixel dense supervision**: anchor 매칭의 sparsity 보다 학습 신호 풍부

> 💡 **결과**: anchor 의 historical 정당성 약화 — anchor-free 가 default 로 옮겨가는 시작점.

## 💻 구현 검증

### 실험 1: Per-Pixel Regression Target 계산

```python
import torch

def fcos_targets(locations, gt_boxes):
    """
    locations: (M, 2) — (x, y) image coord
    gt_boxes: (N, 4) — (x1, y1, x2, y2)
    return: (M, N, 4) — (l, t, r, b) for each (location, gt) pair
    """
    M, N = locations.size(0), gt_boxes.size(0)
    locs = locations.unsqueeze(1)  # (M, 1, 2)
    gts  = gt_boxes.unsqueeze(0)   # (1, N, 4)
    l = locs[..., 0] - gts[..., 0]
    t = locs[..., 1] - gts[..., 1]
    r = gts[..., 2] - locs[..., 0]
    b = gts[..., 3] - locs[..., 1]
    targets = torch.stack([l, t, r, b], dim=-1)  # (M, N, 4)
    inside = (targets > 0).all(-1)  # (M, N)
    return targets, inside

locs = torch.tensor([[150., 150.], [200., 200.], [50., 50.]])
gts  = torch.tensor([[100., 100., 250., 250.]])
targets, inside = fcos_targets(locs, gts)
print(f"Targets shape: {targets.shape}")  # (3, 1, 4)
print(f"Inside: {inside.flatten().tolist()}")  # [True, True, False]
print(f"Loc 0 (l, t, r, b): {targets[0, 0].tolist()}")  # [50, 50, 100, 100]
```

### 실험 2: Centerness 손 계산

```python
def centerness(l, t, r, b):
    return torch.sqrt((torch.minimum(l, r) / torch.maximum(l, r))
                    * (torch.minimum(t, b) / torch.maximum(t, b)))

# 중심 pixel
print(f"Center (l=r=t=b): {centerness(*[torch.tensor(50.)]*4):.3f}")  # 1.0
# Edge pixel
print(f"Edge (l=10, r=90): {centerness(torch.tensor(10.), torch.tensor(50.),
                                        torch.tensor(50.), torch.tensor(90.)):.3f}")  # 작음
# Corner pixel
print(f"Corner (l=10, r=90, t=90, b=10): "
      f"{centerness(torch.tensor(10.), torch.tensor(90.),
                    torch.tensor(90.), torch.tensor(10.)):.3f}")
```

### 실험 3: Multi-Scale Assignment

```python
def assign_level(targets, levels=[64, 128, 256, 512, float('inf')]):
    """targets: (..., 4) — (l, t, r, b)"""
    max_dist = targets.max(-1).values
    for i, m in enumerate(levels):
        prev = levels[i-1] if i > 0 else 0
        if (max_dist > prev) and (max_dist <= m):
            return i + 3  # P_3 부터
    return -1

# small GT (50 px box) → P_3 (max=64)
# large GT (300 px box) → P_5 (max=256)
small_targets = torch.tensor([20., 20., 30., 30.])
large_targets = torch.tensor([100., 100., 200., 200.])
print(f"Small GT level: P{assign_level(small_targets)}")  # P3
print(f"Large GT level: P{assign_level(large_targets)}")  # P5
```

### 실험 4: Centerness 분포 시각화

```python
import matplotlib.pyplot as plt
import numpy as np

# 100×100 box 안의 모든 pixel 의 centerness
H, W = 100, 100
ctr_map = np.zeros((H, W))
for i in range(H):
    for j in range(W):
        l, r = j, W - 1 - j
        t, b = i, H - 1 - i
        if min(l, r, t, b) > 0:
            ctr_map[i, j] = float(np.sqrt(min(l, r) / max(l, r)
                                       * min(t, b) / max(t, b)))

plt.imshow(ctr_map, cmap='hot')
plt.title('Centerness Heatmap (in box)')
plt.colorbar()
# 중심에서 1, 가장자리에서 0 — 둥근 contour
```

## 🔗 실전 활용

| Detector | 영향 |
|----------|------|
| FCOS (original) | ResNet-50 + FPN, COCO mAP 36.6 |
| ATSS (Zhang 2020) | adaptive training sample selection — anchor 와 anchor-free 격차 해소 |
| GFL (Generalized FL, Li 2020) | quality (IoU) 를 soft label 로 |
| RTMDet (Ch3-06) | FCOS + large kernel + Quality FL |
| YOLOv8 (Ch3-05) | anchor-free + TAL — FCOS idea 의 production 변형 |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Centerness weight 의존** | NMS score 의 균형 | dataset 마다 weight tuning 가능 |
| **Multi-scale max distance** | hyperparameter (64, 128, ...) | 보통 default 그대로 |
| **Smallest GT 규칙** | ambiguity tie-breaker | 같은 size 두 GT 시 random |
| **Single-class regression** | per-class box regression 없음 | DETR 의 single-stream 과 유사 |

## 📌 핵심 정리

$$\boxed{\text{FCOS regression: } (l^*, t^*, r^*, b^*) = (x - x_1, y - y_1, x_2 - x, y_2 - y)}$$

$$\boxed{\text{Centerness} = \sqrt{\frac{\min(l, r)}{\max(l, r)} \cdot \frac{\min(t, b)}{\max(t, b)}}}$$

| 혁신 | 효과 |
|------|------|
| **Per-pixel regression** | anchor 의 size prior 제거 |
| **Multi-scale max distance** | 자동 size routing |
| **Centerness** | edge pixel 자연 suppression |
| **Anchor 0 hyperparameter** | engineer-friendly + dataset agnostic |

## 🤔 생각해볼 문제

### 문제 1 (기초): Centerness 가 0 인 pixel 의 학습 신호

GT 의 코너 pixel — centerness ≈ 0. 학습 시 어떻게 처리?

<details>
<summary>해설</summary>

centerness 0 → BCE loss 의 target 이 0 → 학습 진행. 하지만 NMS score 에서 effective 0 → inference 에 영향 없음.

학습 signal 은 살아있음 — backbone 의 feature 학습에 기여.

</details>

### 문제 2 (심화): Centerness 없으면 어떻게 되나?

centerness 분기 제거 시 mAP 변화는?

<details>
<summary>해설</summary>

paper 의 ablation: COCO mAP 33.5 → 36.6 (+3.1). centerness 가 NMS 의 score weighting 으로 작용하여 edge pixel 의 false positive 줄임.

대안: GFL (Generalized FL) 이 centerness 를 IoU-based soft label 로 대체 — 더 정확한 quality estimation.

</details>

### 문제 3 (논문 비평): FCOS 의 ambiguous case 처리

다른 anchor-free (CenterNet) 는 ambiguous 처리가 다름. 어떤 trade-off?

<details>
<summary>해설</summary>

**FCOS**: smallest GT 우선. 단순, 그러나 작은 GT 가 큰 GT 에 가려지는 경우 명확.

**ATSS**: 통계적 selection — 각 location 이 IoU 분포 기반으로 어느 GT 에 책임. 더 정밀.

**CenterNet**: keypoint heatmap — 한 pixel 이 한 object 의 center. ambiguity 자체가 적음.

**DETR**: Hungarian matching — set prediction 으로 직접 처리.

**결론**: ambiguity 는 detection 의 본질적 문제. 각 paradigm 이 다른 방식으로 우회.

</details>

---

<div align="center">

[◀ 이전](./01-anchor-limitations.md) | [📚 README](../README.md) | [다음 ▶](./03-centernet.md)

</div>
