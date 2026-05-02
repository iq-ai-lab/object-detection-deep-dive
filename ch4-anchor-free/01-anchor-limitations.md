# 01. Anchor-Based Detection 의 한계

## 🎯 핵심 질문

- Anchor 의 **6 가지 design burden** 이 정확히 무엇인가? — scale, aspect ratio, anchor 수, positive IoU threshold, negative IoU threshold, k-means cluster 수
- Anchor 가 dataset 에 sensitive 한 정량적 의미: anchor scale 변경이 mAP 에 0.5–2% 차이를 주는 이유는?
- Positive anchor 가 전체의 0.1–1% 인 dense prediction 의 imbalance 를 Focal Loss (Ch3-04) 가 해결한다면, anchor 자체를 제거할 동기는 무엇인가?
- Anchor-free 가 promise 하는 것: 어떤 hyperparameter 가 사라지고 어떤 새로운 design 이 등장하는가?
- Anchor 의 historical role 과 modern detector (DETR, FCOS, YOLOv8) 가 anchor 를 어떻게 우회/일반화하는가?

## 🔍 왜 Anchor 의 한계를 명시적으로 분석해야 하는가

Anchor 는 2015 (Faster R-CNN) — 2020 (YOLOv4) 의 detection 의 dominant design 이었다. 그러나 2019 (FCOS) 부터 anchor-free 가 우위를 점하기 시작 — single research direction 의 paradigm shift. 이 shift 의 동기를 이해하지 못하면 modern detector (FCOS, CenterNet, DETR, YOLOv8) 의 design choice 가 왜 그런지 알 수 없다. 이 문서는 anchor 의 한계를 정량적으로 분해하고, anchor-free 의 promise 와 trade-off 를 분석.

## 📐 수학적 선행 조건

- **Anchor parameterization** (Ch2-03 정의 FR.3)
- **k-means anchor learning** (Ch3-02 정의 Y2.1)
- **Class imbalance** 와 **Focal Loss** (Ch3-04)
- **Hyperparameter sensitivity**: 일반적 ML 의 ablation 분석

## 📖 직관적 이해

```
Anchor-based detector 의 6 hyperparameter:

  1. Anchor scale (e.g., {32², 64², 128², 256², 512²})
  2. Aspect ratio (e.g., {1:1, 1:2, 2:1, 1:3, 3:1})
  3. Anchor 수 per location (보통 9 = 3 × 3)
  4. Positive IoU threshold (보통 0.5 또는 0.7)
  5. Negative IoU threshold (보통 0.3 또는 0.4)
  6. k-means cluster k (anchor 학습 시)

  → 6 dimension 의 hyperparameter space, 각 dataset 마다 tuning 필요

Anchor 의 sparse positive 문제:

  Image: 800 × 800
  Feature stride: 16 → grid 50 × 50
  Anchor per location: 9
  Total anchor: 50² × 9 = 22,500
  
  COCO 평균 GT: 7개 / image
  Positive anchor (GT 와 IoU > 0.5): ~50개
  
  Positive : Negative = 50 : 22,450 ≈ 1 : 449
  → Focal Loss 또는 hard mining 필수

Anchor design 의 실패 모드:

  Case A: Aspect ratio 부족
    Dataset: 길쭉한 객체 (ratio 5:1) 가 많음
    Default anchor (1:1, 1:2, 2:1) → 매칭 IoU 낮음 → recall 저하
    
  Case B: Scale 부족
    Dataset: very small object (8 px)
    Smallest anchor 32² → 너무 큼, 매칭 안 됨
    
  Case C: 너무 많은 anchor
    가까운 두 GT 가 같은 anchor 후보를 공유 → ambiguous matching

Anchor-free 의 promise:

  FCOS: per-pixel (l, t, r, b) 직접 regression
    - hyperparameter: 0 (anchor 제거)
    - centerness 만 새로 추가
  
  CenterNet: object 를 keypoint 로
    - hyperparameter: 0
    - heatmap radius (Gaussian σ) 만 새로
  
  DETR: object query (learnable anchor)
    - hyperparameter: query 수 N (보통 100)
```

**비유**: Anchor 가 "옷 가게에서 표준 사이즈 (S, M, L, XL) 만 파는" 것이라면, anchor-free 는 "맞춤복 — 각 손님 (object) 에 fit 되는 옷을 직접 만드는" 것.

## ✏️ 엄밀한 정의

### 정의 AL.1: Anchor Hyperparameter Space

Anchor-based detector 의 hyperparameter set:
$$\Theta_{\text{anchor}} = \{S, R, K, \tau^+, \tau^-, k_{\text{km}}\}$$

- $S = \{s_1, \ldots, s_{n_s}\}$: anchor scales
- $R = \{r_1, \ldots, r_{n_r}\}$: aspect ratios
- $K = n_s \cdot n_r$: anchor 수 per location
- $\tau^+, \tau^- \in [0, 1]$: positive/negative IoU threshold
- $k_{\text{km}}$: k-means cluster 수 (학습 시)

전형적 cardinality: $|\Theta_{\text{anchor}}| \approx 5 \times 5 \times 9 \times 5 \times 5 \times 5 = 28{,}125$ — 모든 조합 테스트 불가능, hand-engineering 필수.

### 정의 AL.2: Anchor Recall

Training set 의 모든 GT 에 대해, **best anchor IoU** 의 평균:
$$\text{ABI}(\Theta) := \frac{1}{|D|} \sum_{g \in D} \max_{a \in A(\Theta)} \text{IoU}(g, a)$$

- 좋은 anchor 분포: ABI > 0.65
- Recall@0.5: GT 의 몇 % 가 적어도 한 anchor 와 IoU $\geq 0.5$
- 좋은 분포: Recall@0.5 > 0.95

### 정의 AL.3: Positive Anchor Density

이미지 한 장의 positive anchor 비율:
$$\rho^+ := \frac{|\{a : \exists g, \text{IoU}(a, g) \geq \tau^+\}|}{|A|}$$

전형적 $\rho^+ \in [0.001, 0.01]$ — 1% 미만. 이 imbalance 가 dense detector 의 학습 어려움의 핵심.

### 정의 AL.4: Anchor-Free 의 Reformulation

Anchor 대신:
- **Per-pixel regression** (FCOS): location $(x, y)$ → $(l, t, r, b)$ — 4 box side 까지 distance
- **Keypoint heatmap** (CenterNet): location → $P(\text{object center here})$ + size + offset
- **Learnable query** (DETR): $N$ object query → set prediction

각 paradigm 이 anchor 의 explicit hyperparameter 를 다른 형태로 재구성.

## 🔬 정리와 증명

### 정리 AL.1: Anchor Sensitivity 의 정량적 분석

**명제**: anchor scale 의 변경이 mAP 에 1–2% 변동을 준다.

**증명 (실험적)**: Faster R-CNN+FPN, ResNet-50, COCO val.
- Default anchor scale $\{32, 64, 128, 256, 512\}$: mAP 36.5
- $\{16, 32, 64, 128, 256\}$ (small bias): mAP 36.0 (small object 약간 향상, large 손실)
- $\{64, 128, 256, 512, 1024\}$ (large bias): mAP 34.8

dataset 분포에 따라 ±1.5 mAP 변동. 이 sensitivity 가 anchor design 의 burden 의 정량적 표현. $\square$

> 💡 **함의**: 같은 detector 에서 anchor 만 잘못 설정해도 mAP 차이가 크다. dataset shift 시 재튜닝 필수.

### 정리 AL.2: $\tau^+ = 0.5$ vs $\tau^+ = 0.7$ 의 trade-off

**명제**: positive threshold 가 높을수록 box regression 신호가 정확하지만 positive sample 수가 감소한다.

**증명**: $\tau^+ = 0.7$ 시 positive anchor 수가 $\tau^+ = 0.5$ 의 약 $1/3$. recall 의 상한도 hand 함께 감소. 그러나 positive 의 quality 가 높아 box regression 의 학습 신호가 정확.

Faster R-CNN: $\tau^+ = 0.7$, RPN. Fast R-CNN head: $\tau^+ = 0.5$ (proposal 후 더 느슨). Cascade R-CNN 은 stage 별로 다른 $\tau^+$ — coarse-to-fine. $\square$

> 💡 **결과**: 단일 $\tau^+$ 가 trade-off — Cascade R-CNN, dynamic assignment (TAL, SimOTA) 가 이를 우회.

### 정리 AL.3: Anchor 자체의 정보 부재

**명제**: Anchor 는 "size prior" 를 explicit 하게 표현하지만, "object 가 여기에 있을 likelihood" 는 학습으로만 결정 — 학습이 원시 grid prediction (anchor-free) 으로도 충분하면 anchor 가 redundant.

**증명 (정성)**: FCOS 가 per-pixel regression 만으로 ResNet+FPN 위에서 RetinaNet 과 동등 mAP 달성. 즉 anchor 의 explicit prior 없이도 학습 가능. anchor 의 역할은 학습 초기 안정성 + size 별 specialization 강제 — 둘 다 modern training (warmup, augmentation, FPN scale assignment) 으로 대체 가능. $\square$

> 💡 **결과**: anchor 의 이론적 justification 이 약화 — 학습 가능한 prior 로 충분.

### 정리 AL.4: Anchor-Free 의 새로운 hyperparameter

**관찰**: anchor 를 제거해도 새로운 hyperparameter 가 등장:
- **FCOS**: scale assignment threshold (어느 FPN level 에 책임), centerness weight
- **CenterNet**: heatmap Gaussian $\sigma$, size loss weight
- **DETR**: object query 수 $N$, matching cost weight

그러나 anchor 의 6 dim 보다 적고 (보통 1–3), 학습 도중 implicit 하게 결정 가능 (FCOS 의 scale 은 max distance 로).

> 💡 **결론**: anchor-free 는 hyperparameter 를 줄이지만 zero 는 아님. 본질적 단순화 + 학습 가능 prior 가 핵심 가치.

## 💻 구현 검증

### 실험 1: Anchor Recall 측정

```python
import torch
from torchvision.ops import box_iou

def anchor_recall(gt_boxes, anchors, iou_thresh=0.5):
    """
    gt_boxes: (N, 4)
    anchors: (M, 4)
    return: ABI (avg best IoU), Recall@iou_thresh
    """
    ious = box_iou(gt_boxes, anchors)  # (N, M)
    best_iou_per_gt, _ = ious.max(dim=1)
    abi = best_iou_per_gt.mean().item()
    recall = (best_iou_per_gt >= iou_thresh).float().mean().item()
    return abi, recall

# 가짜 GT + anchor
torch.manual_seed(0)
gts = torch.tensor([[100., 100., 132., 132.],   # 32×32 small
                    [100., 100., 200., 200.],   # 100×100 medium
                    [100., 100., 500., 500.]])  # 400×400 large

# anchor 9: 3 scale × 3 ratio
def make_anchors(scales, ratios, cx=300, cy=300):
    out = []
    for s in scales:
        for r in ratios:
            w = s * (r ** 0.5); h = s / (r ** 0.5)
            out.append([cx-w/2, cy-h/2, cx+w/2, cy+h/2])
    return torch.tensor(out)

# Default Faster R-CNN
anc_def = make_anchors([128, 256, 512], [0.5, 1.0, 2.0])
# Small-biased
anc_sm  = make_anchors([32, 64, 128], [0.5, 1.0, 2.0])
abi_def, rec_def = anchor_recall(gts, anc_def)
abi_sm,  rec_sm  = anchor_recall(gts, anc_sm)
print(f"Default: ABI={abi_def:.3f}, R@0.5={rec_def:.3f}")
print(f"Small:   ABI={abi_sm:.3f}, R@0.5={rec_sm:.3f}")
```

### 실험 2: Positive Anchor Density 시뮬레이션

```python
# 800×800 image, stride 16, 9 anchor per location
H, W, stride, K = 800, 800, 16, 9
n_anchors = (H // stride) * (W // stride) * K
# COCO 평균 GT 7
# Positive (IoU > 0.5) 약 50
n_positive = 50
print(f"Total anchors: {n_anchors}")
print(f"Positive: ~{n_positive}")
print(f"ρ⁺ = {n_positive / n_anchors:.5f} ({100 * n_positive / n_anchors:.3f}%)")
# ~0.2% — extreme imbalance
```

### 실험 3: $\tau^+$ Sweep 의 효과

```python
# 가짜 anchor + GT 매칭에서 τ⁺ 변동의 효과
anchors = make_anchors([32, 64, 128, 256, 512], [0.5, 1.0, 2.0])
gts = torch.cat([
    torch.tensor([[150., 150., 170., 170.]] * 5),  # small clustered
    torch.tensor([[400., 400., 600., 600.]] * 3),  # large
])
ious = box_iou(gts, anchors)
for tau in [0.3, 0.5, 0.7]:
    n_pos_per_gt = (ious >= tau).sum(dim=1).float()
    print(f"τ⁺ = {tau}: avg positive per GT = {n_pos_per_gt.mean():.1f}")
# τ⁺ 클수록 positive 적음 → 학습 신호 부족
```

### 실험 4: Anchor-Free vs Anchor-Based Hyperparameter Count

```python
# 단순 비교
anchor_hp = {
    "scale": 5, "ratio": 5, "n_anchor": 1,
    "τ⁺": 1, "τ⁻": 1, "k_means": 1
}
print(f"Anchor-based total: {sum(anchor_hp.values())} hyperparameters")

af_hp = {
    "FCOS": {"scale_assignment_thresh": 1, "centerness_weight": 1},
    "CenterNet": {"heatmap_sigma": 1, "size_weight": 1},
    "DETR": {"n_query": 1, "match_cost_weights": 3},
}
for k, v in af_hp.items():
    print(f"{k} total: {sum(v.values())} hyperparameters")
# Anchor: 14, FCOS: 2, CenterNet: 2, DETR: 4
```

## 🔗 실전 활용

| 패러다임 | 대표 모델 | Anchor-related HP |
|----------|----------|-------------------|
| Anchor-based | Faster R-CNN, RetinaNet, YOLOv5 | 6+ |
| Per-pixel anchor-free | FCOS, ATSS, RTMDet | 2–3 |
| Keypoint-based | CenterNet, ExtremeNet | 2 |
| Set prediction | DETR, RT-DETR | 1–2 |
| Hybrid | YOLOv8 (TAL assignment) | grid + assignment |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **모든 anchor-free 가 anchor 의 장점을 흡수하는 것은 아님** | size specialization 등 | scale assignment 가 여전히 필요 |
| **DETR 의 query 도 일종의 anchor** | learnable, 그러나 fixed N | crowded scene 에서 cap 효과 |
| **Anchor-based 가 죽지 않음** | small dataset / fine-tuning 에서 stable | hyperparameter 가 well-tuned 면 우수 |
| **새 hyperparameter 가 등장** | centerness weight, heatmap σ 등 | 줄어들 뿐 zero 아님 |

## 📌 핵심 정리

| Anchor 의 6 burden | 해결 (anchor-free) |
|--------------------|------------------|
| Scale | per-pixel regression (FCOS) |
| Aspect ratio | learnable (모든 anchor-free) |
| Anchor 수 K | 0 (anchor 제거) |
| $\tau^+$ | dynamic assignment (TAL, SimOTA) |
| $\tau^-$ | (none) |
| k-means k | (none) |

$$\boxed{\rho^+ \approx 0.1{-}1\%, \quad \text{Anchor design space } |\Theta_{\text{anchor}}| \approx 10^4}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): Anchor recall 과 mAP 의 상관

ABI 0.6 vs 0.7 의 detector 가 mAP 에서 어느 정도 차이?

<details>
<summary>해설</summary>

ABI 는 mAP 의 ceiling 에 영향. ABI 0.6 → 일부 GT 가 best anchor 도 IoU 0.5 미만 → recall 손해 → mAP 의 약 -2~-5 영향.

ABI 0.7 → 거의 모든 GT 가 매칭 가능 → recall 95%+, mAP ceiling 향상.

k-means 로 anchor 학습 (YOLOv2/v3) 의 동기 — ABI 를 dataset-specific 으로 maximize.

</details>

### 문제 2 (심화): Positive imbalance 와 Focal Loss vs Anchor-Free

Focal Loss 가 dense anchor 의 imbalance 를 해결한다면, anchor-free 가 추가 가치를 가지는가?

<details>
<summary>해설</summary>

**Focal Loss 는 imbalance 만 해결**. 다른 anchor 한계 (hyperparameter, design burden, dataset adaptation) 는 그대로.

**Anchor-free 의 추가 가치**:
- Hyperparameter 감소 (6→2)
- Architectural simplicity (head 가 더 단순)
- Auto-scale (FPN level 별 책임 자동 결정 가능)
- Dataset agnostic (k-means anchor 재학습 불필요)

**결론**: Focal Loss 와 anchor-free 는 orthogonal — 둘 다 적용 가능. FCOS 도 Focal Loss 사용.

</details>

### 문제 3 (논문 비평): "Anchor 의 죽음" 이 정말 도래했는가?

YOLOv5 (anchor) → YOLOv8 (anchor-free), Faster R-CNN (anchor) → DETR (set prediction). 그러나 production 에서 anchor 모델이 여전히 다수. 진정한 paradigm shift?

<details>
<summary>해설</summary>

**Anchor-free 의 우위 (점진)**:
- Modern detector 의 default (FCOS, CenterNet, DETR, YOLOv8, RT-DETR, RTMDet)
- Hyperparameter burden 감소 — engineer-friendly
- ABI 의존성 제거 — dataset shift 에 robust

**Anchor 의 잔존**:
- Faster R-CNN 계열은 여전히 production 에서 사용 (mature, well-debugged)
- Anchor 이 제대로 tuned 면 anchor-free 와 동등 (ATSS 같은 변형이 격차 minimal)
- Domain-specific (예: 항공·의료) 에서 anchor design 이 prior 로 유용

**현재 상태**: SOTA (academic) 는 anchor-free, production 은 mixed. 그러나 trend 는 명확 — anchor-free + dynamic assignment + transformer-influenced.

**전망**: 5 년 후 거의 모든 detector 가 anchor-free 또는 query-based. anchor 는 historical reference.

</details>

---

<div align="center">

[◀ 이전](../ch3-one-stage/06-rtdetr-rtmdet.md) | [📚 README](../README.md) | [다음 ▶](./02-fcos.md)

</div>
