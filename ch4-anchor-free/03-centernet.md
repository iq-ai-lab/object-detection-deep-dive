# 03. CenterNet — Object as Keypoint (Zhou 2019)

## 🎯 핵심 질문

- "Object 를 center point 로 표현" 의 정확한 의미와, 그것이 detection 을 어떻게 keypoint detection 으로 환원하는가?
- Heatmap prediction 의 Gaussian splat 이 왜 hard one-hot 보다 학습 안정적인가?
- Offset + size regression 이 stride 의 quantization error 와 box dimension 을 어떻게 분리하는가?
- Heatmap peak detection 이 NMS 를 거의 불필요하게 만드는 mechanism?
- CenterNet 이 keypoint, pose, 3D detection 까지 일반화 가능한 framework 인 이유?

## 🔍 왜 CenterNet 이 Detection 을 Keypoint Problem 으로 재정의했는가

CenterNet (Zhou 2019) 은 detection 을 **per-object center keypoint heatmap + size regression** 으로 환원. NMS 가 거의 불필요 (peak detection 자체가 local maximum 추출), single-pass + lightweight, multi-task (pose, 3D, tracking) 일반화 가능. FCOS (per-pixel regression) 와 함께 anchor-free 의 두 갈래를 형성하며, 이후 YOLOv5/v8 의 grid-based representation 의 prequel 이기도. 단순함에도 COCO mAP 42 (DLA-34 backbone) — 상당한 정확도.

## 📐 수학적 선행 조건

- **Keypoint detection**: pose estimation 의 heatmap-based localization
- **Gaussian heatmap**: $G_\sigma(x, y) = \exp(-((x-x_0)^2 + (y-y_0)^2)/(2\sigma^2))$
- **Focal Loss variant** (Ch3-04)
- **L1 / Smooth-L1 regression** (Ch2-02)
- **Stride / spatial quantization** (Ch2-02)

## 📖 직관적 이해

```
CenterNet Pipeline:

  Image
    ↓
  Backbone (ResNet, DLA, Hourglass)
    ↓
  Feature map (stride 4, e.g., 128×128 from 512×512 image)
    ↓
  3 prediction heads:
  
  1. Heatmap Y ∈ [0,1]^{H×W×K}
       각 class k 의 center 가 어디 있나
       
  2. Offset O ∈ ℝ^{H×W×2}
       heatmap peak 의 sub-pixel offset (stride quantization 보정)
       
  3. Size S ∈ ℝ^{H×W×2}
       그 위치의 box (w, h)

GT Heatmap 생성:
  
  GT object center (cx, cy) → feature coord (cx/s, cy/s)
  주변 픽셀에 Gaussian splat:
  
   class=k 의 channel:
   
      .   . .  .  .  .  .
      . .   .9 .8 .9 .  .   ← 중심에서 1
      .  .8  1  1  1 .8 .
      . .   .9 .8 .9 .  .   ← 멀어질수록 작음
      .   . .  .  .  .  .
   
   σ 는 box size 에 비례 (큰 box 는 더 wide Gaussian)

Inference:
  
  1. Heatmap 에서 local max (3×3 max pool 비교) 추출
  2. Top-K (보통 100) by score
  3. 각 peak 의 (offset, size) 로 box 복원:
     box_center = (px * stride + offset_x, py * stride + offset_y)
     box_w, box_h = size head 출력
  4. Score = heatmap value
  
  → NMS 가 거의 불필요 (peak 가 자체 sparse)

Training Loss:
  L = L_heatmap (focal-like on heatmap)
    + λ_off · L_offset (L1 on positive)
    + λ_size · L_size (L1 on positive)
```

**비유**: Object detection 을 "사진에서 동그라미 점 찍기" 로 바꿔 생각. 각 object 의 위치만 찍고, 그 점 옆에 box 크기를 적어두는 방식. NMS 가 자동 — 가까운 점 두 개는 그냥 서로 다른 object.

## ✏️ 엄밀한 정의

### 정의 CN.1: Center Heatmap

class $k$ 의 GT center heatmap $Y \in [0, 1]^{H \times W}$:
$$Y(x, y) = \exp\left(-\frac{(x - p_x^k)^2 + (y - p_y^k)^2}{2 \sigma_p^2}\right)$$

여기서 $(p_x^k, p_y^k)$ 는 class $k$ object 의 feature-coord center, $\sigma_p$ 는 box size 의존 (큰 box 는 더 wide).

여러 GT 가 있으면 element-wise max.

### 정의 CN.2: Adaptive $\sigma$

box size 에 비례:
$$\sigma_p = \max(0, r_{\text{box}} / 3)$$

$r_{\text{box}}$ 는 IoU 0.7 을 만족하는 두 box 의 max overlap distance — heuristic 으로 계산.

### 정의 CN.3: Heatmap Loss (Focal Variant)

각 픽셀:
$$L_{\text{hm}} = -\frac{1}{N} \sum_{x, y, c} \begin{cases}
(1 - \hat Y_{xyc})^\alpha \log \hat Y_{xyc} & Y_{xyc} = 1 \\
(1 - Y_{xyc})^\beta \hat Y_{xyc}^\alpha \log(1 - \hat Y_{xyc}) & \text{otherwise}
\end{cases}$$

paper: $\alpha = 2, \beta = 4$. Focal Loss 의 변형 — Gaussian 의 soft label 을 활용.

### 정의 CN.4: Offset Regression

$$O \in \mathbb{R}^{H \times W \times 2}, \quad O(p_x, p_y) = \left(\frac{c_x}{s} - \lfloor \frac{c_x}{s} \rfloor, \frac{c_y}{s} - \lfloor \frac{c_y}{s} \rfloor\right)$$

stride $s$ (e.g. 4) 로 인한 sub-pixel quantization error 보정. L1 loss on positive only.

### 정의 CN.5: Size Regression

$$S(p_x, p_y) = (w, h) \quad \text{(image coord)}$$

L1 loss, weight $\lambda_{\text{size}} = 0.1$ (paper).

### 정의 CN.6: Inference Algorithm

1. 각 class channel $\hat Y_c$ 에서 3×3 max-pool 후 자기 자신과 동일한 location 만 keep (local max)
2. Top-100 by score (모든 class 합쳐)
3. 각 peak $(p_x, p_y, c)$ 의 (offset, size) 로:
   - $c_x = (p_x + O_x) \cdot s$, $c_y = (p_y + O_y) \cdot s$
   - $w, h$ = $S(p_x, p_y)$
4. Score = $\hat Y_{p_x p_y c}$, NMS optional

## 🔬 정리와 증명

### 정리 CN.1: Local Max Detection 이 NMS 의 대체

**명제**: heatmap 의 local maximum 추출은 IoU-based NMS 와 거의 동등한 효과를 갖는다 (CenterNet 의 paper claim).

**증명 (정성)**: GT 가 두 object 가 가까이 있을 때:
- Heatmap 에 두 Gaussian peak — 두 local max
- 두 peak 가 충분히 가까우면 (object size 와 비교) 한 valley 가 두 peak 를 분리
- 3×3 max pool 비교로 두 peak 모두 추출

NMS 의 IoU threshold 와 달리 이는 spatial separation 만 고려 → object 의 size 와 무관한 separation. Crowded scene 에서 NMS 의 false suppression 회피. $\square$

> 💡 **결과**: paper 는 "no NMS" claim 이지만 실제로는 weak NMS 를 옵션으로. 대부분 케이스에서 local max 만으로 충분.

### 정리 CN.2: Gaussian Heatmap 이 Hard Label 보다 학습 안정

**명제**: GT center 한 픽셀만 1, 나머지 0 의 hard label 보다 Gaussian splat 이 더 안정적인 gradient 를 제공한다.

**증명 (정성)**: hard one-hot:
- 인접 픽셀 (예: 1 px 옆) 도 negative → 학습 도중 overshooting 가능
- $H \cdot W$ 픽셀 중 단 1 픽셀이 positive → extreme imbalance
- 학습 초기 prediction 의 small error 가 large loss

Gaussian splat:
- 인접 픽셀이 high target (~0.9) → smooth target landscape
- effective positive area 확장 → 학습 신호 증가
- ground truth 의 spatial uncertainty 표현 (정확한 1-px center 는 사실 노이즈)

$\square$

> 💡 **결과**: keypoint detection 의 표준 — pose estimation, segmentation 의 boundary heatmap 도 동일.

### 정리 CN.3: Offset 이 Stride Quantization 을 정확히 보상

**명제**: stride $s = 4$ 의 backbone 에서 sub-pixel center 정보를 offset 으로 0.5 px 정확도로 회복.

**증명**: feature coord $(p_x, p_y) = (\lfloor c_x / s \rfloor, \lfloor c_y / s \rfloor)$. 정수.
$\text{offset} = (c_x/s - p_x, c_y/s - p_y) \in [0, 1)^2$.
복원: $c_x = (p_x + O_x) \cdot s$ — 정확히 원본 (continuous regression 가정 시).

학습 시 offset L1 loss 가 sub-pixel 정확도로 수렴. $\square$

> 💡 **함의**: stride 4 의 finer feature map + offset 로 SOTA 가능. RoI Align (Mask R-CNN, Ch2-05) 의 sub-pixel 정확도와 같은 idea, 다른 적용.

### 정리 CN.4: CenterNet 의 multi-task 일반화

**관찰**: CenterNet 은 추가 head 만으로 다양한 task 통합:
- **3D detection**: depth + dimension head
- **Pose estimation**: keypoint heatmap + offset
- **Tracking**: previous frame embedding head

**원인**: object 를 center point 로 reduce 하면, 그 point 에서 어떤 attribute 든 regression 가능. R-CNN 의 RoI 기반 접근은 RoI Pool 의 fixed size 가 limitation, CenterNet 은 single point 에서 모든 attribute. $\square$

> 💡 **함의**: CenterNet 이후 keypoint-based detection 이 multi-task 의 표준 — Detic, Co-DETR 의 일부 design 도 이 영향.

## 💻 구현 검증

### 실험 1: Gaussian Heatmap 생성

```python
import torch
import numpy as np

def generate_heatmap(cx, cy, sigma, H, W):
    """단일 GT 의 heatmap"""
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    return torch.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))

H, W = 64, 64
hm = generate_heatmap(32, 32, sigma=3, H=H, W=W)
# 시각화 시 둥근 Gaussian peak

# 여러 GT 의 element-wise max
hm1 = generate_heatmap(20, 20, 3, H, W)
hm2 = generate_heatmap(45, 45, 5, H, W)
hm_combined = torch.maximum(hm1, hm2)
print(f"Peak at (20,20): {hm_combined[20, 20]:.3f}")
print(f"Peak at (45,45): {hm_combined[45, 45]:.3f}")
```

### 실험 2: Adaptive σ — Box Size 의존

```python
def adaptive_sigma(box_w, box_h, iou_thresh=0.7):
    """box size 에 비례한 σ — paper 의 heuristic"""
    # 두 box 가 IoU >= iou_thresh 가 되려면 center 가 얼마나 가까워야 하나
    a = 1
    b = -(box_w + box_h)
    c = box_w * box_h * (1 - iou_thresh) / (1 + iou_thresh)
    discriminant = b**2 - 4*a*c
    if discriminant < 0:
        return 1
    r = (-b + (discriminant)**0.5) / (2*a)
    return max(0, r / 3)

print(f"Small box (50x50): σ = {adaptive_sigma(50, 50):.2f}")
print(f"Medium (200x200):  σ = {adaptive_sigma(200, 200):.2f}")
print(f"Large (500x500):   σ = {adaptive_sigma(500, 500):.2f}")
```

### 실험 3: Local Max Peak Detection

```python
import torch.nn.functional as F

def heatmap_peaks(hm, top_k=100, kernel=3):
    """local max + top-k"""
    # 3×3 max pool
    pad = kernel // 2
    pooled = F.max_pool2d(hm, kernel_size=kernel, stride=1, padding=pad)
    keep = (hm == pooled).float()
    hm_kept = hm * keep
    # Top-K
    flat = hm_kept.view(-1)
    scores, idx = flat.topk(top_k)
    return scores, idx

# 두 peak 의 toy heatmap
hm = generate_heatmap(20, 20, 3, 64, 64) + generate_heatmap(45, 45, 5, 64, 64)
hm = hm.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
scores, idx = heatmap_peaks(hm, top_k=10)
print(f"Top scores: {scores[0, 0, :5]}")
# 두 peak 가 top-2 에 있어야 함
```

### 실험 4: Heatmap Focal Loss 손 구현

```python
def heatmap_focal_loss(pred, gt, alpha=2.0, beta=4.0):
    """
    pred, gt: (B, K, H, W), values in [0, 1]
    """
    pos_mask = (gt == 1).float()
    neg_mask = (gt < 1).float()
    
    pos_loss = -(1 - pred).pow(alpha) * torch.log(pred.clamp(min=1e-9)) * pos_mask
    neg_loss = -(1 - gt).pow(beta) * pred.pow(alpha) * \
               torch.log((1 - pred).clamp(min=1e-9)) * neg_mask
    
    n_pos = pos_mask.sum().clamp(min=1)
    return (pos_loss.sum() + neg_loss.sum()) / n_pos

pred = torch.rand(1, 80, 64, 64).clamp(0.01, 0.99)
gt = torch.zeros(1, 80, 64, 64); gt[0, 5, 32, 32] = 1.0
print(f"Loss: {heatmap_focal_loss(pred, gt):.4f}")
```

## 🔗 실전 활용

| Application | CenterNet variant |
|-------------|-------------------|
| 2D detection | original (Zhou 2019) |
| 3D detection | CenterNet3D (depth + dim head) |
| Pose estimation | keypoint heatmap + offset |
| Multi-object tracking | CenterTrack — temporal embedding |
| Lane detection | CenterLane |
| Text detection | CenterNet + corner regression |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **단일 center 가정** | 한 object = 한 center | crowded 시 가까운 두 object 의 peak 가 합쳐질 위험 |
| **Adaptive σ 의 heuristic** | 약간의 hyperparameter | 대부분 robust |
| **Box size 의 단일 prediction** | per-class size 안 함 | class-agnostic size |
| **NMS 보조** | weak NMS 가 여전히 유용 (crowded) | optional |
| **MAP@.75 약점** | center 정확하지만 box size 정확도 약 | DETR 변형보다 약 |

## 📌 핵심 정리

$$\boxed{\text{Heatmap: } Y(x,y) = \exp\left(-\frac{\|(x,y) - p\|^2}{2\sigma^2}\right)}$$

$$\boxed{\text{Inference: peak detection (3×3 max-pool) + top-K + offset/size head}}$$

| 혁신 | 효과 |
|------|------|
| **Object as point** | detection 을 keypoint 문제로 환원 |
| **Gaussian heatmap** | smooth supervision, 학습 안정 |
| **Offset + size separate** | sub-pixel + box dimension 분리 |
| **Local max ≈ NMS** | NMS hyperparameter 거의 제거 |
| **Multi-task generalization** | pose, 3D, tracking 통합 framework |

## 🤔 생각해볼 문제

### 문제 1 (기초): σ 가 너무 크면 어떤 효과?

adaptive σ 가 box size 비례. σ 를 모든 box 에 fixed (e.g., 5) 로 두면?

<details>
<summary>해설</summary>

**σ 너무 작음** (e.g., 1): hard label 에 가까움 → 학습 어려움.

**σ 너무 큼** (e.g., 10): 인접 object 의 peak 가 합쳐짐 → crowded scene 에서 한 peak 만 detect.

**Adaptive σ**: 작은 box 는 small σ (peak 간격 짧음), 큰 box 는 large σ. 자연스러운 scale-aware.

paper 의 heuristic 이 IoU 0.7 기반 — 두 인접 GT 가 충분히 분리되도록.

</details>

### 문제 2 (심화): CenterNet 이 NMS 가 정말 불필요한가?

paper 의 claim 과 실제 ablation 결과는?

<details>
<summary>해설</summary>

**Paper claim**: 3×3 max-pool 만으로 NMS 불필요. 대부분 케이스에서 사실.

**그러나**: 매우 가까운 두 object (예: pose 의 두 손) 에서는 weak NMS (IoU 0.5 정도) 가 도움. paper 의 ablation: NMS off vs IoU 0.5 NMS — COCO mAP 차이 ~0.3 (negligible).

**결론**: NMS 가 strict 하게 불필요는 아니지만, hyperparameter 의존도 크게 줄임. anchor-based 의 IoU 0.5 의 강한 영향과 비교 시 robust.

</details>

### 문제 3 (논문 비평): CenterNet vs FCOS — 어느 paradigm 이 우위?

둘 다 anchor-free 이고 비슷한 mAP. 어떤 application 에 어느 것?

<details>
<summary>해설</summary>

**CenterNet**:
- 장점: 단순 구조, multi-task 일반화 (pose, 3D, tracking), NMS minimal
- 단점: small object 의 peak 가 약함, AP@.75 약함, σ 의 heuristic

**FCOS**:
- 장점: per-pixel dense supervision, centerness 의 정확한 quality estimation, multi-scale FPN
- 단점: 약간 더 복잡, NMS 필수

**Application**:
- Pose / 3D / tracking → CenterNet 계열
- 표준 2D detection → FCOS 계열 (RTMDet, YOLOv8 의 anchor-free 부분)

**현실**: FCOS 의 per-pixel idea 가 modern (YOLOv8, RTMDet) 에 더 큰 영향. CenterNet 의 keypoint approach 는 multi-task 영역에서 강세.

</details>

---

<div align="center">

[◀ 이전](./02-fcos.md) | [📚 README](../README.md) | [다음 ▶](./04-cornernet.md)

</div>
