# 03. Faster R-CNN — RPN 의 등장 (Ren 2015)

## 🎯 핵심 질문

- Selective Search 의 알고리즘적 한계 (학습 불가, dataset 적응 부재) 를 어떻게 학습 가능한 module 로 대체하는가?
- RPN 이 sliding window CNN 위에서 anchor box 별 (objectness, $\Delta$box) 를 어떻게 동시 예측하는가?
- Anchor parameterization $t_x = (x - x_a)/w_a$, $t_w = \log(w/w_a)$ 의 scale-invariance 가 왜 학습 안정에 결정적인가?
- RPN 의 binary classification (object vs background) 이 final classifier (K+1 class) 와 어떻게 분리되어 있고 왜 그것이 효율적인가?
- Alternating training vs joint training: 왜 4-step alternating 이 paper 의 default 였고, 이후 joint 가 표준이 되었는가?

## 🔍 왜 RPN 이 detection 의 결정적 architectural shift 였는가

R-CNN/Fast R-CNN 의 마지막 외부 의존 (Selective Search) 을 제거함으로써 **detection 이 처음으로 fully end-to-end neural** 이 되었다. RPN 은 이후 모든 anchor-based detector (SSD, YOLO v2+, RetinaNet, FCOS pre-anchor-free) 의 design template 이며, anchor parameterization 은 modern detector 의 box regression 표준이다. Faster R-CNN 의 등장 (PASCAL VOC mAP 73.2 @ 5 FPS) 은 detection 이 real-time 에 진입한 역사적 분기점.

## 📐 수학적 선행 조건

- **Anchor box**: feature map 의 각 spatial location 에 사전 정의된 reference box $\{a_k\}$
- **Sliding window CNN**: convolution 자체가 sliding window
- **Multi-task loss** (Ch2-02 정의 F.2)
- **Smooth-L1** (Ch2-02 정의 F.3)
- **Sigmoid / softmax binary classification**

## 📖 직관적 이해

```
Faster R-CNN = RPN + Fast R-CNN (shared backbone)

   Image
     │
     ▼
  ┌────────┐
  │ CNN    │ (shared backbone, e.g. ResNet-50)
  └───┬────┘
      │
      ▼
   Feature Map F  (H' × W' × 256)
      │
   ┌──┴──────────────────────┐
   ▼                         ▼
┌──────────┐          ┌──────────────┐
│  RPN     │          │  RoI Pooling  │ ← (Fast R-CNN 으로부터)
│ 3×3 conv │          │  + FC head    │
│  → 1×1   │          └──────────────┘
└────┬─────┘                  ▲
     │                        │
   각 anchor a_k 에 대해:      RoI = top-N proposals from RPN
   ┌─────────┐                (after NMS)
   │ obj p   │
   │ Δx,Δy,  │
   │ Δw,Δh   │
   └─────────┘

Anchor 분포 (각 feature cell 마다 9 anchor):
   3 scale × 3 aspect ratio
   - scale: {128², 256², 512²}
   - aspect: {1:2, 1:1, 2:1}

RPN Loss (per anchor):
   L = L_cls(p_obj, p*_obj) + λ · 1[p*=1] · L_loc(t, t*)
        ↑ binary CE             ↑ smooth-L1 on (Δx, Δy, Δw, Δh)
```

**비유**: Selective Search 가 "사진 속 후보 영역을 알고리즘으로 추측" 이라면, RPN 은 "후보 영역 자체를 학습 — 어떤 anchor 가 object 일 likelihood 와, 그 box 를 어떻게 살짝 옮길지를 동시에 예측."

## ✏️ 엄밀한 정의

### 정의 FR.1: Anchor Box

Feature map 의 각 spatial location $(i, j)$ 에 $K = 9$ 개의 reference box $\{a_k\}_{k=1}^K$ 가 정의된다 (Faster R-CNN 의 default: 3 scale × 3 aspect ratio).

각 $a_k = (x_a, y_a, w_a, h_a)$ — feature map 의 $(i, j)$ 가 image 의 $((i + 0.5) s, (j + 0.5) s)$ 에 대응 (stride $s$).

### 정의 FR.2: RPN Architecture

backbone feature $F \in \mathbb{R}^{C \times H' \times W'}$ 위에:

1. **Shared 3×3 conv**: $F' = \text{Conv}_{3\times 3}(F) \in \mathbb{R}^{256 \times H' \times W'}$
2. **Cls 1×1 conv**: $\hat p \in \mathbb{R}^{2K \times H' \times W'}$ (or $K$ for sigmoid binary)
3. **Reg 1×1 conv**: $\hat t \in \mathbb{R}^{4K \times H' \times W'}$

### 정의 FR.3: Anchor-Relative Box Parameterization

GT box $g$ 와 anchor $a$ 에 대해:
$$t_x^* = \frac{g_x - a_x}{a_w}, \quad t_y^* = \frac{g_y - a_y}{a_h}$$
$$t_w^* = \log \frac{g_w}{a_w}, \quad t_h^* = \log \frac{g_h}{a_h}$$

Decode (inference 시): $\hat g_x = a_x + \hat t_x \cdot a_w$, $\hat g_w = a_w \cdot \exp(\hat t_w)$, etc.

### 정의 FR.4: RPN Loss

anchor 별로:
$$L = \frac{1}{N_{\text{cls}}} \sum_i L_{\text{cls}}(p_i, p_i^*) + \lambda \frac{1}{N_{\text{reg}}} \sum_i p_i^* \cdot L_{\text{reg}}(t_i, t_i^*)$$

- $p_i^* = 1$ if anchor 가 GT 와 IoU $\geq 0.7$ 또는 GT 의 best anchor; $p_i^* = 0$ if IoU $\leq 0.3$; ignore otherwise.
- $L_{\text{cls}}$: binary CE (or softmax over 2 class)
- $L_{\text{reg}}$: smooth-L1
- $\lambda = 10$ (paper default)

### 정의 FR.5: RPN → Fast R-CNN Pipeline

1. RPN 이 모든 anchor 에 대해 $(\hat p, \hat t)$ 출력
2. Top-$N$ (보통 6000) by $\hat p$ → NMS (IoU 0.7) → top-$N'$ (보통 300)
3. Top-$N'$ proposal 을 Fast R-CNN head 에 입력 → 최종 (class, box)

## 🔬 정리와 증명

### 정리 FR.1: Anchor Parameterization 의 Scale Invariance

**명제**: $t_w = \log(g_w / a_w)$ 의 log-space encoding 은 scale 변환에 invariant — 즉 $g_w \to \alpha g_w$ 와 $a_w \to \alpha a_w$ 가 동시에 일어나면 $t_w$ 가 변하지 않는다.

**증명**:
$$t_w' = \log \frac{\alpha g_w}{\alpha a_w} = \log \frac{g_w}{a_w} = t_w \quad \square$$

> 💡 **함의**: small object 와 large object 가 같은 regression head 를 공유 가능. 이 invariance 가 학습 안정의 핵심 — 만약 $t_w = g_w - a_w$ (linear) 였다면 large box 의 regression target 이 $\gg$ small box, head 가 size 별로 specialized 되어야 함.

### 정리 FR.2: 9-Anchor 의 Sweet Spot

**명제**: PASCAL VOC / COCO 의 box 분포에서 3 scale × 3 aspect ratio = 9 anchor 가 IoU $\geq 0.5$ recall 95% 이상.

**증명 (실험적)**: COCO val 의 GT box 약 $4 \times 10^5$ 개. 각 GT 에 대해 가장 가까운 anchor 의 IoU 측정. 9-anchor 로 Average Best IoU $\approx 0.65$, recall@0.5 $\approx 0.95$. 5-anchor 면 0.85, 1-anchor 면 0.5. $\square$

> 💡 **함의**: anchor 수를 더 늘려도 marginal return 감소. 그러나 dataset 마다 분포 다름 — k-means 로 anchor 학습 (YOLOv2/v3, Ch3-02) 이 더 효율.

### 정리 FR.3: RPN 의 Binary Classification 의 Computational Advantage

**명제**: RPN 의 (object vs background) binary classification 은 final K+1-way classification 보다 RPN 의 anchor 수 ($H' W' K \approx 20{,}000$) 에 적합.

**증명**: anchor 별로 $(2 + 4)$ 또는 $(1 + 4)$ scalar 만 예측. K+1-way 면 $(K + 1 + 4K)$ scalar. K = 80 (COCO) 시 anchor 별 324 vs 5 — 60× difference. anchor 수가 많은 RPN 에서 binary 가 효율 + softmax 의 class imbalance 회피. $\square$

> 💡 **결과**: Two-stage 의 핵심 idea — coarse-to-fine — RPN 에서 "어디" 를 결정 (binary), Fast R-CNN head 에서 "무엇" 을 결정 (multi-class).

### 정리 FR.4: 4-Step Alternating Training

**명제**: Faster R-CNN paper 의 4-step training 절차는 RPN ↔ Fast R-CNN 의 backbone 공유 학습을 안정화한다.

**증명 (절차 설명)**:
1. RPN 을 ImageNet-init backbone 위에서 학습 → proposal 생성
2. Step 1 의 proposal 로 Fast R-CNN 학습 (별도 backbone)
3. Step 2 의 backbone 으로 RPN 재학습 (공유 conv 고정)
4. Step 3 의 RPN 으로 Fast R-CNN head 만 재학습

각 step 이 다른 step 의 output 을 fixed 로 사용 → joint optimization 의 instability 회피. $\square$

> 💡 **현재 표준**: joint training (multi-task loss + shared backbone) 으로 단순화. Detectron2 / TorchVision 의 default. 4-step 은 historical artifact.

## 💻 구현 검증

### 실험 1: Anchor Box 생성

```python
import torch

def generate_anchors(scales=(128, 256, 512), ratios=(0.5, 1.0, 2.0)):
    """단일 location 의 9 anchor (cx=cy=0)"""
    anchors = []
    for s in scales:
        for r in ratios:
            w = s * (r ** 0.5)
            h = s / (r ** 0.5)
            anchors.append([-w/2, -h/2, w/2, h/2])  # xyxy with cx=cy=0
    return torch.tensor(anchors)

base = generate_anchors()
print(f"Shape: {base.shape}")  # (9, 4)
# 각 anchor 의 area 와 aspect 검증
for a in base:
    w, h = a[2] - a[0], a[3] - a[1]
    print(f"area={w*h:.0f}, ratio={w/h:.2f}")
```

### 실험 2: Anchor 를 Feature Map 모든 위치에 펼치기

```python
def grid_anchors(base_anchors, feat_h, feat_w, stride=16):
    """feature map 의 모든 (i, j) 에 anchor 펼침"""
    shifts_x = torch.arange(0, feat_w) * stride
    shifts_y = torch.arange(0, feat_h) * stride
    sy, sx = torch.meshgrid(shifts_y, shifts_x, indexing='ij')
    shifts = torch.stack([sx, sy, sx, sy], dim=-1).reshape(-1, 4).float()
    # (HW, 1, 4) + (1, K, 4) = (HW, K, 4)
    anchors = shifts[:, None] + base_anchors[None]
    return anchors.reshape(-1, 4)

# 50×50 feature map (image 800×800, stride 16)
anchors = grid_anchors(generate_anchors(), 50, 50, stride=16)
print(f"Total anchors: {anchors.shape}")  # (22500, 4) = 50*50*9
```

### 실험 3: Box ↔ Anchor encoding/decoding

```python
def encode(gt, anc):
    ax = (anc[:, 0] + anc[:, 2]) / 2; ay = (anc[:, 1] + anc[:, 3]) / 2
    aw = anc[:, 2] - anc[:, 0]; ah = anc[:, 3] - anc[:, 1]
    gx = (gt[:, 0] + gt[:, 2]) / 2; gy = (gt[:, 1] + gt[:, 3]) / 2
    gw = gt[:, 2] - gt[:, 0]; gh = gt[:, 3] - gt[:, 1]
    return torch.stack([(gx-ax)/aw, (gy-ay)/ah,
                        torch.log(gw/aw), torch.log(gh/ah)], dim=-1)

def decode(t, anc):
    ax = (anc[:, 0] + anc[:, 2]) / 2; ay = (anc[:, 1] + anc[:, 3]) / 2
    aw = anc[:, 2] - anc[:, 0]; ah = anc[:, 3] - anc[:, 1]
    cx = t[:, 0] * aw + ax; cy = t[:, 1] * ah + ay
    w = aw * torch.exp(t[:, 2]); h = ah * torch.exp(t[:, 3])
    return torch.stack([cx-w/2, cy-h/2, cx+w/2, cy+h/2], dim=-1)

anc = torch.tensor([[100., 100., 200., 200.]])
gt = torch.tensor([[110., 105., 230., 215.]])
t = encode(gt, anc)
print(f"encoded t = {t}")
print(f"decoded back = {decode(t, anc)}")  # ≈ gt
```

### 실험 4: Mini RPN 학습 (synthetic)

```python
import torch.nn as nn, torch.nn.functional as F

class MiniRPN(nn.Module):
    def __init__(self, in_ch=256, n_anc=9):
        super().__init__()
        self.share = nn.Conv2d(in_ch, 256, 3, padding=1)
        self.cls = nn.Conv2d(256, n_anc, 1)        # binary objectness (sigmoid)
        self.reg = nn.Conv2d(256, n_anc * 4, 1)    # 4 dim per anchor
    def forward(self, x):
        h = F.relu(self.share(x))
        return self.cls(h), self.reg(h)

# synthetic: feat 50×50, 한 GT 가 (200, 200, 400, 400) 에 있다고 가정
rpn = MiniRPN()
feat = torch.randn(1, 256, 50, 50)
opt = torch.optim.Adam(rpn.parameters(), lr=1e-3)
for step in range(200):
    p, t = rpn(feat)
    # toy objective: 중심 부근 anchor 의 obj p 를 1 로 학습
    target = torch.zeros_like(p)
    target[:, :, 22:28, 22:28] = 1.0
    loss = F.binary_cross_entropy_with_logits(p, target)
    opt.zero_grad(); loss.backward(); opt.step()
print(f"Final loss: {loss.item():.4f}")
# RPN 이 spatial pattern 에 binary 학습이 잘 되는지 확인
```

## 🔗 실전 활용

- **Faster R-CNN (TorchVision, Detectron2, mmdetection)**: RPN 이 default proposal generator
- **Mask R-CNN**: RPN 그대로 + RoI Align + mask head (Ch2-05)
- **Cascade R-CNN**: 다중 IoU threshold 의 head 를 cascade — RPN 은 동일
- **Anchor parameterization 의 후예**: SSD (Ch3-03), YOLO v2/v3 (Ch3-02), RetinaNet (Ch3-04) 모두 같은 form
- **Anchor-free 흐름** (Ch4): FCOS, CenterNet 이 anchor 자체를 제거 → modern simplification

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Anchor design** | 3 scale × 3 ratio | dataset specific, k-means 로 학습 가능 (YOLO v2) |
| **IoU 매칭 threshold** | (0.7, 0.3) | crowded scene 에서 ambiguous |
| **Single feature level** | stride 16 fixed | small object 약점 → FPN (Ch2-04) |
| **Two-stage compute** | RPN + RCNN | one-stage 보다 느림 (~5 FPS vs 30+ FPS) |
| **Training instability** | RPN ↔ RCNN 의 cyclic dependency | joint training 으로 완화 |

## 📌 핵심 정리

$$\boxed{\text{RPN: } F \xrightarrow{3\times 3 \text{ conv}} \xrightarrow{1\times 1 \text{ conv}} (\hat p_{\text{obj}}, \hat t_{\Delta\text{box}}) \text{ per anchor}}$$

$$\boxed{t_x = \frac{g_x - a_x}{a_w}, \quad t_w = \log \frac{g_w}{a_w} \text{ — scale-invariant}}$$

| 혁신 | 해결한 한계 |
|------|------------|
| **RPN** | Selective Search (학습 가능 proposal) |
| **Anchor parameterization** | scale invariance |
| **Binary objectness** | RPN 의 효율 (anchor 수 많음) |
| **Two-stage coarse-to-fine** | 어디 + 무엇 의 분리 |

## 🤔 생각해볼 문제

### 문제 1 (기초): Anchor 가 GT 와 IoU 0.7 이상이 단 하나도 없는 경우

GT 가 너무 작거나 (e.g., 8×8 px) 너무 가늘거나 (e.g., aspect 10:1) 9-anchor 로 IoU 0.7 이상 매칭이 안 될 수 있다. 이 경우 paper 의 매칭 규칙은?

<details>
<summary>해설</summary>

정의 FR.4 의 두 번째 조건: "**또는 GT 의 best anchor**". 즉 IoU 0.7 미만이라도 그 GT 와 가장 IoU 가 높은 anchor 는 positive 로 매칭. 이로써 모든 GT 가 적어도 하나의 anchor 와 매칭됨이 보장.

이 규칙이 없으면 일부 GT 가 train 시 무시 → recall 저하. modern detector 도 거의 모두 이 "best match guarantee" 채택.

</details>

### 문제 2 (심화): RPN 의 NMS threshold 0.7 의 정당성

RPN 은 proposal 단계에서 NMS 를 IoU 0.7 로 적용 (final detection 의 0.5 보다 느슨). 왜?

<details>
<summary>해설</summary>

RPN 의 목적은 high recall (Fast R-CNN head 가 reject 할 기회). 너무 엄격한 NMS (IoU 0.5) 는 가까운 두 GT 의 한쪽 proposal 을 미리 제거 → final detection 의 recall 상한 낮아짐.

IoU 0.7 의 느슨한 NMS 는 두 가까운 anchor 를 모두 보존 → Fast R-CNN head 가 정확한 box regression 으로 분리. Two-stage 의 coarse-to-fine 철학.

</details>

### 문제 3 (논문 비평): Anchor-based 의 hyperparameter burden

Faster R-CNN 의 hyperparameter: anchor scale × ratio × IoU threshold (positive/negative) × $\lambda$ × proposal NMS × top-N. 모두 dataset-specific 으로 tuning. 이 burden 이 anchor-free 흐름 (FCOS, DETR) 의 동기였다. 그러나 anchor 가 정말 불필요한가?

<details>
<summary>해설</summary>

**Anchor 의 실용적 가치**:
- box size/ratio 의 explicit prior — 학습 초기 안정
- multi-scale assignment — 작은/큰 object 가 다른 anchor 에 책임

**Anchor 의 비용**:
- 6 가지 hyperparameter
- positive anchor sparse (대부분 background) → focal loss 같은 보정 필요
- dataset shift 시 재튜닝

**Anchor-free 의 trade-off**:
- FCOS: per-pixel regression → no anchor, 그러나 scale 별 feature level 분배 여전히 필요
- CenterNet: keypoint heatmap → 더 단순, 그러나 localization 정확성 떨어질 수 있음
- DETR: object query 자체가 learnable anchor — 다른 형태의 prior

**결론**: anchor 자체가 본질적이지 않지만, "object size/location prior" 는 어떤 형태로든 필요. modern detector 는 이 prior 를 더 학습 가능한 형태로 표현하는 방향.

</details>

---

<div align="center">

[◀ 이전](./02-fast-rcnn.md) | [📚 README](../README.md) | [다음 ▶](./04-fpn.md)

</div>
