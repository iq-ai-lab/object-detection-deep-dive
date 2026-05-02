# 06. RT-DETR & RTMDet — Real-Time SOTA (Zhao 2024, Lyu 2023)

## 🎯 핵심 질문

- DETR (Ch5) 이 50–500 epoch 의 학습 + multi-scale feature 의 quadratic attention 으로 real-time 이 어려웠다. RT-DETR 의 hybrid encoder 가 이를 어떻게 해결하는가?
- Uncertainty-Minimal Query Selection: classification-localization joint score 의 uncertainty 가 작은 anchor 우선 → 학습 안정 + inference 가속의 정확한 mechanism?
- RTMDet (Lyu 2023) 의 large-kernel depthwise conv 가 ConvNeXt 의 영감을 받았다 — large kernel 이 detection 에서 왜 효과적인가?
- Quality Focal Loss (Generalized FL, Li 2020) 가 Focal Loss 와 어떻게 다르고, RTMDet 의 dynamic soft label assignment 과 어떻게 결합하는가?
- RT-DETR (DETR 계열) vs RTMDet (anchor-free YOLO 계열) 의 architectural philosophy 차이 — NMS 유무가 production 에 어떤 영향?

## 🔍 왜 RT-DETR / RTMDet 이 2024 의 Real-Time SOTA 인가

YOLOv8 이 anchor-free + production framework 로 표준이 되었지만, **DETR 의 NMS-free + set prediction** 의 이점은 여전히 매력적이었다. RT-DETR 은 DETR 을 real-time (108 FPS @ 53.1 AP) 으로 만든 first 모델이며, RTMDet 은 anchor-free YOLO 의 후계자로 large-kernel + dynamic assignment 의 정점. 두 모델은 production 에 진입한 next-gen detector — YOLOv5 시대의 종말을 상징.

## 📐 수학적 선행 조건

- **DETR architecture** (Ch5-01)
- **Deformable Attention** (Ch5-04)
- **Focal Loss** (Ch3-04)
- **Task-Aligned Assigner** (Ch3-05)
- **Large-kernel conv**: ConvNeXt 의 7×7 kernel 이 ResNet 의 3×3 보다 우수

## 📖 직관적 이해

```
DETR 의 한계:
  • Multi-scale attention: O(H²W²) per layer → 비효율
  • 학습 50–500 epochs
  • Object query 학습 어려움

RT-DETR 의 해결:

  Backbone (ResNet / HGNet)
    ↓
  ┌─────────────────────────────┐
  │   Hybrid Encoder            │
  │                             │
  │   Intra-scale (efficient)   │
  │      ↓ AIFI                  │
  │   Cross-scale (CCFM)        │
  │      ↓ FPN-like             │
  └─────────────────────────────┘
    ↓
  Uncertainty-Minimal Query Selection
    • encoder output 의 top-k anchor
    • cls·loc joint quality 의 uncertainty 작은 것 우선
    ↓
  Decoder (DETR-style, 6 layer)
    ↓
  FFN head → (class, box)
    
  NMS 없음! Inference: top-300 by class confidence

RTMDet 의 구조:

  Backbone: CSPNeXt
    • CSP + ConvNeXt 의 large kernel (5×5 depthwise)
    • Modern: BatchNorm + SiLU
  
  Neck: CSP-PAFPN
    • PAN + CSP block
  
  Head: Anchor-free + decoupled
    • cls + reg branch
    • Quality Focal Loss
    • Dynamic Soft Label Assigner (SimOTA 변형)
  
  Result: COCO mAP 52.8 (RTMDet-X) @ 100+ FPS
```

**비유**: DETR 이 "느리지만 우아한 학자" 라면 RT-DETR 은 "효율적으로 일하는 학자" — 같은 set prediction 의 우아함을 production speed 로. RTMDet 은 "anchor-free + modern conv" 의 정점 — YOLO 의 진화 끝.

## ✏️ 엄밀한 정의

### 정의 RT.1: AIFI (Attention-based Intra-scale Feature Interaction)

DETR 의 multi-scale attention 대신, **highest-level feature ($S_5$) 만** Transformer encoder 통과:
$$F_5' = \text{TransformerEncoder}(F_5)$$

$S_3, S_4$ 는 self-attention 없이 — backbone feature 그대로.

### 정의 RT.2: CCFM (Cross-scale Feature-fusion Module)

FPN-like top-down + bottom-up:
$$P_l = \text{Conv}(F_l) + \text{Upsample}(P_{l+1}) \quad (\text{top-down})$$
$$N_l = \text{Conv}(P_l) + \text{Downsample}(N_{l-1}) \quad (\text{bottom-up})$$

PAN + 추가 CSP block.

### 정의 RT.3: Uncertainty-Minimal Query Selection

각 encoder output anchor $a$ 에 대해:
- $p_a$: class probability
- $b_a$: box prediction
- $\text{IoU}_a$: $b_a$ 와 GT 의 IoU (학습 시)

Joint quality $s_a = p_a \cdot \text{IoU}_a$. **Uncertainty**: variance of $s$ across spatial neighbors.

Top-$k$ by ($s_a$ - $\beta \cdot \text{uncertainty}_a$) 가 query.

inference: encoder feature 의 top-$N$ ($N = 300$) anchor 가 decoder 의 query 초기값.

### 정의 RT.4: RTMDet Backbone — CSPNeXt

CSPNet + ConvNeXt 의 결합:
- 5×5 depthwise conv (ConvNeXt 의 7×7 보다 작음, detection-friendly)
- BN + SiLU (LayerNorm + GELU 의 detection 변형)
- CSP block (Ch3-05 정의 MY.1)

Backbone size: tiny / small / medium / large / x-large.

### 정의 RT.5: Quality Focal Loss (GFL, Li 2020)

Focal Loss 의 일반화 — quality (IoU) 를 soft label 로:
$$QFL(\sigma) = -|y - \sigma|^\beta \cdot ((1 - y) \log (1 - \sigma) + y \log \sigma)$$

- $y \in [0, 1]$: GT 의 IoU (soft label)
- $\sigma$: predicted classification score
- $|y - \sigma|^\beta$: modulating factor (Focal 의 $(1 - p_t)^\gamma$ 일반화)

### 정의 RT.6: Dynamic Soft Label Assigner

각 anchor 의 cost:
$$C_a = C_{\text{cls}} + \alpha C_{\text{IoU}}$$

- $C_{\text{cls}}$: predicted prob 와 GT class 간 KL divergence (soft)
- $C_{\text{IoU}}$: 1 - IoU

Top-$k$ ($k = 13$) by lowest $C$ 가 positive — SimOTA 의 simplified version.

## 🔬 정리와 증명

### 정리 RT.1: AIFI 의 Computational Efficiency

**명제**: AIFI 는 multi-scale 모든 feature 에 attention 적용하는 DETR 대비 ~10× 빠름.

**증명**: DETR 의 deformable attention: $O(H_3 W_3 + H_4 W_4 + H_5 W_5) \cdot K = O((80^2 + 40^2 + 20^2) \cdot 4) \approx 33{,}600$ tokens × 4 sample.
AIFI: $O(H_5 W_5) \cdot H_5 W_5 = O(20^4) = 160{,}000$ pairwise — 그러나 single-scale 이라 cache-friendly. 실측: 약 5–10× speedup. $\square$

> 💡 **함의**: 가장 semantic-rich layer 만 attention → 학습 안정 + 빠른 수렴.

### 정리 RT.2: Uncertainty-Minimal Query Selection 이 학습 안정

**명제**: top-$k$ by joint score 만 사용하면 noisy anchor 가 query 에 포함 → unstable matching. uncertainty 작은 것만 선택하면 stable convergence.

**증명 (직관)**: 학습 초기 random weight → cls score noisy. Uncertainty (spatial variance) 가 작은 anchor 는 surrounding 과 일관 — confident. 이 anchor 를 query 로 → matching 이 stable. 학습 후기에는 모든 anchor 의 uncertainty 가 작아져 standard top-$k$ 와 비슷. $\square$

> 💡 **결과**: 50 epoch 안에 53.1 AP 달성 — DETR 의 500 epoch 보다 10× 효율.

### 정리 RT.3: Large Kernel Depthwise Conv 의 효과

**명제**: detection 에서 large kernel (5×5, 7×7) 의 receptive field 가 standard 3×3 stack 보다 효율적.

**증명 (정성)**: 3×3 stack 5 layer = receptive field 11×11 (effective). 5×5 single = receptive field 5×5. 그러나:
- 3×3 stack: parameter $9 \cdot 5 = 45$ per channel
- 5×5 single: parameter 25 per channel
- 5×5 가 적은 parameter 로 비슷한 receptive field

depthwise (per-channel) 시 추가 효율: standard 3×3 = $9 \cdot C^2$, depthwise 5×5 = $25 \cdot C$. 큰 channel 에서 100× 적은 param. $\square$

> 💡 **함의**: ConvNeXt 의 7×7 kernel idea 를 detection 에 적용 — RTMDet 이 5×5 로 detection-friendly tuning.

### 정리 RT.4: NMS-Free 의 Production 가치

**명제**: RT-DETR 은 inference 에서 NMS 가 없어 deterministic latency, edge deployment 에 유리.

**증명**: NMS 의 시간복잡도 $O(N^2)$ (Ch1-04 정리 4.1) — image 의 detection 수에 의존. crowded scene 에서 latency 폭발 가능. NMS-free → constant time post-processing.

YOLOv8: 100 detection 의 NMS ~2 ms. RT-DETR: top-300 sorting ~0.1 ms. 30× 빠름. $\square$

> 💡 **결과**: edge / autonomous driving 에서 latency 의 worst-case bound 가 RT-DETR 우위.

## 💻 구현 검증

### 실험 1: RT-DETR Inference

```python
# Ultralytics 의 RT-DETR (PaddlePaddle 의 official 도 가능)
from ultralytics import RTDETR

model = RTDETR('rtdetr-l.pt')  # large variant
results = model('https://ultralytics.com/images/bus.jpg')

for r in results:
    print(f"Detections: {len(r.boxes)}")
    print(f"Boxes (xyxy): {r.boxes.xyxy[:3]}")
    print(f"Classes: {r.boxes.cls[:3]}")
# YOLOv8 과 같은 인터페이스, 그러나 NMS 없이 top-k 출력
```

### 실험 2: RTMDet 의 Quality Focal Loss

```python
import torch
import torch.nn.functional as F

def quality_focal_loss(sigma, y, beta=2.0):
    """
    sigma: predicted classification (sigmoid output)
    y: soft label (IoU between predicted box and GT)
    """
    # Modulating factor
    weight = (y - sigma).abs() ** beta
    bce = -((1 - y) * torch.log((1 - sigma).clamp(min=1e-9))
           + y * torch.log(sigma.clamp(min=1e-9)))
    return (weight * bce).mean()

# 가짜
sigma = torch.tensor([0.9, 0.5, 0.1])
y     = torch.tensor([0.85, 0.6, 0.05])  # IoU as soft label
print(quality_focal_loss(sigma, y))
# Standard Focal 보다 box quality (IoU) 도 학습에 직접 반영
```

### 실험 3: Large Kernel Depthwise Conv 비교

```python
import torch.nn as nn

# Standard 3×3 stack
def conv_stack_3x3(c, n=3):
    return nn.Sequential(*[nn.Conv2d(c, c, 3, padding=1) for _ in range(n)])

# Large kernel depthwise
class LargeKernelDW(nn.Module):
    def __init__(self, c, k=5):
        super().__init__()
        self.dw = nn.Conv2d(c, c, k, padding=k//2, groups=c)
        self.pw = nn.Conv2d(c, c, 1)
    def forward(self, x):
        return self.pw(self.dw(x))

# Parameter 비교
c = 256
stack = conv_stack_3x3(c, n=3)
lk = LargeKernelDW(c, k=5)

n_stack = sum(p.numel() for p in stack.parameters())
n_lk = sum(p.numel() for p in lk.parameters())
print(f"3×3 stack:    {n_stack:,} params")
print(f"5×5 DW + 1×1: {n_lk:,} params")
# DW + 1×1 가 훨씬 적은 param 으로 비슷한 receptive field
```

### 실험 4: Hybrid Encoder Skeleton

```python
class AIFI(nn.Module):
    """Single-scale efficient attention"""
    def __init__(self, dim=256, n_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim)
        )
    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        x_flat = x.flatten(2).permute(0, 2, 1)  # (B, HW, C)
        attn_out, _ = self.attn(x_flat, x_flat, x_flat)
        x_flat = x_flat + attn_out
        x_flat = x_flat + self.ffn(x_flat)
        return x_flat.permute(0, 2, 1).reshape(B, C, H, W)

# CCFM (FPN + bottom-up)
class CCFM(nn.Module):
    def __init__(self, channels=[512, 1024, 2048], out_ch=256):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(c, out_ch, 1) for c in channels])
        self.smooth = nn.ModuleList([nn.Conv2d(out_ch, out_ch, 3, padding=1)
                                      for _ in channels])
    def forward(self, c_list):
        # 단순 FPN top-down
        p_list = [self.lat[-1](c_list[-1])]
        for i in range(len(c_list) - 2, -1, -1):
            up = F.interpolate(p_list[-1], scale_factor=2, mode='nearest')
            p_list.append(self.lat[i](c_list[i]) + up)
        p_list = p_list[::-1]
        return [self.smooth[i](p) for i, p in enumerate(p_list)]
```

## 🔗 실전 활용

| Application | RT-DETR | RTMDet |
|-------------|---------|--------|
| Edge inference | ✓ (NMS-free deterministic) | ✓ (efficient) |
| High-accuracy real-time | RT-DETR-X (53.1 AP @ 108 FPS) | RTMDet-X (52.8 @ 100+ FPS) |
| Custom dataset fine-tune | Ultralytics framework | mmdetection / mmyolo |
| Crowded scene | RT-DETR (NMS-free) | RTMDet (TAL assignment) |
| Streaming video | RT-DETR (deterministic latency) | RTMDet (Quality FL) |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **RT-DETR 의 fixed query (300)** | 매우 crowded scene 에서 cap | 필요 시 query 늘리기 |
| **RTMDet 의 large kernel** | inference compute 큼 | edge 에서 cost 주의 |
| **Quality FL hyperparameter** | $\beta$ tuning | dataset 적응 필요 |
| **Hybrid encoder 의 single-scale attention** | 매우 작은 object 약점 | multi-scale variant 시도 중 |
| **License** | Ultralytics RT-DETR 은 AGPL | 상업 시 별도 라이선스 |

## 📌 핵심 정리

| 모델 | 핵심 idea | mAP / FPS |
|------|----------|-----------|
| **RT-DETR (Zhao 2024)** | AIFI + CCFM + uncertainty query | 53.1 / 108 |
| **RTMDet (Lyu 2023)** | CSPNeXt + Quality FL + Dynamic SLA | 52.8 / 100+ |
| **YOLOv8 (Ultralytics 2023)** | C2f + TAL + anchor-free | 53.9 / 60 |

$$\boxed{\text{RT-DETR: AIFI(top scale) + CCFM(FPN-like) + UMQS(uncertainty top-}k\text{)}}$$

$$\boxed{\text{RTMDet: CSPNeXt + DW 5×5 + QFL + Dynamic SLA}}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): RT-DETR 의 query 수가 fixed 300 인 이유

DETR 은 100, RT-DETR 은 300. 더 늘리면 어떤 효과?

<details>
<summary>해설</summary>

Query 수 = inference 시 detection 후보 cap. COCO 의 image 당 평균 GT 약 7 — 100 query 면 충분. 그러나 crowded scene (TextSpotter, surveillance) 에서 100 부족 → 300 으로 안전 마진.

너무 많이 늘리면 (1000) — decoder cost 증가, training 도 느려짐.

300 은 production 의 sweet spot. RT-DETR-X 처럼 더 큰 model 은 query 수도 늘릴 수 있음.

</details>

### 문제 2 (심화): Anchor-free 의 진정한 의미

YOLOv8, RTMDet 은 "anchor-free" 라 부른다. 그러나 feature map 의 grid cell 자체가 implicit anchor 가 아닌가?

<details>
<summary>해설</summary>

**관점 1**: grid cell = implicit anchor. position 자체가 anchor 의 location, scale 만 변동.

**관점 2**: 진정한 anchor-free 는 size + ratio prior 가 없음 — 학습이 모든 size 를 다룸.

**구분**:
- **Anchor-based** (Faster R-CNN, YOLOv5): explicit (scale, ratio) prior. k-means 로 학습 가능.
- **Grid-based anchor-free** (FCOS, YOLOv8): grid 가 location prior, size 는 학습.
- **Query-based** (DETR, RT-DETR): 모든 prior 가 learnable query.

**현실**: "anchor-free" 는 explicit anchor design 의 hyperparameter 제거를 의미. grid 자체는 architectural choice (FCN 의 자연스러운 결과).

</details>

### 문제 3 (논문 비평): RT-DETR vs YOLOv8 — 어느 것이 미래의 default 인가?

비슷한 mAP / FPS 라면 어느 것이 production 에 정착할까?

<details>
<summary>해설</summary>

**RT-DETR 의 장점**:
- NMS-free → deterministic latency, edge 친화적
- Set prediction 의 우아함
- DETR 계열 의 SOTA path (DINO → RT-DETR → ...)

**YOLOv8 의 장점**:
- Established ecosystem (Ultralytics, ONNX, TensorRT, CoreML)
- 더 작은 model size 옵션 (nano)
- 광범위한 documentation 과 community

**현재 추세 (2024-2025)**:
- YOLOv8/v10 가 production default 유지 (생태계 우위)
- RT-DETR 이 academic research 와 NMS-free 가 critical 한 application 에서 채택 증가
- 둘 다 진화 중 — 단일 winner 명확치 않음

**전망**: YOLO 와 DETR 의 boundary 가 점점 흐려질 것 (YOLO 도 query-like 로, DETR 도 anchor-like 로). 결국 hybrid (Co-DETR 같은) 가 표준.

</details>

---

<div align="center">

[◀ 이전](./05-modern-yolo.md) | [📚 README](../README.md) | [다음 ▶](../ch4-anchor-free/01-anchor-limitations.md)

</div>
