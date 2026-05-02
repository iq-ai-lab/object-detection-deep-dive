# 04. FPN — Feature Pyramid Network (Lin 2017)

## 🎯 핵심 질문

- CNN backbone 의 깊은 layer (semantic) ↔ 얕은 layer (spatial) 의 trade-off 가 detection 에서 왜 본질적 문제인가?
- Top-down pathway $P_l = \text{Conv}_{1\times 1}(C_l) + \text{Upsample}(P_{l+1})$ 이 어떻게 두 정보를 결합하는가?
- Lateral connection 의 1×1 conv 가 channel matching 외에 어떤 역할을 하는가?
- Anchor / RoI 가 어느 pyramid level 에 할당되어야 하는지 — $\lfloor \log_2(\sqrt{wh}/224) + 4 \rfloor$ 의 수학적 의미는?
- FPN 이 small object AP_S 를 결정적으로 향상시키는 이유의 mechanism?

## 🔍 왜 FPN 이 modern detection 의 standard backbone 이 되었는가

Single-scale feature 에서 detection 하는 것은 작은 객체와 큰 객체를 동일 receptive field 로 다루는 모순을 안고 있다. FPN 은 **모든 scale 에서 strong semantic + spatial detail** 을 결합한 first-class architectural contribution 이며, 이후 PAN (YOLOv4), BiFPN (EfficientDet), NAS-FPN, RT-DETR 의 hybrid encoder 까지 모두 그 변주이다. AP_S 가 약 +5% 의 절대 향상을 보이는 등 small object detection 의 turning point.

## 📐 수학적 선행 조건

- **CNN feature hierarchy**: ResNet 의 stage $C_2, C_3, C_4, C_5$ — stride $\{4, 8, 16, 32\}$
- **Receptive field**: 깊은 layer 일수록 큼 (grow as $O(\sqrt{\text{depth}})$ for typical CNN)
- **Bilinear / nearest upsampling**: $P_{l+1}$ 을 $P_l$ 해상도로
- **Element-wise sum** vs concat 의 trade-off
- **Anchor / RoI** (Ch2-03 정의 FR.1)

## 📖 직관적 이해

```
ResNet backbone 의 4 stage:

  Image (1024×1024)
    ↓
  C2 (256×256, ch=256)   ← spatial detail high, semantic low
    ↓
  C3 (128×128, ch=512)
    ↓
  C4 (64×64,  ch=1024)
    ↓
  C5 (32×32,  ch=2048)   ← semantic high, spatial detail low

FPN top-down pathway:

  C5 ──[1×1 conv]── P5 ────────────────┐
                     │ upsample ×2     │
  C4 ──[1×1 conv]──┼─── + ─── P4 ─────┤
                                       │
                     │ upsample ×2     │  → 모든 P_l 가 강한 semantic + 적절한 detail
  C3 ──[1×1 conv]──┼─── + ─── P3 ─────┤
                                       │
                     │ upsample ×2     │
  C2 ──[1×1 conv]──┼─── + ─── P2 ─────┘

  P5 (32×32)   — 큰 object 책임 (예: 256+ px)
  P4 (64×64)   — 중간
  P3 (128×128) — 작은 object
  P2 (256×256) — 매우 작은 object

각 P_l 에 RPN/RoI head 가 동일 weight 로 연결 (shared head).
```

**비유**: 깊은 layer 가 "사진의 추상적 의미 (개·고양이·차)" 를 알지만 "어디" 가 흐릿함. 얕은 layer 는 반대. FPN 은 "깊은 layer 의 의미를 위에서 아래로 다시 흘려보내" 모든 해상도가 의미를 갖게 하는 polynomial-time piping.

## ✏️ 엄밀한 정의

### 정의 P.1: Bottom-Up Pathway (Backbone)

CNN backbone 의 stage 출력:
$$C_l \in \mathbb{R}^{H/2^l \times W/2^l \times d_l}, \quad l \in \{2, 3, 4, 5\}$$

ResNet-50 의 경우 $d = (256, 512, 1024, 2048)$.

### 정의 P.2: Top-Down Pathway

$$P_5 := \text{Conv}_{1 \times 1}(C_5)$$
$$P_l := \text{Conv}_{1\times 1}(C_l) + \text{Upsample}_{2\times}(P_{l+1}), \quad l \in \{2, 3, 4\}$$

각 $P_l$ 에 추가로 **3×3 anti-aliasing conv** 를 적용 (paper 의 detail).

모든 $P_l$ 의 channel = 256 (default).

### 정의 P.3: RoI/Anchor → Pyramid Level Assignment

RoI $r$ 의 area $\sqrt{wh}$ 에 따라 level 결정:
$$l(r) = \left\lfloor l_0 + \log_2 \frac{\sqrt{wh}}{224} \right\rfloor$$

paper default: $l_0 = 4$. 즉 $\sqrt{wh} = 224$ → $P_4$, 절반 → $P_3$, 두 배 → $P_5$.

### 정의 P.4: $P_6$ Extension (RPN 확장)

PAuthors 는 large object 를 위해 $P_6 = \text{stride}\,2 \text{ pool of } P_5$ 추가 (RPN only). RetinaNet 등은 $P_5, P_6, P_7$ 도 사용.

## 🔬 정리와 증명

### 정리 P.1: FPN 의 Output Channel Uniformity

**명제**: 모든 $P_l$ 는 동일 channel 수 (256) 를 갖고 동일 head 와 호환된다.

**증명**: $C_l$ 의 channel 은 다양 ($256, 512, 1024, 2048$). 각 lateral 1×1 conv 가 256 channel 로 projection. element-wise sum 은 같은 shape 을 요구 → 모든 $P_l$ 256 channel. 이로써 RPN/RoI head 의 weight 를 모든 level 에서 공유 가능. $\square$

> 💡 **함의**: weight sharing 이 parameter efficiency + scale 별 학습 균등화 모두 제공. small / large object 가 같은 head 를 통해 학습 → small object 도 충분한 gradient 신호.

### 정리 P.2: Top-Down Pathway 가 Receptive Field 를 모든 level 에 전파

**명제**: $P_l$ 의 effective receptive field 는 $C_5$ 의 receptive field 를 (적어도) 포함한다.

**증명 (스케치)**: $P_5 = \text{Conv}_{1\times 1}(C_5)$ → $P_5$ 의 receptive field = $C_5$ 의 receptive field. Upsampling 은 spatial resolution 을 늘리지만 receptive field 자체는 보존. 따라서 $P_4 = \text{Conv}_{1\times 1}(C_4) + \text{Upsample}(P_5)$ 의 receptive field $\supseteq P_5$ 의 receptive field. 귀납적으로 모든 $P_l$ 가 $C_5$ 의 receptive field 를 포함. $\square$

> 💡 **함의**: shallow level $P_2$ 도 deep semantic context 를 가진다 — 작은 object 의 인식에서 "주변 context" 를 활용 가능.

### 정리 P.3: Level Assignment Formula 의 Power-of-2 동기

**명제**: $l(r) = \lfloor l_0 + \log_2 (\sqrt{wh}/224) \rfloor$ 의 base-2 log 가 ResNet 의 stride doubling 과 정확히 일치.

**증명**: ResNet 의 stage stride $\{4, 8, 16, 32\}$ — 인접 stage 가 2배. $P_l$ 의 stride = $2^l$. RoI 가 $P_l$ 에서 적절한 size 를 가지려면 RoI area $\propto (2^l)^2 = 4^l$. 따라서 $\log_2(\sqrt{wh})$ 가 $l$ 에 linear 하게 매핑. $l_0 = 4$ 는 ImageNet 의 typical object size $(\sqrt{wh} \approx 224)$ 에 anchor. $\square$

> 💡 **결과**: 작은 RoI 가 자동으로 finer level 에, 큰 RoI 가 coarser level 에 — scale-aware routing.

### 정리 P.4: FPN 의 AP_S 향상의 mechanism

**관찰 (정성적)**: FPN 의 가장 큰 향상은 small object — Faster R-CNN +Resnet50 baseline 의 AP_S 약 11.4 → FPN 추가 후 17.4 (+6.0).

**원인 분해**:
1. **Spatial resolution**: $P_2$ 의 stride 4 → $C_5$ 의 stride 32 보다 8× 더 fine. 작은 object (16 px) 가 $P_2$ 에서는 4×4 feature, $C_5$ 에서는 0.5×0.5 (즉 1 pixel 미만).
2. **Semantic 보존**: top-down 으로 $P_2$ 도 deep semantic — 단순 shallow feature 보다 informative.
3. **Anchor density**: small anchor (32², 64²) 가 finer level 에 충분 dense.

> 💡 **결과**: 단순히 multi-scale detection 만이 아니라, **strong semantic 을 모든 scale 에 전파** 하는 것이 결정적.

## 💻 구현 검증

### 실험 1: FPN 직접 구현

```python
import torch, torch.nn as nn, torch.nn.functional as F

class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.lat = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels_list
        ])
        self.smooth = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
            for _ in in_channels_list
        ])
    def forward(self, c_list):
        # c_list = [C2, C3, C4, C5]
        p_list = [self.lat[-1](c_list[-1])]
        for i in range(len(c_list) - 2, -1, -1):
            up = F.interpolate(p_list[-1], scale_factor=2, mode='nearest')
            lateral = self.lat[i](c_list[i])
            p_list.append(lateral + up)
        p_list = p_list[::-1]
        return [smooth(p) for smooth, p in zip(self.smooth, p_list)]

# ResNet50 channel list
fpn = FPN([256, 512, 1024, 2048], out_channels=256)
c2 = torch.randn(1, 256, 256, 256)
c3 = torch.randn(1, 512, 128, 128)
c4 = torch.randn(1, 1024, 64, 64)
c5 = torch.randn(1, 2048, 32, 32)
ps = fpn([c2, c3, c4, c5])
for i, p in enumerate(ps, start=2):
    print(f"P{i}: {tuple(p.shape)}")
# 모두 channel 256, spatial = 256/128/64/32
```

### 실험 2: TorchVision FPN 비교

```python
from torchvision.ops import FeaturePyramidNetwork
tv_fpn = FeaturePyramidNetwork([256, 512, 1024, 2048], out_channels=256)
od = {'c2': c2, 'c3': c3, 'c4': c4, 'c5': c5}
out = tv_fpn(od)
for k, v in out.items():
    print(k, v.shape)
```

### 실험 3: RoI → Level Assignment

```python
import math
def assign_level(roi_xyxy, l0=4, k_min=2, k_max=5):
    """RoI: (N, 4)"""
    w = roi_xyxy[:, 2] - roi_xyxy[:, 0]
    h = roi_xyxy[:, 3] - roi_xyxy[:, 1]
    area_sqrt = (w * h).sqrt()
    levels = torch.floor(l0 + torch.log2(area_sqrt / 224 + 1e-9))
    return levels.clamp(k_min, k_max).long()

rois = torch.tensor([
    [0., 0., 32., 32.],     # 작음
    [0., 0., 224., 224.],   # 표준
    [0., 0., 1000., 1000.], # 매우 큼
])
print(assign_level(rois))  # tensor([2, 4, 5]) — 작은건 P2, 큰건 P5
```

### 실험 4: FPN ablation (semantic 보존 효과)

```python
# top-down 없이 lateral 만 있는 baseline 과 비교
class FPNNoTopDown(nn.Module):
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels_list])
    def forward(self, c_list):
        return [lat(c) for lat, c in zip(self.lat, c_list)]

# Toy: P2 의 channel similarity 비교
fpn_full = FPN([256, 512, 1024, 2048])
fpn_no_td = FPNNoTopDown([256, 512, 1024, 2048])
ps_full = fpn_full([c2, c3, c4, c5])[0]    # P2 with top-down
ps_no_td = fpn_no_td([c2, c3, c4, c5])[0]  # P2 without top-down
# P2 와 P5 의 cosine similarity — top-down 있는 쪽이 높아야 (semantic 전파)
```

## 🔗 실전 활용

| Detector | Pyramid 변형 |
|----------|--------------|
| Faster R-CNN + FPN | original |
| Mask R-CNN | FPN 표준 |
| RetinaNet | FPN + P6, P7 |
| YOLOv3 | DarkNet 의 3-scale prediction (FPN 와 유사) |
| YOLOv4 | PAN (FPN + bottom-up extra path) |
| EfficientDet | BiFPN (weighted bi-directional) |
| NAS-FPN | learned topology |
| RT-DETR | hybrid encoder 의 CCFM |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Element-wise sum** | channel 수 일치 강제 | 정보 단순 결합 |
| **Nearest upsample** | aliasing 위험 | 3×3 anti-alias conv 로 완화 |
| **Top-down only** | bottom-up 정보 흐름 없음 | PAN 이 추가 |
| **Fixed level assignment** | hard threshold | learnable assignment 가능 (FreeAnchor) |
| **추가 compute** | ~10% 메모리 + 5% latency | FPN-Lite 등 efficient 변형 존재 |

## 📌 핵심 정리

$$\boxed{P_l = \text{Conv}_{1\times 1}(C_l) + \text{Upsample}_{2\times}(P_{l+1})}$$

$$\boxed{l(r) = \lfloor l_0 + \log_2(\sqrt{wh}/224) \rfloor}$$

| 혁신 | 효과 |
|------|------|
| **Top-down pathway** | semantic 을 모든 level 에 전파 |
| **Lateral connection** | spatial detail 보존 |
| **Shared head across levels** | parameter efficiency + scale-uniform 학습 |
| **AP_S 결정적 향상** | small object detection 의 분기점 |

## 🤔 생각해볼 문제

### 문제 1 (기초): Level assignment formula 손 계산

다음 RoI 들이 어느 $P_l$ 에 할당되는지 ($l_0 = 4$): area $\in \{16^2, 64^2, 224^2, 512^2\}$.

<details>
<summary>해설</summary>

$\sqrt{wh}$: 16, 64, 224, 512. $\log_2(\cdot/224)$: $\log_2(16/224) = -3.81$, $\log_2(64/224) = -1.81$, $\log_2(224/224) = 0$, $\log_2(512/224) = 1.19$.

$l_0 + \log_2$: 0.19, 2.19, 4, 5.19. floor: 0, 2, 4, 5.

clamp [2, 5]: $P_2, P_2, P_4, P_5$.

작은 object 는 모두 $P_2$ (가장 fine), 큰 object 는 $P_5$ (가장 coarse).

</details>

### 문제 2 (심화): FPN 없이 multi-scale 만 처리하는 대안

FPN 이 등장하기 전, 같은 image 를 여러 resolution 으로 forward 하는 image pyramid 가 있었다 (Multi-scale testing). FPN 의 advantage 는?

<details>
<summary>해설</summary>

**Image pyramid 의 단점**:
- 같은 backbone 을 여러 번 forward → ~3× compute
- training 시에도 expensive
- batch heterogeneity (다른 image 가 다른 size)

**FPN 의 advantage**:
- 한 번의 backbone forward 로 multi-scale feature
- in-network multi-scale (no additional compute outside backbone)
- training-time / inference 모두 일관

다만 FPN 도 limitation 있음: 같은 backbone weight 가 모든 scale 에 적용 → 매우 다른 object size 에서는 image pyramid 가 여전히 유리할 수 있음 (TridentNet 등 hybrid 시도).

</details>

### 문제 3 (논문 비평): FPN vs PAN vs BiFPN — 어느 것이 정말 필요한가?

PAN (YOLOv4) 은 bottom-up extra path 추가, BiFPN (EfficientDet) 은 weighted bi-directional fusion. 각 변형의 정당성은?

<details>
<summary>해설</summary>

**PAN (Path Aggregation Network, Liu 2018)**: FPN 의 top-down 만으로는 high-level semantic 이 low-level spatial 까지 도달할 때 정보 손실. PAN 은 bottom-up extra path 로 low-level 정보를 다시 high-level 까지 전달. YOLOv4 채택 후 +1 mAP 정도.

**BiFPN (EfficientDet, Tan 2020)**: PAN 을 더 일반화 — repeated bi-directional pathway + learnable weight (각 input 의 importance). 효율 + 성능 모두 향상.

**NAS-FPN**: topology 자체를 NAS 로 검색 — 결과 BiFPN 과 비슷한 구조 발견.

**현실**: backbone 과 head capacity 에 따라 어떤 FPN variant 가 best 인지 다름. modern detector 는 FPN 또는 그 변형을 거의 항상 사용 — single-scale 은 거의 없음.

**결론**: FPN 의 핵심 idea (top-down semantic 전파) 는 universal, 변형은 dataset/compute trade-off 에 따라 선택.

</details>

---

<div align="center">

[◀ 이전](./03-faster-rcnn.md) | [📚 README](../README.md) | [다음 ▶](./05-mask-rcnn.md)

</div>
