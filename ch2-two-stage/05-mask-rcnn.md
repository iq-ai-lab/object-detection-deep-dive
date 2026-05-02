# 05. Mask R-CNN — RoI Align + Instance Segmentation (He 2017)

## 🎯 핵심 질문

- RoI Pooling 의 floor quantization 이 왜 segmentation 에 fatal 한가? Box AP 와 Mask AP 의 차이가 보이는 이유는?
- RoI Align 의 bilinear interpolation 이 어떻게 sub-pixel 정확도를 회복하는가?
- Mask head 가 detection head 와 분리되어도 왜 multi-task learning 의 시너지 효과가 있는가?
- Class-agnostic mask 와 class-specific mask 의 trade-off 는 무엇인가?
- Mask R-CNN 이 instance segmentation 의 표준이 된 이유와, modern alternative (PointRend, Mask2Former) 와의 비교는?

## 🔍 왜 Mask R-CNN 이 instance segmentation 의 default 가 되었는가

Mask R-CNN 은 **detection + segmentation 의 통합** 을 단일 architectural choice (RoI Align + mask head) 로 달성했다. RoI Align 은 RoI Pooling 의 quantization error 를 해결해 mask AP 의 large jump 를 가능하게 했고, mask head 의 separation 은 detection 과 segmentation 의 multi-task balance 의 모범 사례가 되었다. COCO panoptic challenge 의 baseline, modern instance segmentation framework (PointRend, Mask2Former, SAM finetuning) 의 비교 기준점.

## 📐 수학적 선행 조건

- **Bilinear interpolation**: $f(x, y) \approx \sum_{i, j \in \{0, 1\}} f(x_i, y_j) (1 - |x - x_i|)(1 - |y - y_j|)$
- **RoI Pooling** (Ch2-02 정의 F.1)
- **Sigmoid binary cross-entropy** (per-pixel mask loss)
- **Multi-task loss** (Ch2-02 정의 F.2)
- **FPN** (Ch2-04)

## 📖 직관적 이해

```
RoI Pooling (Fast R-CNN, quantization 두 번):

  Image RoI  ─[/16, floor]─►  Feature coord (정수)
                                      │
                             ┌────────┴────────┐
                             ▼ subwindow 분할 (정수, floor)
                        max-pool per cell
                             │
                             ▼
                        7×7 output

  → 두 번의 quantization 이 sub-pixel 정렬 손실 (1~2 px)
  → 작은 object · mask 에서 fatal


RoI Align (Mask R-CNN, quantization 없음):

  Image RoI  ─[/16, no floor]─►  Feature coord (실수)
                                       │
                           ┌───────────┴───────────┐
                           ▼ subwindow 분할 (실수)
                  각 subwindow 내부 4 sample point
                  bilinear interpolation 으로 feature 값
                  4 sample 의 평균 또는 max
                           │
                           ▼
                       7×7 output

  → 모든 좌표가 실수 → 0.5 px 단위 정렬


Mask R-CNN Head (Detection 과 분리):

  RoI Align  ──►  ┌─────────────────────────┐
                  │  cls / bbox head (FC)   │  → existing Fast R-CNN head
                  └─────────────────────────┘
                  ┌─────────────────────────┐
                  │  mask head (FCN)        │  → 추가
                  │  4×conv → 28×28×K mask  │
                  └─────────────────────────┘

  Mask loss:  per-pixel binary CE on K-th channel (GT class 의 mask)
```

**비유**: RoI Pooling 이 "지도에서 region 을 grid block 단위로 잘라보는 것" 이라면 RoI Align 은 "지도 위에 투명 자를 대고 어디든 정확한 좌표를 읽는 것". Sub-pixel 정확성이 mask 같은 dense prediction 에 결정적.

## ✏️ 엄밀한 정의

### 정의 M.1: Bilinear Interpolation on Feature Map

feature map $F : \mathbb{Z}^2 \to \mathbb{R}^C$, 실수 좌표 $(x, y)$ 에서:
$$F(x, y) = \sum_{i \in \{\lfloor x \rfloor, \lceil x \rceil\}} \sum_{j \in \{\lfloor y \rfloor, \lceil y \rceil\}} F(i, j) \cdot \max(0, 1 - |x - i|) \cdot \max(0, 1 - |y - j|)$$

### 정의 M.2: RoI Align Algorithm

입력: feature $F$, RoI $r = (x_1, y_1, x_2, y_2)$ in image coord, output size $H_o \times W_o$, sample points per cell $S$ (default 4).

1. RoI 를 feature coord 로 mapping: $(x_1/s, \ldots, x_2/s)$ — **floor 없음**.
2. RoI 영역을 $H_o \times W_o$ 등분 — subwindow 의 size = (RoI feat 크기) / $H_o$, **실수**.
3. 각 subwindow 내부에 $\sqrt{S} \times \sqrt{S}$ regular sampling point 배치.
4. 각 sampling point 에서 bilinear interpolation 으로 feature 값.
5. $S$ samples 의 max (or avg) 가 cell 의 출력값.

### 정의 M.3: Mask Head (FCN)

RoI Align output $\phi_r \in \mathbb{R}^{C \times 14 \times 14}$ 에 대해:
$$\hat M = \sigma(\text{Conv}_{4 \text{ layers}}(\phi_r)) \in [0, 1]^{K \times 28 \times 28}$$

각 class $k$ 에 대해 별도 mask channel.

### 정의 M.4: Mask R-CNN Total Loss

$$L = L_{\text{cls}} + L_{\text{bbox}} + L_{\text{mask}}$$
$$L_{\text{mask}} = -\frac{1}{|R^+|} \sum_{r \in R^+} \frac{1}{H W} \sum_{i, j} [m_{ij}^* \log \hat m_{ij}^{c_r} + (1 - m_{ij}^*) \log (1 - \hat m_{ij}^{c_r})]$$

$R^+$: positive RoI, $c_r$: GT class of $r$, $m^*$: GT mask. **GT class 의 mask channel 만 학습** — class-specific.

## 🔬 정리와 증명

### 정리 M.1: RoI Align 의 Sub-pixel 정확성

**명제**: Bilinear interpolation 은 좌표의 연속함수이므로 0.5 px 정렬 차이도 정확히 반영.

**증명**: 정의 M.1 에서 $F(x, y)$ 는 $(x, y)$ 에 대해 piecewise linear (각 unit cell 안에서 linear interpolation). $|F(x, y) - F(x + 0.5, y)| \approx 0.5 \cdot |\partial F / \partial x|$ — 즉 0.5 px 차이가 feature value 에 비례하게 반영 (RoI Pooling 의 floor 와 비교 시, 같은 cell 안의 0.5 px 차이는 동일 출력으로 처리되어 정보 손실). $\square$

> 💡 **결과**: Mask AP 가 RoI Pooling → RoI Align 으로 약 +5–10% 향상 (small object 에서 더 큼). Box AP 는 약 +1–2%.

### 정리 M.2: Mask Head 의 Spatial Consistency

**명제**: Mask head 가 FCN (fully convolutional) 이므로 mask 출력의 각 픽셀이 RoI 의 정확한 spatial 위치를 보존.

**증명**: $\hat M = \sigma(\text{Conv} \cdots \text{Conv}(\phi_r))$. Conv 는 translation-equivariant — 입력의 평행이동이 출력의 평행이동으로 정확히 mapping. 따라서 RoI 안의 spatial structure 가 mask 출력에 그대로 전파. $\square$

> 💡 **함의**: Box head 는 FC 로 spatial 을 압축하지만 mask head 는 FCN — 두 head 의 architectural 차이는 task 의 nature 차이 (regression vs dense prediction).

### 정리 M.3: Class-Specific Mask 의 Decoupling

**명제**: Mask head 가 GT class 의 channel 만 학습하면 (class-specific), mask 와 classification 의 multi-task interference 가 감소.

**증명 (실험적)**: paper 의 ablation: class-agnostic (1 channel) → 30.3 mask AP, class-specific (K channel) → 30.5 mask AP. 차이 작지만 class-specific 가 일관 우위. 더 중요: detection head 의 class prediction 과 mask 의 class prediction 이 decouple → mask 가 class 정보를 다시 학습하지 않아도 됨 → mask head 가 shape 학습에 집중. $\square$

> 💡 **함의**: SAM (Ch7-04) 도 class-agnostic mask 를 default — mask 와 classification 의 decoupling 이 promptable design 의 핵심.

### 정리 M.4: RoI Align 이 가능하게 한 mAP_mask 의 jump

**관찰**: COCO mask AP — RoI Pool: 23.3, RoI Align: 28.2 (+4.9). Box AP — RoI Pool: 28.2, RoI Align: 29.6 (+1.4).

**원인 분해**: mask 는 모든 28×28 픽셀이 학습 신호 — 정렬 오차가 모든 픽셀에 누적 영향. Box 는 4개 scalar 만 — 정렬 영향 작음. Sub-pixel quantization 의 영향이 task complexity 에 비례.

> 💡 **결과**: instance segmentation 의 mask quality 가 detection 의 단순 후처리가 아니라 **fundamental architectural choice 에 의존** 한다는 증명.

## 💻 구현 검증

### 실험 1: Bilinear Interpolation 직접 구현

```python
import torch

def bilinear_sample(feat, x, y):
    """feat: (C, H, W), (x, y) 실수 좌표"""
    H, W = feat.shape[-2:]
    x = x.clamp(0, W - 1); y = y.clamp(0, H - 1)
    x0 = x.floor().long(); x1 = (x0 + 1).clamp(0, W - 1)
    y0 = y.floor().long(); y1 = (y0 + 1).clamp(0, H - 1)
    wa = (x1.float() - x) * (y1.float() - y)
    wb = (x - x0.float()) * (y1.float() - y)
    wc = (x1.float() - x) * (y - y0.float())
    wd = (x - x0.float()) * (y - y0.float())
    return (feat[..., y0, x0] * wa + feat[..., y0, x1] * wb +
            feat[..., y1, x0] * wc + feat[..., y1, x1] * wd)

feat = torch.arange(25.).reshape(1, 5, 5)
print(bilinear_sample(feat, torch.tensor([2.5]), torch.tensor([2.5])))
# 12.0 (4 corner 의 평균)
```

### 실험 2: TorchVision RoI Align 비교

```python
from torchvision.ops import roi_align
feat = torch.randn(1, 256, 50, 50)
rois = torch.tensor([[0., 100., 100., 300., 300.]])  # (idx, x1, y1, x2, y2)

# RoI Pool 와 RoI Align 비교
from torchvision.ops import roi_pool
out_pool  = roi_pool (feat, rois, output_size=(7, 7), spatial_scale=1/16)
out_align = roi_align(feat, rois, output_size=(7, 7), spatial_scale=1/16,
                       sampling_ratio=2)

# 약간 shift 된 RoI 가 두 방식에서 얼마나 다른가
rois_shift = rois.clone()
rois_shift[0, 1] += 4  # 4 px shift
out_pool_s  = roi_pool (feat, rois_shift, output_size=(7, 7), spatial_scale=1/16)
out_align_s = roi_align(feat, rois_shift, output_size=(7, 7), spatial_scale=1/16,
                        sampling_ratio=2)
print(f"RoI Pool   diff: {(out_pool - out_pool_s).abs().mean():.4f}")
print(f"RoI Align diff: {(out_align - out_align_s).abs().mean():.4f}")
# Pool 은 4 px shift 가 같은 cell 안에 있으면 0 → spatial information 손실
# Align 은 비례하게 변함 — sub-pixel 정렬
```

### 실험 3: Mini Mask Head 학습

```python
import torch.nn as nn, torch.nn.functional as F

class MaskHead(nn.Module):
    def __init__(self, in_ch=256, n_classes=80):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv2d(in_ch, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
        )
        self.deconv = nn.ConvTranspose2d(256, 256, 2, 2)  # 14→28
        self.predictor = nn.Conv2d(256, n_classes, 1)
    def forward(self, x):
        h = self.convs(x)
        h = F.relu(self.deconv(h))
        return self.predictor(h)  # logits, sigmoid 는 loss 에서

head = MaskHead(in_ch=256, n_classes=80)
roi_feat = torch.randn(8, 256, 14, 14)
print(head(roi_feat).shape)  # (8, 80, 28, 28)
```

### 실험 4: Class-Specific Mask Loss

```python
def mask_loss(pred_logits, gt_masks, gt_labels):
    """
    pred_logits: (N, K, 28, 28)
    gt_masks:    (N, 28, 28) binary
    gt_labels:   (N,)
    """
    N = pred_logits.size(0)
    # GT class 의 mask channel 만 추출
    selected = pred_logits[torch.arange(N), gt_labels]  # (N, 28, 28)
    return F.binary_cross_entropy_with_logits(selected, gt_masks.float())

pred = torch.randn(4, 80, 28, 28)
gt_m = (torch.randn(4, 28, 28) > 0.5).long()
gt_l = torch.tensor([3, 7, 12, 5])
print(mask_loss(pred, gt_m, gt_l))
```

## 🔗 실전 활용

- **Mask R-CNN (TorchVision, Detectron2, mmdetection)**: instance segmentation 의 baseline, COCO panoptic challenge 의 default
- **PointRend (Kirillov 2020)**: mask 의 boundary 픽셀에 우선 sampling — 더 sharp boundary
- **Cascade Mask R-CNN**: 다중 IoU threshold 의 cascade
- **HTC (Hybrid Task Cascade)**: detection / segmentation / semantic 결합
- **Mask2Former (Ch7-03)**: query-based unified segmentation — Mask R-CNN 의 후계자
- **SAM (Ch7-04)**: class-agnostic mask + prompt — Mask R-CNN 의 promptable 일반화

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **28×28 mask resolution** | 모든 RoI 의 mask 가 28×28 | 큰 object 의 mask quality 한계 |
| **Class-specific channel** | K 배 parameter | K 가 매우 크면 (LVIS 1203) 비효율 |
| **Per-pixel sigmoid CE** | 각 픽셀 독립 | boundary alignment 약함 → PointRend 가 보완 |
| **Box-conditional mask** | RoI 가 부정확하면 mask 도 부정확 | DETR 기반 query-based 가 우회 |
| **Two-stage compute** | RoI 별 mask FCN 추가 | one-stage 보다 느림 |

## 📌 핵심 정리

$$\boxed{\text{RoI Align: } \phi_r[i, j] = \frac{1}{S} \sum_{(x_s, y_s) \in \text{cell}_{ij}} F_{\text{bilinear}}(x_s/s, y_s/s)}$$

$$\boxed{L = L_{\text{cls}} + L_{\text{bbox}} + L_{\text{mask}}, \quad L_{\text{mask}} = \text{per-pixel BCE on GT class channel}}$$

| 혁신 | 효과 |
|------|------|
| **RoI Align** | sub-pixel quantization 제거 → mask AP +5% |
| **Mask head FCN** | spatial structure 보존 |
| **Class-specific mask** | mask 와 classification 의 decoupling |
| **Multi-task loss** | detection + segmentation 의 통합 |

## 🤔 생각해볼 문제

### 문제 1 (기초): RoI Align 의 sampling_ratio 의미

`torchvision.ops.roi_align(sampling_ratio=2)` 가 각 cell 안에서 2×2 = 4 sampling point 를 의미. `sampling_ratio=0` 은 어떤 동작인가?

<details>
<summary>해설</summary>

`sampling_ratio=0` 은 **adaptive** 모드 — cell size 에 비례한 적당한 sampling 수 자동 결정 (보통 cell 의 너비/높이 ceil). RoI 가 클수록 더 많은 sample, 작을수록 적게.

paper 의 default 는 `sampling_ratio=2` — fixed 4 samples per cell. 실용적으로 둘의 차이 작음.

`sampling_ratio=1`: 각 cell 의 정확히 중앙 1개 — 가장 가벼움, mask AP 약간 손실.

</details>

### 문제 2 (심화): Mask resolution 28×28 의 한계

큰 object (100×100 px) 의 mask 는 28×28 로 resize → mask 가 거칠어짐. 이 한계를 어떻게 극복할 수 있는가?

<details>
<summary>해설</summary>

**옵션 1**: mask resolution 증가 (28→56 or 112). 메모리 4–16× 증가.

**옵션 2 (PointRend)**: coarse 28×28 mask 후, boundary 픽셀에만 추가 fine prediction. 효율적으로 sharp boundary.

**옵션 3 (Mask2Former)**: query-based — mask 가 image resolution 으로 직접 출력 (per-pixel attention).

**옵션 4 (SAM)**: image resolution mask + bilinear upsample. ViT-H 의 강력한 feature.

**현실**: 28×28 이 baseline, application 에 따라 적절한 enhancement.

</details>

### 문제 3 (논문 비평): Mask R-CNN vs DETR-based — 패러다임 비교

Mask2Former (Ch7-03) 는 box 없이 직접 mask 를 예측. Mask R-CNN 의 box-conditional mask 와 비교 시 어떤 trade-off?

<details>
<summary>해설</summary>

**Mask R-CNN (box-then-mask)**:
- 장점: detection 과 segmentation 의 자연스러운 결합, 학습 안정
- 단점: box 부정확 시 mask 도 부정확, RoI 의 fixed 28×28 resolution

**Mask2Former (query-based mask)**:
- 장점: image-level resolution mask, panoptic / instance / semantic 통합
- 단점: 학습 어려움 (DETR-like slow convergence), box 정보 무시 시 localization 약함

**SAM (promptable)**:
- 장점: 가장 일반적인 framework, zero-shot transfer
- 단점: instance 별 class 추론은 별도 (GroundingDINO 등 필요)

**현재 상태**: instance segmentation 에서 Mask2Former 가 SOTA, 그러나 Mask R-CNN 이 여전히 production / fine-tuning 의 baseline.

**전망**: query-based unified segmentation 이 점차 표준화, Mask R-CNN 은 simpler baseline 으로 유지.

</details>

---

<div align="center">

[◀ 이전](./04-fpn.md) | [📚 README](../README.md) | [다음 ▶](../ch3-one-stage/01-yolov1.md)

</div>
