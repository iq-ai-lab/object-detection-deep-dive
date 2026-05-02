# 02. Fast R-CNN — RoI Pooling + Multi-Task Loss (Girshick 2015)

## 🎯 핵심 질문

- R-CNN 의 2000 회 per-region forward 를 어떻게 single-pass 로 환원하는가?
- RoI Pooling 의 정확한 알고리즘은 무엇이며, 왜 fixed-size feature 를 출력하면서도 임의 RoI 를 받을 수 있는가?
- Multi-task loss $L = L_{\text{cls}} + \lambda L_{\text{loc}}$ 가 R-CNN 의 multi-stage training 을 어떻게 해체했는가?
- Smooth-L1 loss 가 왜 L2 / L1 보다 box regression 에 적합한가? Outlier robustness 의 정량적 의미는?
- Fast R-CNN 의 9× 빠른 학습, 213× 빠른 inference 의 정확한 cause 는?

## 🔍 왜 Fast R-CNN 이 Two-Stage 의 분기점이 되었는가

R-CNN 의 병목 — per-region CNN forward — 을 RoI Pooling 으로 단번에 해체하고, 동시에 multi-stage training 을 multi-task loss 로 일원화했다. 그러나 Selective Search 는 여전히 외부 의존 → Faster R-CNN (Ch2-03) 의 RPN 이 이를 마저 제거. Fast R-CNN 은 **R-CNN 의 algorithmic 한계를 architectural choice 로 해결할 수 있다** 는 것을 보여준 분기점이다.

## 📐 수학적 선행 조건

- **CNN feature map**: backbone output $F \in \mathbb{R}^{C \times H' \times W'}$, image stride $s$ (e.g. 16)
- **Region of Interest (RoI)**: image coordinate 의 box $(x_1, y_1, x_2, y_2)$
- **Coordinate mapping**: image coord $\to$ feature coord: $(x/s, y/s)$
- **Spatial Pyramid Pooling** (He 2014): RoI Pooling 의 prequel
- **Smooth-L1 (Huber loss)**: outlier-robust regression
- **Multi-task learning**: shared parameter, joint loss

## 📖 직관적 이해

```
Fast R-CNN Pipeline:

  Image  ──►  CNN backbone (한 번만!)  ──►  Feature Map F
                                                │
                                                │  (H' × W' × C)
                                                │
  Selective Search ──► RoI list ───────────────►│
                                                │
              ┌─────────────────────────────────┤
              ▼                                 ▼
        ┌──────────┐                      ┌──────────┐
        │ RoI Pool │  ──── 각 RoI 의       │ RoI Pool │
        │  (7×7)   │       feature         │  (7×7)   │
        └────┬─────┘                       └─────┬────┘
             ▼                                   ▼
        ┌─────────┐                         ┌─────────┐
        │  FC     │                         │  FC     │
        │ shared  │                         │ shared  │
        └─┬─────┬─┘                         └─┬─────┬─┘
          ▼     ▼                             ▼     ▼
        cls   bbox                          cls   bbox

Multi-Task Loss (per RoI):
  L = L_cls(p, u) + λ · [u≥1] · L_loc(t^u, v)
       │             │            │
       softmax CE    1{ class > 0 }   smooth-L1
                     (background 제외)
```

**비유**: R-CNN 이 "각 region 을 따로 학생에게 보여주는" 것이라면 Fast R-CNN 은 "전체 사진 한 번 본 후, 학생이 사진 안에서 각 위치만 zoom-in 해서 답하는" 방식. CNN forward 의 redundancy 제거.

## ✏️ 엄밀한 정의

### 정의 F.1: RoI Pooling

입력: feature map $F \in \mathbb{R}^{C \times H' \times W'}$, RoI $r = (x_1, y_1, x_2, y_2)$ in image coords, output size $H_o \times W_o$ (e.g., $7 \times 7$).

1. RoI 를 feature coord 로 mapping: $(x_1/s, y_1/s, x_2/s, y_2/s)$, **floor quantization**.
2. RoI 영역을 $H_o \times W_o$ subwindow 로 균등 분할 (subwindow 경계도 floor).
3. 각 subwindow 에서 max-pool → 출력 feature $\phi_r \in \mathbb{R}^{C \times H_o \times W_o}$.

### 정의 F.2: Multi-Task Loss (per RoI)

ground truth class $u \in \{0, 1, \ldots, K\}$ ($u = 0$ background), 예측 class probability $p \in \Delta^K$, 예측 box $t^u \in \mathbb{R}^4$ (class-specific), GT box $v \in \mathbb{R}^4$:
$$L(p, u, t^u, v) = L_{\text{cls}}(p, u) + \lambda \cdot \mathbb{1}[u \geq 1] \cdot L_{\text{loc}}(t^u, v)$$

여기서 $L_{\text{cls}} = -\log p_u$ (CE), $L_{\text{loc}} = \sum_{i \in \{x, y, w, h\}} \text{smooth-L1}(t_i^u - v_i)$.

### 정의 F.3: Smooth-L1 (Huber) Loss

$$\text{smooth-L1}(x) = \begin{cases} 0.5 x^2 & |x| < 1 \\ |x| - 0.5 & |x| \geq 1 \end{cases}$$

derivative: $|x| < 1$ 에서 $x$, $|x| \geq 1$ 에서 $\pm 1$.

### 정의 F.4: Mini-Batch Sampling Strategy

한 image 에서 $N = 64$ RoI 추출, 양성:음성 = 1:3. positive: GT 와 IoU $\geq 0.5$, negative: $0.1 \leq$ IoU $< 0.5$.

## 🔬 정리와 증명

### 정리 F.1: RoI Pooling 의 Output Size 가 입력 RoI 와 무관

**명제**: RoI 가 임의 크기여도 RoI Pooling 의 output 은 항상 $C \times H_o \times W_o$.

**증명**: RoI 영역을 $H_o \times W_o$ subwindow 로 분할 — subwindow 의 size 는 RoI 에 비례하지만 개수는 고정. 각 subwindow 에서 max-pool 은 단일 scalar 를 출력. 따라서 출력 tensor 의 shape = $(C, H_o, W_o)$. $\square$

> 💡 **함의**: 이로써 fully-connected head 가 fixed input size 를 가질 수 있어 R-CNN 의 warp 강제가 사라진다.

### 정리 F.2: Smooth-L1 의 outlier robustness

**명제**: Smooth-L1 의 gradient 는 $|x| \geq 1$ 에서 bounded (=±1), L2 의 gradient $2x$ 는 $|x|$ 에 비례.

**증명**: 정의에서 직접. Outlier ($|x| \gg 1$) 시 L2 gradient 는 $2x$ 로 폭발 → exploding gradient. Smooth-L1 은 ±1 로 saturate. 작은 error ($|x| < 1$) 시에는 L2 와 같은 quadratic — fine-grained convergence. 두 영역의 best 결합. $\square$

> 💡 **결과**: Box regression 에서 hard sample 의 gradient 가 폭발하지 않아 학습 안정 — modern detector 의 default 중 하나.

### 정리 F.3: RoI Pooling 의 Quantization Error

**명제**: RoI Pooling 의 floor quantization 은 0~1 픽셀의 spatial misalignment 를 도입한다 — 작은 객체 (≤ feature stride) detection 의 상한을 제한.

**증명 (스케치)**: stride $s = 16$ 의 backbone feature map. RoI center $(x, y) = (100.7, 50.3)$ → feature coord $(6.29, 3.14)$. floor 후 $(6, 3)$. 원본 image 상에서 $(6 \cdot 16, 3 \cdot 16) = (96, 48)$ — 약 4–5 px shift. 작은 객체 (32×32 px) 에 대해 13% 의 IoU error. $\square$

> 💡 **개선**: Mask R-CNN 의 RoI Align (Ch2-05) 이 bilinear interpolation 으로 이 quantization 제거.

### 정리 F.4: Inference Time 의 환원

**명제**: Fast R-CNN inference time $\approx T_{\text{SS}} + T_{\text{CNN-once}} + N \cdot T_{\text{RoI+head}}$, 여기서 $T_{\text{RoI+head}} \ll T_{\text{CNN}}$. 결과 PASCAL VOC ~0.32s/image (CNN forward 제외 시 0.05s).

**증명**: CNN forward 한 번 (R-CNN 의 2000 회 → 1 회). RoI Pooling + FC head 만 region 별 — 각각 ~0.1ms. 따라서 R-CNN 47s → Fast R-CNN 0.32s. $\square$

> 💡 **남은 병목**: Selective Search 의 ~2초 — Faster R-CNN (Ch2-03) 의 RPN 이 이를 제거.

## 💻 구현 검증

### 실험 1: RoI Pooling 직접 구현

```python
import torch, torch.nn.functional as F

def roi_pool_simple(feat, rois, output_size=(7, 7), spatial_scale=1/16):
    """
    feat: (1, C, H', W')
    rois: (N, 4) in image coords (x1, y1, x2, y2)
    """
    N = rois.size(0)
    H_o, W_o = output_size
    out = torch.zeros(N, feat.size(1), H_o, W_o)
    for i, (x1, y1, x2, y2) in enumerate(rois.tolist()):
        # image → feature coord (floor quantization)
        fx1, fy1 = int(x1 * spatial_scale), int(y1 * spatial_scale)
        fx2, fy2 = int(x2 * spatial_scale), int(y2 * spatial_scale)
        roi_feat = feat[0, :, fy1:fy2 + 1, fx1:fx2 + 1]
        if roi_feat.numel() == 0:
            continue
        out[i] = F.adaptive_max_pool2d(roi_feat.unsqueeze(0), output_size)[0]
    return out

feat = torch.randn(1, 256, 50, 50)
rois = torch.tensor([[100., 100., 300., 300.], [200., 50., 400., 250.]])
print(roi_pool_simple(feat, rois).shape)  # (2, 256, 7, 7)
```

### 실험 2: TorchVision RoIPool 비교

```python
from torchvision.ops import roi_pool
# torchvision 의 RoI Pool: rois 는 (N, 5), 첫 column 은 batch idx
rois_tv = torch.cat([torch.zeros(2, 1), rois], dim=1)
out_tv = roi_pool(feat, rois_tv, output_size=(7, 7), spatial_scale=1/16)
print(out_tv.shape)  # (2, 256, 7, 7)
```

### 실험 3: Smooth-L1 vs L1 vs L2

```python
import matplotlib.pyplot as plt
x = torch.linspace(-3, 3, 200)
l1 = x.abs()
l2 = 0.5 * x**2
sl1 = torch.where(x.abs() < 1, 0.5 * x**2, x.abs() - 0.5)

# loss 자체
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(x, l1, label='L1'); plt.plot(x, l2, label='L2')
plt.plot(x, sl1, label='Smooth-L1', linewidth=2)
plt.legend(); plt.title('Loss')

# gradient
plt.subplot(1, 2, 2)
plt.plot(x, x.sign(), label="d L1 / dx")
plt.plot(x, x, label="d L2 / dx")
plt.plot(x, x.clamp(-1, 1), label='d Smooth-L1 / dx', linewidth=2)
plt.legend(); plt.title('Gradient')
# Smooth-L1 의 gradient 가 |x|<1 에서 L2, |x|>1 에서 L1 의 좋은 점만 결합
```

### 실험 4: Multi-Task Loss 손 구현

```python
class FastRCNNLoss(torch.nn.Module):
    def __init__(self, n_classes, lambd=1.0):
        super().__init__()
        self.K = n_classes; self.lambd = lambd
    def forward(self, cls_logits, bbox_pred, gt_class, gt_bbox):
        """
        cls_logits: (N, K+1) — K class + background
        bbox_pred:  (N, K, 4) — class-specific box
        gt_class:   (N,) in {0, ..., K}
        gt_bbox:    (N, 4) — encoded target
        """
        L_cls = F.cross_entropy(cls_logits, gt_class)
        # foreground 만 box loss
        fg = gt_class > 0
        if fg.sum() == 0:
            return L_cls
        # class-specific box prediction 추출
        pred_fg = bbox_pred[fg, gt_class[fg]]   # (N_fg, 4)
        target_fg = gt_bbox[fg]
        L_loc = F.smooth_l1_loss(pred_fg, target_fg, reduction='mean')
        return L_cls + self.lambd * L_loc

loss_fn = FastRCNNLoss(n_classes=20)
cls = torch.randn(64, 21); box = torch.randn(64, 20, 4)
gt_c = torch.randint(0, 21, (64,)); gt_b = torch.randn(64, 4)
print(loss_fn(cls, box, gt_c, gt_b))
```

## 🔗 실전 활용

- **TorchVision Faster R-CNN**: RoI Pooling 의 직접 후예 (RoI Align 으로 강화)
- **Detectron2 / mmdetection**: Fast R-CNN 의 multi-task loss + RoI head 가 standard pattern
- **Pose / 3D detection**: 같은 multi-task framework 으로 keypoint / 3D box head 추가
- **Smooth-L1 의 후예**: GIoU/CIoU loss (Ch1-02) 로 점진 대체되나 일부 detector 에서 유지

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Selective Search 의존** | 외부 proposal | 학습 불가, dataset shift 취약 |
| **RoI Pooling quantization** | floor → 픽셀 정렬 오차 | mask AP 에 fatal (Ch2-05 RoI Align) |
| **Class-specific box pred** | regression head 가 class 마다 4 dim | parameter 수 증가 |
| **Static scale** | single feature level | 작은 object 약점 (Ch2-04 FPN) |

## 📌 핵심 정리

$$\boxed{\text{Fast R-CNN: } \text{CNN(I)} \to F \xrightarrow{\text{RoI Pool}_{\{r_i\}}} \{\phi_i\} \to \text{multi-task head}}$$

$$\boxed{L = L_{\text{cls}}(p, u) + \lambda \cdot \mathbb{1}[u \geq 1] \cdot L_{\text{loc}}(t^u, v)}$$

| 혁신 | 해결한 R-CNN 한계 |
|------|------------------|
| **RoI Pooling** | per-region CNN forward |
| **Multi-task loss** | multi-stage training |
| **Smooth-L1** | exploding gradient |
| **Single-pass CNN** | 2000× redundancy |

남은 한계: Selective Search → Faster R-CNN.

## 🤔 생각해볼 문제

### 문제 1 (기초): RoI Pooling 의 receptive field 계산

backbone stride $s = 16$, RoI 가 image 상에서 $(0, 0, 224, 224)$ 일 때 RoI Pooling 의 7×7 output 의 각 cell 이 image 상에서 어느 영역에 대응하는가?

<details>
<summary>해설</summary>

Image RoI: $224 \times 224$ → feature coord: $14 \times 14$. 7×7 subwindow 분할 시 각 subwindow = $2 \times 2$ feature cells = $32 \times 32$ image pixels.

Cell $(i, j)$ ($0 \leq i, j < 7$) 의 receptive field: image $[32j, 32j+32) \times [32i, 32i+32)$.

이 정렬 오차 (32 pixel block 단위) 가 mask AP 에 치명적. Mask R-CNN 의 RoI Align 이 bilinear 으로 sub-pixel 정렬.

</details>

### 문제 2 (심화): $\lambda$ 의 균형 — 왜 1 인가?

Fast R-CNN paper 는 $\lambda = 1$ 로 cls loss 와 loc loss 의 weight 를 동일하게 둔다. 두 loss 가 자연스럽게 같은 magnitude 가 되는 이유는?

<details>
<summary>해설</summary>

Cls loss: cross-entropy. typical magnitude $\approx \log K \approx \log 21 \approx 3$ (random init).

Loc loss: smooth-L1 sum over 4 dims. encode 후 normalized target 의 typical $|t_i| \approx 0.1 - 0.5$ → 4-dim sum $\approx 0.5 - 1.0$.

학습 도중에 둘 다 비슷한 magnitude 로 수렴. $\lambda = 1$ 이 합리적. 다만 dataset 에 따라 이 balance 가 깨질 수 있어, RetinaNet 등은 $\lambda$ 를 명시적으로 ablation.

Modern detector 는 GIoU loss (-log scale 가 다름) + Focal Loss (cls loss magnitude 가 작음) 로 다시 balance 필요.

</details>

### 문제 3 (논문 비평): RoI Pooling 의 max-pool 이 정말 최적인가?

RoI Pooling 의 각 subwindow 에서 max-pool 을 쓴다. average-pool 이나 weighted-pool (attention) 은 어떤 trade-off 를 갖는가?

<details>
<summary>해설</summary>

**Max-pool 장점**: translation invariance (작은 shift 에 robust), strongest activation 보존 (object existence).
**Max-pool 단점**: 위치 정보 손실, gradient 가 일부에만 흐름.

**Average-pool**: 모든 픽셀 가중 동일 → background 가 noise 처럼 섞임. Detection 에서 일반적으로 max 보다 약함.

**Attention pooling** (학습 가능): RoI 안의 feature 를 가중평균. Cascade R-CNN 등 최근 연구에서 시도. 그러나 단순 max-pool 의 robustness 와 efficiency 가 보통 충분.

**RoI Align (Ch2-05)**: max/avg 보다 bilinear interpolation 의 sub-pixel 정확성이 더 큰 영향 — pooling 방식 자체보다 sampling location 의 정확성이 mask quality 결정.

</details>

---

<div align="center">

[◀ 이전](./01-rcnn.md) | [📚 README](../README.md) | [다음 ▶](./03-faster-rcnn.md)

</div>
