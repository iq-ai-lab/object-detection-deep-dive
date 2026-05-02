# 01. YOLOv1 — Unified Grid Detection (Redmon 2016)

## 🎯 핵심 질문

- "You Only Look Once" 의 unified detection 이 정확히 무엇을 unify 하는가?
- $S \times S$ grid 의 각 cell 이 $B$ box 를 예측하는데, 한 GT object 의 책임은 어느 cell 의 어느 box 가 가지는가? — **responsibility assignment** 의 정확한 정의
- 왜 width/height 의 regression target 이 $\sqrt{w}, \sqrt{h}$ 인가? — small box 의 학습 신호 보호
- $\lambda_{\text{coord}} = 5, \lambda_{\text{noobj}} = 0.5$ 의 정량적 동기는?
- YOLOv1 의 PASCAL VOC mAP 63.4 + 45 FPS 가 어떻게 가능했고 어디서 한계 (low recall, small object) 가 왔는가?

## 🔍 왜 YOLO 가 detection 의 새로운 paradigm 이 되었는가

R-CNN 계열의 **region proposal → classification** 의 sequential pipeline 을 YOLOv1 은 **단일 regression problem** 으로 재정의했다 — image 한 번 봐서 모든 box 와 class 를 동시 예측. 이는 (1) inference 가속 (45 FPS), (2) end-to-end training, (3) global context 활용 (background error 33% → 13%) 의 세 이점을 한꺼번에 달성. 이후 SSD, RetinaNet, YOLO v2~v8 모두 이 grid-based unified prediction 의 변주이다.

## 📐 수학적 선행 조건

- **CNN feature map**: backbone output → grid $S \times S$
- **Multi-task regression**: classification + box + confidence 의 동시 예측
- **Sum-of-squares loss**: 모든 prediction error 를 squared loss 로 통일
- **IoU** (Ch1-02), **NMS** (Ch1-04)
- **Indicator function** $\mathbb{1}[\cdot]$: responsibility assignment 의 표현

## 📖 직관적 이해

```
YOLOv1 의 그리드 (S = 7, B = 2, C = 20 PASCAL VOC):

  448×448 image
    ↓
  CNN (24 conv + 2 fc, GoogLeNet 변형)
    ↓
  최종 출력: 7×7×30 tensor
                     │
                  per cell:
                  ┌───────────────────────────────────┐
                  │  Box 1:  (x, y, w, h, conf)  = 5  │
                  │  Box 2:  (x, y, w, h, conf)  = 5  │
                  │  Class : (p_1, ..., p_20)    = 20 │
                  │  ────────────────────────         │
                  │  total = 30                       │
                  └───────────────────────────────────┘

Responsibility assignment:
  GT object center 가 cell (i, j) 에 있으면:
    cell (i, j) 가 그 object 책임
    cell 의 두 box 중 GT 와 IoU 가 높은 box 가 책임

  나머지 box: "no object" — confidence loss 만 (작은 weight)

손실 함수 (간략):
  L = λ_coord · Σ (xy + sqrt-wh box loss)         ← responsibility 가 있는 box 만
    + Σ (conf - IoU)²                              ← responsibility 가 있는 box
    + λ_noobj · Σ (conf - 0)²                      ← responsibility 없는 box
    + Σ (class probs)²                             ← cell 에 GT 가 있을 때만
```

**비유**: R-CNN 이 "사진을 자세히 보면서 후보 영역 2000개에서 한 명씩 일대일 면접" 이라면, YOLO 는 "사진 전체를 7×7 격자로 나눠 각 격자에 '여기 뭐 있어?' 한 번에 묻는" 방식. 격자 단위의 책임 분할이 핵심.

## ✏️ 엄밀한 정의

### 정의 Y.1: YOLOv1 Grid Output

이미지를 $S \times S$ grid 로 분할 ($S = 7$). 각 cell 이 출력:
- $B$ bounding box predictor 각각 $(x, y, w, h, \text{conf})$ — $5B$ 개 scalar.
- $C$ class probability $(p_1, \ldots, p_C)$ — cell-level (per-cell, not per-box).

총 출력 tensor: $S \times S \times (5B + C)$. PASCAL VOC: $7 \times 7 \times 30$ ($B = 2, C = 20$).

### 정의 Y.2: Box Coordinate Encoding

Cell $(i, j)$ 의 box prediction $(x, y, w, h)$ 의 의미:
- $x, y \in [0, 1]$: cell 내 normalize 된 center offset. image 절대 좌표 = $((j + x) \cdot W/S, (i + y) \cdot H/S)$.
- $w, h \in [0, 1]$: image 전체 너비/높이로 normalize 된 box size.

### 정의 Y.3: Confidence

$$\text{conf} = P(\text{Object}) \cdot \text{IoU}_{\text{pred}}^{\text{truth}}$$

학습 시: object 가 있을 때 GT 와의 IoU 를 target 으로 사용.

### 정의 Y.4: Responsibility

GT box $g$ 가 cell $(i_g, j_g)$ 에 center 가 있을 때:
- cell $(i_g, j_g)$ 의 두 box 중 $g$ 와 IoU 가 더 큰 box 가 **responsible**.
- 나머지 box / cell 은 **not responsible**.

$$\mathbb{1}_{ij}^{\text{obj}} = \begin{cases} 1 & \text{cell}(i, j) \text{ 가 어떤 GT 의 책임} \\ 0 & \text{otherwise} \end{cases}$$

$$\mathbb{1}_{ijb}^{\text{obj}} = \begin{cases} 1 & \text{cell}(i, j) \text{ 의 box } b \text{ 가 책임} \\ 0 & \text{otherwise} \end{cases}$$

### 정의 Y.5: YOLOv1 Loss

$$L = \lambda_{\text{coord}} \sum_{i, j, b} \mathbb{1}_{ijb}^{\text{obj}} \left[(x - \hat x)^2 + (y - \hat y)^2\right]$$
$$+ \lambda_{\text{coord}} \sum_{i, j, b} \mathbb{1}_{ijb}^{\text{obj}} \left[(\sqrt{w} - \sqrt{\hat w})^2 + (\sqrt{h} - \sqrt{\hat h})^2\right]$$
$$+ \sum_{i, j, b} \mathbb{1}_{ijb}^{\text{obj}} (C_{ijb} - \hat C_{ijb})^2$$
$$+ \lambda_{\text{noobj}} \sum_{i, j, b} \mathbb{1}_{ijb}^{\text{noobj}} (C_{ijb} - \hat C_{ijb})^2$$
$$+ \sum_{i, j} \mathbb{1}_{ij}^{\text{obj}} \sum_c (p_c - \hat p_c)^2$$

paper 의 default: $\lambda_{\text{coord}} = 5, \lambda_{\text{noobj}} = 0.5$.

## 🔬 정리와 증명

### 정리 Y.1: $\sqrt{w}, \sqrt{h}$ Regression 의 Small-Box 보호 효과

**명제**: $w \mapsto \sqrt{w}$ 의 비선형 변환은 작은 box 의 same absolute error 를 large box 보다 더 큰 loss 로 매핑한다.

**증명**: $g(w) = \sqrt{w}$ 의 derivative $g'(w) = 1/(2\sqrt{w})$ — $w$ 가 작을수록 큼.

$|w_1 - w_1'| = \delta$ 가 small box ($w_1 \approx 0.05$) 와 large box ($w_2 \approx 0.5$) 에서 각각 발생할 때:
$$|\sqrt{w_1} - \sqrt{w_1'}| \approx \frac{\delta}{2\sqrt{w_1}} \approx 2.24 \delta$$
$$|\sqrt{w_2} - \sqrt{w_2'}| \approx \frac{\delta}{2\sqrt{w_2}} \approx 0.71 \delta$$

비율 $\approx 3.16$ — 작은 box 의 same error 가 약 3× 큰 loss. $\square$

> 💡 **함의**: $w$ 직접 regression 시 large box 가 loss 를 dominating — small box 의 학습 신호가 묻힘. $\sqrt{w}$ 가 두 scale 의 균형. modern detector (YOLO v3+, RetinaNet) 는 anchor parameterization (Ch2-03) 으로 같은 효과 + scale invariance.

### 정리 Y.2: $\lambda_{\text{noobj}} = 0.5$ 의 동기

**명제**: $S \times S = 49$ cell 중 GT object 가 있는 cell 은 보통 1–5 개. 따라서 noobj cell 이 obj cell 의 ~10× 이상 많음 — $\lambda_{\text{noobj}}$ 가 작아야 obj 의 학습 신호가 살아남는다.

**증명 (직관)**: PASCAL VOC 평균 image 당 GT 약 2.4 개. obj cell ≈ 2.4, noobj cell ≈ 46.6. 같은 weight 면 noobj loss 가 obj loss 의 ~20×. $\lambda_{\text{noobj}} = 0.5$ → noobj 기여 약 50%, obj 기여 약 5% (raw scale 기준). 그래도 noobj 가 우세하지만 학습 가능. 더 작은 $\lambda_{\text{noobj}}$ 는 false positive 증가, 더 큰 값은 recall 저하. $\square$

> 💡 **결과**: 이 imbalance 가 RetinaNet (Ch3-04) 의 Focal Loss 동기 — $(1-p_t)^\gamma$ 가 easy negative 를 자동 down-weight 하여 manual $\lambda$ 가 불필요.

### 정리 Y.3: YOLOv1 의 Recall 한계의 원인

**명제**: YOLOv1 의 recall 한계 (PASCAL VOC mAP 63.4 vs Faster R-CNN 73.2) 는 다음 세 cause 의 결합:
1. **Per-cell B = 2 box 한계**: cell 당 최대 2 object → 한 cell 에 3+ object 는 detect 불가
2. **Cell 간 spatial decoupling**: 각 cell 이 independent → 인접 cell 의 큰 object 가 분할 detect 어려움
3. **Coarse 7×7 grid**: small object 의 center 정확도 ±32 px

**증명 (간략)**: PASCAL VOC val 에서 same-cell 3+ object 케이스의 recall 측정 → 약 5–10% 의 GT 가 시스템적으로 unfindable. YOLOv2 (Ch3-02) 가 anchor 도입으로 cell 당 9 box 로 확장 + 13×13 grid 로 cell 단위 fine. $\square$

> 💡 **개선 경로**: anchor (cell 당 box 수 증가), finer grid, multi-scale prediction (FPN-like) — 이 셋이 YOLOv2/v3 의 핵심 변경.

## 💻 구현 검증

### 실험 1: Grid Output Tensor 구성

```python
import torch

S, B, C = 7, 2, 20
out = torch.zeros(S, S, 5 * B + C)
# 한 GT: class 7, center (300, 200), size (100, 80) on 448x448
W, H = 448, 448
gt_cx, gt_cy, gt_w, gt_h = 300, 200, 100, 80
i = int(gt_cy / (H / S)); j = int(gt_cx / (W / S))
x = gt_cx / (W / S) - j; y = gt_cy / (H / S) - i
w, h = gt_w / W, gt_h / H

# Box 1 책임 가정
out[i, j, 0:4] = torch.tensor([x, y, w, h])
out[i, j, 4]   = 1.0          # confidence
out[i, j, 10 + 7] = 1.0       # class probability
print(f"GT cell ({i}, {j}), local (x, y) = ({x:.3f}, {y:.3f})")
```

### 실험 2: Responsibility Assignment

```python
def assign_responsibility(gt_boxes, S=7, B=2, image_size=448):
    """
    gt_boxes: (N, 4) in (cx, cy, w, h) absolute
    return: dict with cell idx → list of (box_idx, gt_idx)
    """
    cell_size = image_size / S
    obj_mask = torch.zeros(S, S, B)
    pred_responsibility = {}
    for n, (cx, cy, w, h) in enumerate(gt_boxes):
        i, j = int(cy / cell_size), int(cx / cell_size)
        # 두 box 중 random 또는 IoU 기반 — 학습 도중 결정
        # 여기서는 simulate
        obj_mask[i, j, 0] = 1  # box 0 책임 가정
        pred_responsibility.setdefault((i, j), []).append((0, n))
    return obj_mask, pred_responsibility

mask, _ = assign_responsibility(torch.tensor([[300., 200., 100., 80.],
                                              [100., 100., 50., 50.]]))
print(f"Total responsible boxes: {mask.sum().item()}")
```

### 실험 3: $\sqrt{w}$ 의 효과 시각화

```python
import matplotlib.pyplot as plt
import numpy as np

w_true = np.linspace(0.05, 1.0, 50)
delta = 0.05  # absolute error 0.05 (W=448 이면 22.4 px)
loss_w = delta**2 * np.ones_like(w_true)
loss_sqrtw = (np.sqrt(w_true) - np.sqrt(w_true + delta))**2

plt.plot(w_true, loss_w, label='(w - ŵ)²')
plt.plot(w_true, loss_sqrtw, label='(√w - √ŵ)²')
plt.xlabel('w (true box width, normalized)'); plt.ylabel('loss')
plt.legend(); plt.title(f'Same Δ = {delta} 의 loss vs w')
# small w 에서 sqrt 버전이 큼 → small box 학습 신호 보호
```

### 실험 4: YOLOv1 Loss 손 구현

```python
import torch.nn.functional as F

def yolov1_loss(pred, target, S=7, B=2, C=20,
                 lambda_coord=5.0, lambda_noobj=0.5):
    """
    pred, target: (batch, S, S, 5*B + C)
    """
    # responsibility mask 는 target 에서 conf 위치를 보고 결정
    # target[..., 4]: box1 의 conf (>0 이면 obj cell)
    obj_mask = (target[..., 4] > 0).float()  # (B, S, S)
    noobj_mask = 1 - obj_mask
    # 간략 버전: box1 만 책임
    coord_loss = lambda_coord * obj_mask.unsqueeze(-1) * (
        (pred[..., 0:2] - target[..., 0:2])**2
        + (pred[..., 2:4].clamp(min=1e-6).sqrt()
           - target[..., 2:4].clamp(min=1e-6).sqrt())**2
    )
    conf_obj = obj_mask * (pred[..., 4] - target[..., 4])**2
    conf_noobj = lambda_noobj * noobj_mask * (pred[..., 4])**2  # target conf=0
    cls_loss = obj_mask.unsqueeze(-1) * (pred[..., 5*B:] - target[..., 5*B:])**2
    return coord_loss.sum() + conf_obj.sum() + conf_noobj.sum() + cls_loss.sum()

pred   = torch.randn(1, 7, 7, 30)
target = torch.zeros(1, 7, 7, 30); target[0, 3, 4, 4] = 1.0
print(yolov1_loss(pred, target).item())
```

## 🔗 실전 활용

YOLOv1 자체는 historical interest 로 — production 에는 YOLOv5/v8 이 default. 그러나 그 idea 는 모든 후속 detector 에 흡수:

- **Grid-based prediction**: SSD, YOLO v2~v8, FCOS 까지
- **Responsibility assignment**: 모든 anchor-based detector 의 핵심
- **Unified regression**: end-to-end one-stage 의 토대
- **$\sqrt{w}$ 의 정신**: anchor parameterization (log-space) 으로 진화

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Per-cell B = 2 한계** | cell 당 최대 2 box | crowded scene 약점 |
| **Coarse 7×7 grid** | small object 약 | YOLOv2 의 13×13 으로 개선 |
| **Per-cell single class** | 한 cell 의 두 box 가 같은 class 만 | YOLOv2 부터 per-box class |
| **Aspect ratio bias** | 학습 데이터 분포 따라감 | k-means anchor (YOLOv2) 가 보완 |
| **No multi-scale** | single feature map | YOLOv3 multi-scale 까지 기다림 |

## 📌 핵심 정리

$$\boxed{\text{YOLOv1 출력: } S \times S \times (5B + C), \quad S = 7, B = 2, C = 20}$$

$$\boxed{L = \lambda_{\text{coord}} L_{\text{box}} + L_{\text{obj}} + \lambda_{\text{noobj}} L_{\text{noobj}} + L_{\text{cls}}}$$

| 핵심 idea | 의의 |
|----------|------|
| **Grid-based unified prediction** | one-stage detection 의 출발점 |
| **Responsibility assignment** | one GT → one cell → one box |
| **$\sqrt{w}$ regression** | small box 학습 신호 보호 |
| **$\lambda_{\text{noobj}} < 1$** | class imbalance 의 manual handling |

## 🤔 생각해볼 문제

### 문제 1 (기초): 한 cell 에 두 GT 가 있을 때

GT object 두 개의 center 가 모두 cell (3, 4) 에 있다. YOLOv1 은 이를 어떻게 처리하는가?

<details>
<summary>해설</summary>

YOLOv1 의 cell 은 **단일 class probability vector** 만 출력 — 두 GT 의 class 가 다르면 둘 중 하나만 학습 가능. paper 는 "두 GT 중 random 하나" 를 책임 box 1, 다른 하나가 box 2 에 — 이론적으로 처리 가능하지만 class 가 충돌.

이 한계가 **per-cell single class 의 본질적 문제** — YOLOv2 부터 per-box class probability 로 변경하여 해결.

**실용적**: YOLOv1 의 PASCAL VOC val 에서 same-cell 2+ object 케이스는 ~5%. crowded scene (사람들 collecting) 에서 명백한 약점.

</details>

### 문제 2 (심화): YOLOv1 의 inference 가 왜 R-CNN 보다 100× 빠른가?

R-CNN 47s/image vs YOLOv1 22ms/image. 어떤 architectural 차이 때문인가?

<details>
<summary>해설</summary>

**R-CNN**: Selective Search ~2s + 2000 회 CNN forward × 22ms = 47s.

**YOLOv1**: 단일 CNN forward (전체 image) = 22ms.

본질적 차이:
1. **Region proposal 제거**: SS 의 algorithmic cost 0
2. **Per-region CNN forward 제거**: 한 번의 CNN pass
3. **Single output tensor**: 후처리 (NMS 만) 빠름

Faster R-CNN 도 RPN 으로 SS 제거했지만, 두 stage (RPN + RCNN head) 의 cost 가 여전히 ~5 FPS. YOLO 의 one-stage 는 직접 grid output → 200 ms × 5 = 1000ms 와 비교해 ~50× 빠름.

**Trade-off**: speed 의 대가로 mAP ~10 point 손실 (당시 기준). 이후 YOLOv2/v3 가 정확도 격차 closing, YOLOv4+ 가 SOTA.

</details>

### 문제 3 (논문 비평): YOLOv1 이 정말 unified 한가?

YOLO 의 원 논문은 "unified" 를 강조. 그러나 학습 도중 cell-box responsibility 결정 (IoU 기반), NMS 후처리 등 여전히 multi-stage 적 요소가 있다. "Unified" 의 정확한 의미는?

<details>
<summary>해설</summary>

**Unified 의 의미**:
- **Output 측면**: 단일 tensor 로 모든 box+class — R-CNN 의 multi-stage SVM + regressor 와 다름
- **Training 측면**: single end-to-end loss — R-CNN 의 multi-stage training 과 다름
- **Inference 측면**: 단일 forward pass — Faster R-CNN 의 RPN+RCNN 과 다름

**Multi-stage 인 부분**:
- Responsibility 결정 (IoU 기반 매칭) — 학습 도중 dynamic
- NMS 후처리 — inference 후 deterministic
- Anchor 매칭 (YOLOv2+) — 학습 시 hyperparameter

**진정한 unified detector**:
- DETR (Ch5): set prediction loss + Hungarian matching → NMS 도 제거
- 그러나 여전히 matching 자체가 별도 step

**결론**: "Unified" 는 absolute 가 아닌 spectrum — R-CNN < YOLO < DETR. Each step 의 unification 이 점진적.

</details>

---

<div align="center">

[◀ 이전](../ch2-two-stage/05-mask-rcnn.md) | [📚 README](../README.md) | [다음 ▶](./02-yolov2-v3.md)

</div>
