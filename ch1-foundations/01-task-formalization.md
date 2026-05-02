# 01. Detection Task 의 Formalization

## 🎯 핵심 질문

- Object detection 의 입출력은 정확히 어떤 수학적 객체인가?
- 왜 출력이 fixed-size vector 가 아니라 **variable-size set** 인가? 이것이 model architecture 에 어떤 제약을 거는가?
- Bounding box 의 두 표기법 $(x, y, w, h)$ vs $(x_1, y_1, x_2, y_2)$ 는 어떤 trade-off 를 갖고 어디서 어떤 표기를 쓰는가?
- Detection 이 classification 과 segmentation 의 중간이라고 할 때, 그 "중간" 의 수학적 의미는?
- 평가 metric 으로 IoU 와 mAP 가 왜 표준이 되었는가?

## 🔍 왜 이 formalization 이 detection 의 출발점인가

모든 detection 알고리즘 — R-CNN, YOLO, DETR, SAM — 의 설계 결정은 **"어떤 출력 공간에서 어떤 loss 로 어떤 prediction 을 만들 것인가"** 의 변주이다. 출력이 set 이라는 사실 하나가:

1. **Set prediction loss** (DETR) — Hungarian matching 의 동기
2. **NMS** — 중복 prediction 의 사후 처리
3. **Anchor / grid responsibility** — 어느 prediction 이 어느 GT 를 담당할지 결정하는 mechanism
4. **mAP** — 순서 무관 set 평가 metric

을 모두 도출한다. Formalization 을 명확히 하지 않으면 "왜 NMS 가 필요한가" 같은 질문에 답할 수 없다.

## 📐 수학적 선행 조건

- **Set theory**: ordered tuple vs unordered set, multiset
- **Probability simplex**: $\Delta^{C-1} = \{p \in \mathbb{R}^C_{\geq 0} : \sum_c p_c = 1\}$
- **Convex set**: bounding box 는 axis-aligned rectangle (convex)
- **Permutation group** $\mathfrak{S}_N$: set 의 순서 무관성을 다룰 때 사용 (Ch5 Hungarian)
- **CNN feature map** (선행 레포): $f_\theta : \mathbb{R}^{H \times W \times 3} \to \mathbb{R}^{H' \times W' \times C}$

## 📖 직관적 이해

```
┌──────────────────────────────────────────────────────┐
│ Image I  ─────►  Detection Model  ─────►  Output Set │
│                                                       │
│  ┌─────┐                                              │
│  │ 🐶  │           f_θ                                │
│  │  🚗 │      ─────────────►   {(b₁, "dog",   0.92), │
│  │     │                        (b₂, "car",   0.88)} │
│  └─────┘                        ▲                     │
│                                 │                      │
│   N (GT 수) ≠ N̂ (예측 수)       set, not list         │
└──────────────────────────────────────────────────────┘

Bbox 두 표기법:

  (cx, cy, w, h)            (x₁, y₁, x₂, y₂)
  • center + size            • top-left + bottom-right
  • regression target 친화    • IoU/clip 친화
  • YOLO output              • torchvision standard
  
  변환:  x₁ = cx - w/2,  y₁ = cy - h/2
         x₂ = cx + w/2,  y₂ = cy + h/2
```

**비유**: 분류는 "이게 뭐야?" (사진 한 장 → 한 라벨), segmentation 은 "픽셀마다 뭐야?" (사진 → 픽셀 라벨 맵), detection 은 "어디에 뭐가 몇 개 있어?" (사진 → 가변 길이 사물 목록).

## ✏️ 엄밀한 정의

### 정의 1.1: Object Detection Task

이미지 공간 $\mathcal{I} = \mathbb{R}^{H \times W \times 3}$, 클래스 집합 $\mathcal{C} = \{1, \ldots, C\}$ 에 대해 ground-truth 출력은 다음과 같은 **유한 multiset** 이다:
$$Y = \{(b_i, c_i)\}_{i=1}^{N}, \quad b_i \in [0, W] \times [0, H] \times \mathbb{R}_{>0} \times \mathbb{R}_{>0}, \quad c_i \in \mathcal{C}$$

여기서 $N = N(I)$ 는 image-dependent 한 가변 양수이다. 모델 $f_\theta$ 는 다음을 출력한다:
$$\hat Y = \{(\hat b_j, \hat c_j, \hat s_j)\}_{j=1}^{\hat N}, \quad \hat s_j \in [0, 1]$$

여기서 $\hat s_j$ 는 **confidence score** 이고, $\hat N$ 은 모델이 결정하는 prediction 개수이다.

### 정의 1.2: Bounding Box 두 표기법

- **Center-size form**: $b = (c_x, c_y, w, h)$, $c_x, c_y$ 는 box 중심, $w, h$ 는 너비/높이.
- **Corner form**: $b = (x_1, y_1, x_2, y_2)$, $(x_1, y_1)$ top-left, $(x_2, y_2)$ bottom-right.

상호 변환은 정의대로 $x_1 = c_x - w/2$ 등.

### 정의 1.3: Intersection over Union (IoU)

두 box $A, B$ 에 대해:
$$\text{IoU}(A, B) := \frac{|A \cap B|}{|A \cup B|} = \frac{|A \cap B|}{|A| + |B| - |A \cap B|} \in [0, 1]$$

### 정의 1.4: True Positive / False Positive (single class)

IoU threshold $\tau$ 에 대해, prediction $\hat b$ 와 GT $b$ 의 매칭은:
- 같은 class, $\text{IoU}(\hat b, b) \geq \tau$, **그리고** $b$ 가 아직 다른 prediction 에 매칭되지 않음 → TP
- 그 외 → FP
- 매칭되지 못한 GT → FN

## 🔬 정리와 증명

### 정리 1.1: Detection 의 두 표기법은 서로 가역이다 (trivial)

**명제**: $\phi : (c_x, c_y, w, h) \mapsto (c_x - w/2, c_y - h/2, c_x + w/2, c_y + h/2)$ 는 $w, h > 0$ 영역에서 bijective 이다.

**증명**: 변수 순서를 $(c_x, w, c_y, h)$ 로 재배열하면 Jacobian 이 block-diagonal 이 된다:
$$J' = \begin{pmatrix} J_x & 0 \\ 0 & J_y \end{pmatrix}, \quad J_x = J_y = \begin{pmatrix} 1 & -1/2 \\ 1 & 1/2 \end{pmatrix}$$

각 block 의 행렬식 $\det J_x = 1 \cdot \tfrac{1}{2} - (-\tfrac{1}{2}) \cdot 1 = 1$. 따라서 $\det J' = 1 \cdot 1 = 1 \neq 0$ — invertible, $\phi$ 는 bijective. $\square$

> 💡 **함의**: 두 표기법은 정보 손실 없이 변환된다. 그러나 numerical stability 와 loss formulation 의 편의성에 따라 선택이 갈린다 (Ch1-02 의 GIoU 는 corner form 이 자연).

### 정리 1.2: Detection Output 의 Set 성질이 NMS 를 강제한다

**명제**: 어떤 detector $f_\theta$ 가 image $I$ 의 같은 object 에 대해 두 prediction $(\hat b_1, c, \hat s_1), (\hat b_2, c, \hat s_2)$ 을 모두 출력하고 $\text{IoU}(\hat b_1, \hat b_2) > \tau_{\text{eval}}$ 일 때, 정의 1.4 에 따라 둘 중 하나는 FP 가 된다.

**증명**: GT box $b$ 가 하나뿐이고 $\hat b_1, \hat b_2$ 모두 $b$ 와 IoU $\geq \tau$ 라 하자. 정의 1.4 의 매칭 규칙은 GT 당 하나의 prediction 만 TP 로 인정. confidence sort 후 첫 번째만 매칭, 두 번째는 자동으로 FP. $\square$

> ⚠️ **결론**: detector 가 같은 object 에 대해 multiple prediction 을 내면 mAP 가 손해. 이를 inference 시 사후 처리하는 알고리즘이 NMS (Ch1-04). DETR (Ch5) 은 set prediction loss 로 training-time 에 이를 해결.

## 💻 NumPy / PyTorch 구현 검증

### 실험 1: Bounding Box 표기법 변환

```python
import torch

def xywh_to_xyxy(boxes):
    """(cx, cy, w, h) → (x1, y1, x2, y2)"""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], dim=-1)

def xyxy_to_xywh(boxes):
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1], dim=-1)

# 가역성 검증
b = torch.tensor([[100., 100., 50., 80.], [200., 150., 60., 60.]])
recovered = xyxy_to_xywh(xywh_to_xyxy(b))
print(f"Max diff: {(b - recovered).abs().max().item():.2e}")  # ~0.0
```

### 실험 2: IoU 계산 (vectorized)

```python
def box_iou(boxes1, boxes2):
    """boxes: (N, 4) and (M, 4) in xyxy → (N, M) IoU"""
    a1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    a2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = a1[:, None] + a2[None, :] - inter
    return inter / union.clamp(min=1e-6)

# 자기 자신과의 IoU = 1
b = torch.tensor([[10., 10., 50., 50.]])
print(f"Self IoU: {box_iou(b, b).item()}")  # 1.0
```

### 실험 3: TP/FP 매칭 알고리즘

```python
def match_predictions(preds, gts, iou_thresh=0.5):
    """
    preds: list of (box, score), sorted by score desc
    gts:   list of box
    return: list of "TP" or "FP" per prediction
    """
    matched = set()
    out = []
    for pbox, _ in preds:
        if not gts:
            out.append("FP"); continue
        ious = box_iou(pbox.unsqueeze(0),
                       torch.stack(gts))[0]
        best = int(ious.argmax())
        if ious[best] >= iou_thresh and best not in matched:
            matched.add(best); out.append("TP")
        else:
            out.append("FP")
    return out

# 예: 정확히 같은 박스 두 번 예측 → 두 번째는 FP
gt = [torch.tensor([10., 10., 50., 50.])]
preds = [
    (torch.tensor([12., 12., 52., 52.]), 0.95),
    (torch.tensor([11., 11., 51., 51.]), 0.90),
]
print(match_predictions(preds, gt))  # ['TP', 'FP']
```

### 실험 4: Output Set 의 Variable Size 시뮬레이션

```python
# 모델이 image 별로 다른 수의 detection 을 내는 것을 흉내
def random_detections(n_max=10):
    n = torch.randint(0, n_max + 1, (1,)).item()
    boxes = torch.rand(n, 4) * 100
    boxes = torch.cat([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], 1)
    scores = torch.rand(n)
    classes = torch.randint(0, 80, (n,))
    return boxes, classes, scores

for img_id in range(3):
    b, c, s = random_detections()
    print(f"Image {img_id}: {len(b)} detections")
# 출력 길이가 매번 다름 — fixed-size tensor 로 batch 하기 위해 padding 필요
```

## 🔗 실전 활용

- **YOLO 계열**: center-size $(c_x, c_y, w, h)$ 를 grid-relative 로 출력, sigmoid + log-space 로 안정화
- **Faster R-CNN / DETR / TorchVision**: corner $(x_1, y_1, x_2, y_2)$ 를 standard 로 — IoU 계산이 자연
- **mmdetection / detectron2**: 두 표기 모두 지원, dataset format 에 따라 선택
- **COCO format**: $(x_1, y_1, w, h)$ — top-left + size 의 hybrid (역사적 이유)

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의사항 |
|------|------|---------|
| **Axis-aligned box** | 모든 box 가 image axis 정렬 | 회전된 객체 (선박·텍스트) 는 oriented box 필요 |
| **Bounded N** | $\hat N$ 이 유한 (구현상 100~수천) | crowded scene 에서 prediction cap 이 recall 제한 |
| **Class disjoint** | 한 box 가 정확히 한 class | multi-label 시 별도 head 필요 |
| **Confidence calibration** | $\hat s$ 가 $P(\text{TP})$ 를 근사 | uncalibrated → mAP curve 모양 왜곡 |

## 📌 핵심 정리

$$\boxed{\text{Output: } \hat Y = \{(\hat b_j, \hat c_j, \hat s_j)\}_{j=1}^{\hat N} \text{ — variable-size set}}$$

$$\boxed{\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}, \quad \text{TP } \iff \text{ class match} \land \text{IoU} \geq \tau \land \text{GT unmatched}}$$

| 개념 | 정의 | 함의 |
|------|------|------|
| **Variable output set** | $\hat N$ image-dependent | NMS · set prediction 의 동기 |
| **xywh vs xyxy** | bijective | regression vs IoU 편의 trade-off |
| **IoU threshold $\tau$** | TP 결정 기준 | mAP@.5 vs mAP@[.5:.95] 의 구분 |
| **Confidence $\hat s$** | matching 우선순위 | calibration 이 PR curve 모양 결정 |

## 🤔 생각해볼 문제

### 문제 1 (기초): xywh 와 xyxy 의 numerical 차이

$(c_x, c_y, w, h) = (100, 100, 50, 80)$ 의 corner form 을 계산하시오. 두 표기 모두에서 $|A| = wh$ 가 같음을 보이시오.

<details>
<summary>해설</summary>

xyxy = $(75, 60, 125, 140)$. 면적: $50 \cdot 80 = 4000$. corner form 도 $(125-75)(140-60) = 50 \cdot 80 = 4000$. 동일.

표기법은 정보 보존이지만, 학습 안정성이 다르다 — center-size 는 box 의 위치와 크기를 분리 (YOLO 의 sigmoid + exp regression 자연), corner 는 IoU/clip 이 자연 (TorchVision).

</details>

### 문제 2 (심화): Set output 이 fixed tensor 로 batch 될 수 있는가?

PyTorch DataLoader 는 batch 마다 같은 shape 을 요구한다. variable $N$ output 을 어떻게 batch 하는가?

<details>
<summary>해설</summary>

세 가지 패턴:

(1) **Padding + mask**: $N_{\max}$ 까지 padding, valid mask 추가. DETR 의 표준.

(2) **Concatenation + batch index**: 모든 detection 을 concat, 각 row 의 batch idx 를 저장. mmdetection 의 표준.

(3) **List of tensors**: collate_fn 에서 batch 를 list 로 유지. TorchVision Faster R-CNN 의 input.

DETR 은 (1), Faster R-CNN 은 (3), one-stage detector 는 (2) 가 보통.

</details>

### 문제 3 (논문 비평): Set output 이 generative model 의 likelihood 와 충돌하는가?

Density estimation 은 fixed-dim Lebesgue measure 를 가정한다. Variable-size set output 의 "likelihood" 는 어떻게 정의해야 하는가? Permutation invariance 를 어떻게 보장하는가?

<details>
<summary>해설</summary>

set 위의 likelihood 는 **point process** 의 framework 에서 다룬다 — Poisson · determinantal · Gibbs process. Detection 에서는 보통 직접 likelihood 를 모델링하지 않고, **matching-based loss** 로 우회한다 — DETR 의 Hungarian matching (Ch5-02) 이 정확히 permutation-invariant set loss 의 한 구현.

대안: Pix2Seq (Chen 2022) 처럼 set 을 fixed ordering (raster scan) 으로 sequence 화 → autoregressive likelihood. Trade-off: ordering 이 hyperparameter, 순서 선택이 학습에 영향.

</details>

---

<div align="center">

[◀ 이전](../README.md) | [📚 README](../README.md) | [다음 ▶](./02-iou-and-box-loss.md)

</div>
