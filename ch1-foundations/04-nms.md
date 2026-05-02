# 04. NMS — Non-Maximum Suppression

## 🎯 핵심 질문

- Detector 가 같은 object 에 여러 prediction 을 내는 것이 왜 본질적이고 (training-time 메커니즘 때문), inference 시 어떻게 정리해야 하는가?
- Greedy NMS 의 정확한 알고리즘과 그 시간복잡도는?
- IoU threshold $\tau_{\text{NMS}}$ 가 왜 hyperparameter 이고 사람·개체 밀집 장면에서 왜 trade-off 가 심한가?
- Soft-NMS (Bodla 2017) 의 score decay $s_i \leftarrow s_i \cdot f(\text{IoU})$ 가 어떻게 hard suppression 의 한계를 완화하는가?
- DIoU-NMS, Adaptive NMS, Matrix NMS 등 변형의 motivating idea 는?
- DETR 이 NMS 를 완전히 제거할 수 있는 이유 (set prediction loss) 와의 비교는?

## 🔍 왜 NMS 가 거의 모든 detector 의 default 인가

Anchor-based / one-stage detector 는 **dense prediction** — 같은 object 가 여러 grid cell · anchor · feature level 에서 응답한다. 이는 학습의 robustness 를 높이지만 (positive sample 다양성), inference 에서는 **중복 제거** 가 필요하다. NMS 는 이 dense → sparse 변환의 표준이며, 모든 모델 평가에서 등장한다. 그러나 hyperparameter ($\tau_{\text{NMS}}$) 와 algorithmic limitation 때문에 한계가 존재 — DETR (Ch5) 가 이를 우회하는 set prediction 으로 대안을 제시.

## 📐 수학적 선행 조건

- **IoU** (Ch1-02)
- **Greedy algorithm** 의 시간복잡도 분석
- **Sorting** $O(N \log N)$
- **Confidence score** (Ch1-01)

## 📖 직관적 이해

```
Before NMS (한 사람 주위에 6개 predicted box):

  ┌───┐ ┌────┐
  │ ┌─┴─┐ ┌──┴─┐
  │ │ ┌─┴┐│  │ │
  │ │ │  └┴──┘ │
  │ │ └────────┘
  └─┘
    
점수: 0.95, 0.92, 0.88, 0.80, 0.72, 0.60

NMS step-by-step (τ=0.5):
1. 0.95 박스 선택 (keep), 다른 박스와 IoU 계산
2. IoU > 0.5 인 박스 제거 (보통 모두)
3. 다음 점수 박스 (다른 cluster) 처리

After NMS:
  ┌───┐
  │   │ 0.95
  │   │
  └───┘

문제: 두 사람이 가까이 있을 때
  Person 1 (0.95)        Person 2 (0.85)
   ┌────┐                 ┌────┐
   │    │                 │    │
   └────┘                 └────┘
    겹침 IoU = 0.6  → τ=0.5 NMS 가 Person 2 도 제거 (FN!)
    
  Soft-NMS: Person 2 의 score 를 IoU 비례로 감쇠 (제거 X)
```

**비유**: NMS 는 "회의에서 가장 큰 목소리 한 명만 채택, 비슷한 의견은 무시" — 그러나 두 사람이 비슷한 의견을 가졌어도 (밀집) 한 명만 듣는다. Soft-NMS 는 "비슷한 의견은 가중치를 낮춰 듣되, 듣긴 듣는다."

## ✏️ 엄밀한 정의

### 정의 4.1: Greedy NMS Algorithm

입력: detection 집합 $\mathcal{D} = \{(b_i, s_i)\}_{i=1}^N$ (single class), threshold $\tau$.

```
B ← ∅                         # kept set
sort D by s desc
while D ≠ ∅:
    m ← argmax_{i ∈ D} s_i
    B ← B ∪ {m}
    for j ∈ D \ {m}:
        if IoU(b_m, b_j) ≥ τ:
            remove j from D
    remove m from D
return B
```

### 정의 4.2: Soft-NMS (Bodla et al. 2017)

위 algorithm 에서 "remove $j$" 대신 score decay:
$$s_j \leftarrow s_j \cdot f(\text{IoU}(b_m, b_j))$$

두 가지 일반적 $f$:
- **Linear**: $f(\text{IoU}) = 1 - \text{IoU} \cdot \mathbb{1}[\text{IoU} \geq \tau]$
- **Gaussian**: $f(\text{IoU}) = \exp(-\text{IoU}^2 / \sigma)$

마지막에 small score 가 자연 제거되도록 final threshold $\theta$ 적용.

### 정의 4.3: DIoU-NMS

IoU 대신 DIoU (Ch1-02 정의 2.2) 사용:
$$\text{remove } j \text{ if } \text{DIoU}(b_m, b_j) \geq \tau$$

### 정의 4.4: Class-aware NMS

multi-class 시 두 가지 패턴:
- **Per-class**: 각 class 별로 NMS 수행 (대부분의 detector)
- **Cross-class**: 모든 class 의 prediction 을 한 번에 NMS (DETR 의 inference 일부 변형)

## 🔬 정리와 증명

### 정리 4.1: Greedy NMS 의 시간복잡도

**명제**: $N$ detection 에 대해 Greedy NMS 의 worst-case 시간복잡도는 $O(N^2)$.

**증명**: sort: $O(N \log N)$. while 루프: 매 반복마다 keep 1 개, IoU 계산은 남은 것에 대해 $O(N)$. 총 반복 수 $\leq N$. 따라서 $O(N \log N + N^2) = O(N^2)$. $\square$

> 💡 **실전**: $N$ 이 $10^4$ 정도일 때 $10^8$ 연산 — GPU 에서 batched IoU + masked cumulative max 로 가속 가능. TorchVision 의 `nms` 는 CUDA kernel.

### 정리 4.2: NMS 는 높은 confidence 에 globally optimal 하지 않다

**명제**: NMS 가 keep 한 box set $B$ 가 항상 **maximum sum of scores** 를 갖는 비-overlapping subset 인 것은 아니다 — i.e., greedy 의 결과가 globally optimal subset 과 다를 수 있다.

**반례**:
- $b_1$ score 0.5, $b_1 \cap b_2 \neq \emptyset$ (IoU > τ), $b_1 \cap b_3 \neq \emptyset$ (IoU > τ)
- $b_2$ score 0.45, $b_3$ score 0.45, $b_2 \cap b_3 = \emptyset$

Greedy: $b_1$ 선택, $b_2, b_3$ 제거. 합 = 0.5.
Optimal: $b_2 + b_3$ = 0.9. $\square$

> 💡 **함의**: 이는 greedy 가 일반적으로 최선이 아니라는 점이지만, score 가 calibrated 된 detector 에서는 보통 충분히 좋다. Crowded scene 에서 두 가까운 object 가 있으면 위 시나리오가 발생 — Soft-NMS 나 DETR 이 해결.

### 정리 4.3: Soft-NMS 의 monotone score decay 보장

**명제**: Gaussian decay $f(\text{IoU}) = e^{-\text{IoU}^2/\sigma}$ 는 모든 IoU 에 대해 score 가 단조비증가 (non-increasing) 하게 만든다.

**증명**: $f \in (0, 1]$, $f(0) = 1$, $f$ 는 IoU 의 단조감소 함수. 따라서 $s_j \cdot f \leq s_j$. $\square$

> 💡 **결과**: Soft-NMS 는 score 를 절대 증가시키지 않고, 가까운 박스들을 IoU 비례로 부드럽게 감쇠 → final threshold 에서 자연 정리.

## 💻 NumPy / PyTorch 구현 검증

### 실험 1: Greedy NMS 직접 구현

```python
import torch

def box_iou_pairs(boxes_a, boxes_b):
    a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    lt = torch.max(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = torch.min(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    inter = (rb - lt).clamp(0).prod(-1)
    union = a[:, None] + b[None, :] - inter
    return inter / union.clamp(1e-9)

def nms(boxes, scores, iou_thresh=0.5):
    order = scores.argsort(descending=True)
    keep = []
    while len(order) > 0:
        i = order[0].item()
        keep.append(i)
        if len(order) == 1:
            break
        ious = box_iou_pairs(boxes[i:i+1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return torch.tensor(keep)

# 테스트
boxes = torch.tensor([
    [10, 10, 50, 50],
    [11, 12, 51, 52],   # 거의 동일 (IoU > 0.9)
    [100, 100, 150, 150]
], dtype=torch.float32)
scores = torch.tensor([0.9, 0.85, 0.95])
print(f"Kept: {nms(boxes, scores, 0.5).tolist()}")  # [2, 0]
```

### 실험 2: TorchVision NMS 와 비교

```python
from torchvision.ops import nms as tv_nms
keep_tv = tv_nms(boxes, scores, iou_threshold=0.5)
print(f"TorchVision: {keep_tv.tolist()}")  # 같은 결과
```

### 실험 3: Soft-NMS Gaussian variant

```python
def soft_nms(boxes, scores, sigma=0.5, score_thresh=0.001):
    boxes = boxes.clone(); scores = scores.clone()
    N = len(boxes)
    keep_idx = []
    for _ in range(N):
        if scores.max().item() < score_thresh:
            break
        m = scores.argmax().item()
        keep_idx.append(m)
        ious = box_iou_pairs(boxes[m:m+1], boxes)[0]
        decay = torch.exp(-ious**2 / sigma)
        decay[m] = 0  # 자기 자신은 제거
        scores = scores * decay  # broadcast
        scores[m] = 0  # already kept
    return torch.tensor(keep_idx)

# 가까운 두 박스 (의도된 IoU ≈ 0.6 — crowded 시나리오)
# A = [10, 10, 50, 50] (40×40, area=1600)
# B = [20, 10, 60, 50] (40×40, area=1600)
# inter = (50-20)*(50-10) = 30*40 = 1200, union = 1600+1600-1200 = 2000
# IoU = 1200/2000 = 0.60
boxes = torch.tensor([
    [10., 10., 50., 50.],
    [20., 10., 60., 50.],
], dtype=torch.float32)
scores = torch.tensor([0.95, 0.85])
print(f"Pair IoU = {box_iou_pairs(boxes[:1], boxes[1:])[0].item():.3f}")  # 0.600

print(f"Hard NMS (τ=0.5): {nms(boxes, scores, 0.5).tolist()}")
# IoU 0.6 ≥ 0.5 → 두 번째 제거 (crowded scene 의 FN 사례)
print(f"Soft NMS:         {soft_nms(boxes, scores).tolist()}")
# 둘 다 keep, 두 번째는 Gaussian decay 로 score 감쇠
```

### 실험 4: NMS 가 mAP 에 미치는 영향 sweep

```python
# τ_nms 를 변화시키면서 random detection 의 mAP 변화 측정
import numpy as np

def synthetic_pr(n_gt=20, n_pred=100, iou_with_gt=None):
    # 간단한 synthetic 평가: 첫 n_gt 개가 TP, 나머지 FP
    scores = torch.rand(n_pred).sort(descending=True)[0]
    labels = torch.tensor([1]*n_gt + [0]*(n_pred - n_gt))
    return scores, labels

# 실제로는 NMS τ 를 다르게 적용한 detection set 에서 PR curve 가 달라짐
# YOLOv8 의 default τ_nms = 0.7 (CIoU based)
# Faster R-CNN: τ_nms = 0.5
# DETR: NMS 없음
```

## 🔗 실전 활용

| Detector | NMS 종류 | $\tau$ | 비고 |
|----------|----------|--------|------|
| Faster R-CNN | Greedy | 0.5 | RPN + RCNN 단계별 |
| YOLOv5/v8 | Greedy | 0.45–0.7 | CIoU 기반 NMS 옵션 |
| RetinaNet | Greedy | 0.5 | per-class |
| FCOS | Greedy | 0.6 | NMS-free 변형도 존재 |
| Soft-NMS 채택 | optional | — | crowded scene 에서 +1–2 mAP |
| DETR / RT-DETR | **없음** | — | set prediction loss |
| RTMDet | Greedy | 0.65 | quality focal + NMS |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Greedy 가정** | local optimum | crowded scene 에서 sub-optimal |
| **IoU threshold sensitivity** | $\tau$ 변경이 mAP +/- 2% | dataset-specific tuning 필요 |
| **Score calibration** | confident wrong > unconfident right | calibrated 안 되면 NMS 가 잘못된 박스 keep |
| **Class-agnostic 옵션** | 같은 위치의 다른 class 를 함께 NMS | 사람 위에 helmet 같은 정상 multi-class 케이스 손해 |

## 📌 핵심 정리

$$\boxed{\text{Greedy NMS: } B \leftarrow B \cup \{\arg\max s\}, \text{ remove } j \text{ if IoU}(b_m, b_j) \geq \tau}$$

$$\boxed{\text{Soft-NMS: } s_j \leftarrow s_j \cdot \exp(-\text{IoU}^2 / \sigma)}$$

| 변형 | 핵심 idea | 해결한 한계 |
|------|----------|------------|
| **Greedy NMS** | hard remove | (baseline) |
| **Soft-NMS** | score decay | crowded → FN |
| **DIoU-NMS** | center-aware | 가까운 두 object 보존 |
| **Adaptive NMS** | density-aware $\tau$ | scene-dependent |
| **Matrix NMS** | parallel batch | speed (Solov2) |
| **NMS-free (DETR)** | set prediction loss | hyperparameter 제거 |

## 🤔 생각해볼 문제

### 문제 1 (기초): NMS 가 두 박스를 모두 keep 하는 조건

두 박스의 IoU 가 $\tau_{\text{NMS}}$ 보다 작아야 둘 다 keep 된다. 정확히 어떤 IoU 값에서 hard NMS 가 두 번째를 제거하는가?

<details>
<summary>해설</summary>

정의 4.1 의 "$\geq \tau$" 조건. $\tau = 0.5$ 일 때 IoU = 0.5 이면 (정확히 같으면) 제거됨. IoU = 0.499 이면 둘 다 keep.

실제 구현은 일부 `>` (strict) 일 수 있음 — TorchVision 은 `>` 사용. paper 마다 다르므로 reproducibility 확인 필요.

</details>

### 문제 2 (심화): Soft-NMS Gaussian 의 $\sigma$ 선택

$\sigma$ 가 작으면 (e.g. 0.1) 어떤 효과? 크면 (e.g. 1.0) 어떤 효과?

<details>
<summary>해설</summary>

$f(\text{IoU}) = \exp(-\text{IoU}^2/\sigma)$.

- $\sigma$ 작음: 작은 IoU 에서도 빠른 decay → hard NMS 와 비슷
- $\sigma$ 큼: IoU 가 커도 decay 약함 → 거의 모든 박스 keep, FP 증가

Bodla 2017 의 권장 $\sigma = 0.5$ (COCO 에서 +1.7 mAP).

dataset 의 crowdedness 에 따라 grid search 필요.

</details>

### 문제 3 (논문 비평): NMS 가 정말 사라질 수 있나?

DETR 은 NMS 를 제거했지만 학습이 매우 느리고 (500 epochs), small object 가 어렵다. NMS-free 의 trade-off 를 분석하시오.

<details>
<summary>해설</summary>

**NMS 의 장점**:
- Training 가속 (dense supervision 이 정보 풍부)
- Inference 단순, GPU kernel 잘 최적화
- Robust to confidence miscalibration

**NMS 의 단점**:
- $\tau_{\text{NMS}}$ 가 hyperparameter
- Crowded scene 에서 FN
- Greedy 의 sub-optimal

**DETR (NMS-free)**:
- Set prediction loss → 한 GT 당 정확히 한 prediction
- 그러나 Hungarian matching 의 instability → 느린 수렴
- Object query $N$ 의 fixed cap → small object 어려움

**현실**: production 에서는 여전히 NMS-based (YOLO 계열) 가 우세. DETR 계열은 RT-DETR 로 real-time 가능, 점차 영향력 확대 중. 하나가 다른 하나를 완전 대체하기보다 **scene complexity 와 latency 요구에 따라 선택** 되는 양상.

</details>

---

<div align="center">

[◀ 이전](./03-map-precise.md) | [📚 README](../README.md) | [다음 ▶](../ch2-two-stage/01-rcnn.md)

</div>
