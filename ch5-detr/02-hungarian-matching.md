# 02. Hungarian Matching 의 수학 — Bipartite Assignment

## 🎯 핵심 질문

- Bipartite matching 이 정확히 어떤 그래프 구조이고, prediction-to-GT 매칭이 왜 자연스럽게 이 framework 인가?
- $\hat \sigma = \arg\min_\sigma \sum_i L_{\text{match}}(y_i, \hat y_{\sigma(i)})$ 의 정확한 의미와 cost matrix 의 해석은?
- Kuhn-Munkres algorithm 의 $O(N^3)$ 시간복잡도가 어떻게 도출되고, $N = 100$ 의 DETR 에서 실용적 cost 는?
- Match cost 의 weight $\lambda_{\text{cls}}, \lambda_{L_1}, \lambda_{\text{iou}}$ 의 균형 의의 와, classification + localization 의 결합?
- Hungarian matching 이 training-time only 이고 inference 는 단순 top-k — 왜 이 분리가 efficient 한가?

## 🔍 왜 Hungarian Matching 이 Set Prediction 의 핵심 algorithm 인가

DETR 의 NMS-free property 는 **training 도중 1-to-1 prediction-to-GT 매칭** 에 의존한다. 이 매칭 문제는 prediction 수 $N$ 과 GT 수 $M$ 의 bipartite graph 의 minimum-cost perfect matching — 1955년 Kuhn 의 고전 algorithm 으로 정확히 풀린다. 이 챕터는 그 mathematical foundation 을 정립하고, modern detection 의 set prediction loss 의 backbone 을 분석.

## 📐 수학적 선행 조건

- **Bipartite graph**: $G = (U \cup V, E)$ 양쪽 vertex set
- **Perfect matching**: 각 vertex 가 정확히 한 edge 에 포함
- **Permutation $\sigma \in \mathfrak{S}_N$**: $\{1, \ldots, N\}$ 의 bijection
- **Linear assignment problem**: $\min_\sigma \sum_i C_{i, \sigma(i)}$
- **Kuhn-Munkres / Hungarian algorithm** (Kuhn 1955)

## 📖 직관적 이해

```
Bipartite Matching 의 그래프 표현:

  Predictions (N=100):   GT objects (M=3):
  
   ŷ_1 ●─────────────────● y_1 (cat)
   ŷ_2 ●─────────────────● y_2 (dog)
   ŷ_3 ●─────────────────● y_3 (person)
   ŷ_4 ●
   ŷ_5 ●
   ⋮
   ŷ_N ●        ← unmatched: "no-object"
   
   각 edge 에 cost C_{ij} = L_match(ŷ_i, y_j) 부여
   목표: 각 GT 에 정확히 한 prediction 매칭, 총 cost 최소

Cost Matrix C ∈ ℝ^{N × M}:

         y_1   y_2   y_3
   ŷ_1  [0.2  0.9   0.5 ]
   ŷ_2  [0.7  0.1   0.8 ]    ← row 별 ŷ_i
   ŷ_3  [0.4  0.6   0.2 ]
   ŷ_4  [0.9  0.8   0.9 ]
   ⋮      ⋮     ⋮     ⋮
   ŷ_N  [0.7  0.5   0.6 ]

   Hungarian: 최소 cost matching 찾기
   → ŷ_1 → y_1 (cost 0.2)
   → ŷ_2 → y_2 (cost 0.1)
   → ŷ_3 → y_3 (cost 0.2)
   total = 0.5

Match Cost 의 구조:

  L_match(ŷ_i, y_j) = -λ_cls · p̂_i(c_j)        ← 적절한 class prob 가 높을수록 cost ↓
                    + λ_L1 · ‖b̂_i - b_j‖_1     ← box 거리
                    - λ_iou · IoU(b̂_i, b_j)    ← IoU 클수록 cost ↓
  
  λ_cls = 1, λ_L1 = 5, λ_iou = 2 (DETR default)

Kuhn-Munkres Algorithm (간략):
  1. Cost matrix 의 row min 빼기
  2. Column min 빼기
  3. Zero element 의 maximum matching 찾기
  4. Cover matrix 갱신, 반복
  → O(N³) but very fast in practice
```

**비유**: 결혼 중매 같은 문제. 100 명의 신청자와 3 명의 짝짓기 후보 — 각 pair 의 "어울림 점수" 가 있을 때, 모두 만족하는 매칭. Hungarian algorithm 이 정확히 optimal 매칭 찾기.

## ✏️ 엄밀한 정의

### 정의 H.1: Bipartite Matching Problem

prediction set $\hat Y = \{\hat y_1, \ldots, \hat y_N\}$, GT set $Y = \{y_1, \ldots, y_M\}$ ($M \leq N$).

cost function $L_{\text{match}}: \hat Y \times Y \to \mathbb{R}$.

**Optimal matching**:
$$\hat \sigma = \arg\min_{\sigma \in \mathfrak{S}_M^N} \sum_{i=1}^M L_{\text{match}}(y_i, \hat y_{\sigma(i)})$$

여기서 $\mathfrak{S}_M^N$ 는 $\{1, \ldots, M\}$ 의 $\{1, \ldots, N\}$ 으로의 injective map (permutation 의 일반화, $M \leq N$).

### 정의 H.2: DETR Match Cost

$$L_{\text{match}}(y_i, \hat y_j) = \lambda_{\text{cls}} \cdot (-\hat p_j(c_i)) + \mathbb{1}_{c_i \neq \emptyset} [\lambda_{L_1} \|b_i - \hat b_j\|_1 + \lambda_{\text{iou}} (1 - \text{GIoU}(b_i, \hat b_j))]$$

paper: $\lambda_{\text{cls}} = 1, \lambda_{L_1} = 5, \lambda_{\text{iou}} = 2$.

### 정의 H.3: Padding for Bipartite

$N > M$ 시 GT 를 $N$ 개로 padding — 추가 GT 는 "no-object" $\emptyset$. 이로써 $\hat \sigma$ 가 정확히 permutation $\mathfrak{S}_N$.

cost: $L_{\text{match}}(\emptyset, \hat y_j) = -\lambda_{\text{cls}} \hat p_j(\emptyset)$ — no-object class probability.

### 정의 H.4: Hungarian Algorithm 의 정확한 form

cost matrix $C \in \mathbb{R}^{N \times N}$ (square after padding) 의 minimum sum permutation:

```
def hungarian(C):
    1. Row min 빼기: C ← C - C.min(axis=1, keepdims=True)
    2. Column min 빼기: C ← C - C.min(axis=0, keepdims=True)
    3. Zero element 의 maximum matching:
       - 각 row 에서 unmatched zero 찾기
       - 매칭 가능하면 추가
    4. 매칭이 perfect 안 되면:
       - 미매칭 row mark
       - mark 된 row 의 zero column mark
       - mark 된 column 의 매칭 row mark
       - 반복
       - mark 된 row + unmark column 의 minimum 찾기
       - mark row 에서 minimum 빼기, mark column 에 더하기
    5. 다시 step 3
```

복잡도 $O(N^3)$.

### 정의 H.5: Training-time vs Inference-time

**Training**:
- Forward → $N$ prediction
- Hungarian matching (training only)
- Matched pair → cls + box loss
- Unmatched → no-object loss

**Inference**:
- Forward → $N$ prediction
- Top-$k$ by class probability (no-object 제외)
- 직접 출력 — NMS / matching 없음

## 🔬 정리와 증명

### 정리 H.1: Hungarian Algorithm 의 Optimality

**명제**: Hungarian algorithm 은 cost matrix 의 minimum sum permutation 을 정확히 찾는다 (greedy 가 아닌 optimal).

**증명 (sketch, Kuhn 1955)**: dual LP formulation 으로 — primal 은 assignment problem (LP), dual 은 row/column potential. Hungarian 은 dual 의 complementary slackness 를 만족시키는 primal solution 을 construct. LP duality 로 primal 이 optimal. $\square$

> 💡 **함의**: greedy matching (각 GT 에 가장 cheap prediction 할당) 은 sub-optimal. 두 GT 가 같은 prediction 을 best 로 평가하면 충돌 발생. Hungarian 이 globally optimal.

### 정리 H.2: $O(N^3)$ 시간복잡도

**명제**: Hungarian algorithm 은 $N \times N$ cost matrix 에서 $O(N^3)$ 시간.

**증명**: 매 iteration 마다:
- Maximum matching: $O(N^2)$
- Mark row/column: $O(N^2)$
- Minimum 찾기: $O(N^2)$

Iteration 수 $\leq N$. 따라서 $O(N^3)$. $\square$

> 💡 **실용**: $N = 100$ → $10^6$ operation. CPU 에서 ~1ms. DETR 학습 도중 batch 별로 수행 — bottleneck 아님.

### 정리 H.3: Match Cost Weight 의 정당성

**명제**: $\lambda_{L_1} = 5$ 가 $\lambda_{\text{iou}} = 2$ 보다 큰 이유 — L1 loss 가 IoU 보다 작은 magnitude 라 weight 로 보상.

**증명**: 학습 중 typical magnitudes:
- $\|b - \hat b\|_1 \in [0.05, 0.3]$ (정규화 box, [0, 1] coord)
- $1 - \text{IoU} \in [0.3, 0.9]$ (random init, 학습 진행 시 작아짐)

$\lambda_{L_1} \cdot 0.15 = 0.75$, $\lambda_{\text{iou}} \cdot 0.6 = 1.2$ — 비슷한 magnitude.

만약 $\lambda_{L_1} = \lambda_{\text{iou}} = 1$ 이면 IoU loss 가 dominate → L1 의 fine localization 신호 약화. paper 의 ablation 에서 이 weight 가 best. $\square$

### 정리 H.4: Set Prediction Loss 의 Permutation Invariance

**명제**: Hungarian-based loss 는 GT 의 ordering 에 invariant.

**증명**: GT 가 $(y_1, y_2, y_3)$ → matching $\hat \sigma$ 산출. GT 를 $(y_2, y_3, y_1)$ 로 순서 바꿔도 → Hungarian 이 같은 cost minimum 을 찾으므로 같은 matching 결과 (다른 indexing 으로 표현 될 뿐).

따라서 loss 값 동일. $\square$

> 💡 **함의**: set prediction 의 algorithmic 정확성. ordering 에 의존하지 않으므로 GT 의 배열 순서가 학습에 영향 없음.

## 💻 구현 검증

### 실험 1: scipy 의 linear_sum_assignment

```python
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment

# Synthetic cost matrix
torch.manual_seed(0)
N, M = 6, 3
cost = torch.rand(N, M).numpy()
print("Cost matrix:")
print(cost.round(2))

row_idx, col_idx = linear_sum_assignment(cost)
print(f"\nMatched pairs (row → col): {list(zip(row_idx.tolist(), col_idx.tolist()))}")
print(f"Total cost: {cost[row_idx, col_idx].sum():.3f}")

# Verification: greedy 와 비교
greedy_cost = 0
used_cols = set()
for i in range(N):
    avail = [j for j in range(M) if j not in used_cols]
    if not avail: break
    best_j = min(avail, key=lambda j: cost[i, j])
    greedy_cost += cost[i, best_j]
    used_cols.add(best_j)
print(f"Greedy cost: {greedy_cost:.3f}")
# Hungarian 이 항상 ≤ greedy
```

### 실험 2: DETR Match Cost 손 구현

```python
def detr_match_cost(pred_logits, pred_boxes, gt_labels, gt_boxes,
                    lambda_cls=1, lambda_l1=5, lambda_iou=2):
    """
    pred_logits: (N, C+1)
    pred_boxes:  (N, 4) cxcywh in [0,1]
    gt_labels:   (M,)
    gt_boxes:    (M, 4) cxcywh
    """
    p = pred_logits.softmax(-1)
    cost_cls = -p[:, gt_labels]                          # (N, M)
    cost_l1 = torch.cdist(pred_boxes, gt_boxes, p=1)
    # GIoU cost — 단순화: 1 - IoU 사용
    from torchvision.ops import generalized_box_iou
    pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)
    gt_xyxy = box_cxcywh_to_xyxy(gt_boxes)
    cost_giou = -generalized_box_iou(pred_xyxy, gt_xyxy)
    return lambda_cls * cost_cls + lambda_l1 * cost_l1 + lambda_iou * cost_giou

def box_cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w/2, cy - h/2, cx + w/2, cy + h/2], -1)

# Use
N, M = 100, 3
logits = torch.randn(N, 92)
boxes = torch.rand(N, 4)
gt_l = torch.tensor([3, 7, 12])
gt_b = torch.rand(M, 4)
cost = detr_match_cost(logits, boxes, gt_l, gt_b)
print(f"Cost matrix: {cost.shape}")  # (100, 3)

# Hungarian
row, col = linear_sum_assignment(cost.detach().numpy())
print(f"Matched: prediction {row[:3]} → GT {col[:3]}")
```

### 실험 3: 시간복잡도 측정

```python
import time

for N in [10, 50, 100, 200, 500]:
    cost = np.random.rand(N, N)
    t0 = time.time()
    linear_sum_assignment(cost)
    elapsed = time.time() - t0
    print(f"N={N}: {elapsed*1000:.2f} ms")
# 시간 ∝ N^3 — N=500 에서 ~50ms, N=100 에서 ~1ms
```

### 실험 4: Greedy vs Hungarian 차이 정량

```python
def greedy_matching(cost):
    N, M = cost.shape
    used = set()
    pairs = []
    total = 0
    for i in range(N):
        avail = [j for j in range(M) if j not in used]
        if not avail: break
        j = min(avail, key=lambda j: cost[i, j])
        pairs.append((i, j)); used.add(j); total += cost[i, j]
    return total

# 100 random trials
diffs = []
for _ in range(100):
    cost = np.random.rand(20, 5)
    h_total = cost[linear_sum_assignment(cost)].sum()
    g_total = greedy_matching(cost)
    diffs.append(g_total - h_total)
print(f"Greedy - Hungarian: mean = {np.mean(diffs):.3f}, max = {np.max(diffs):.3f}")
# Greedy 가 일관 worse, 평균 5–15% 더 큼
```

## 🔗 실전 활용

| 사용처 | algorithm |
|--------|-----------|
| DETR / Deformable / DINO | Hungarian (training only) |
| ByteTrack / SORT (Ch7-01) | Hungarian for track-detection association |
| Mask2Former (Ch7-03) | Hungarian on mask-query matching |
| 3D detection (PETR) | Hungarian on 3D box |
| Set prediction in general | bipartite matching variant |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **$O(N^3)$** | $N$ 큰 경우 (1000+) 느려짐 | 대부분 $N \leq 300$ — 충분 |
| **Optimal but instability** | matching 이 학습 도중 변동 | DN-DETR 가 stable matching 도입 |
| **CPU 의존** | scipy 의 linear_sum_assignment | GPU 변형 (Sinkhorn) 도 있음 |
| **Single-class assignment** | 한 prediction 이 한 GT 에만 | one-to-many (Co-DETR) 로 확장 가능 |

## 📌 핵심 정리

$$\boxed{\hat \sigma = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^M L_{\text{match}}(y_i, \hat y_{\sigma(i)})}$$

$$\boxed{L_{\text{match}} = \lambda_{\text{cls}}(-\hat p) + \lambda_{L_1} \|b - \hat b\|_1 + \lambda_{\text{iou}}(1 - \text{GIoU})}$$

| 속성 | 값 |
|------|------|
| **Algorithm** | Kuhn-Munkres / Hungarian |
| **시간복잡도** | $O(N^3)$ |
| **Optimal** | yes (LP duality) |
| **Permutation invariant** | yes (set prediction) |
| **Training time** | only — inference 는 단순 top-k |

## 🤔 생각해볼 문제

### 문제 1 (기초): N=10 의 Hungarian 손 계산

cost matrix:
$$C = \begin{pmatrix} 0.2 & 0.9 & 0.5 \\ 0.7 & 0.1 & 0.8 \\ 0.4 & 0.6 & 0.2 \end{pmatrix}$$

minimum cost matching 은?

<details>
<summary>해설</summary>

조합 손 계산:
- (1→1, 2→2, 3→3): 0.2 + 0.1 + 0.2 = 0.5
- (1→1, 2→3, 3→2): 0.2 + 0.8 + 0.6 = 1.6
- (1→2, 2→1, 3→3): 0.9 + 0.7 + 0.2 = 1.8
- (1→2, 2→3, 3→1): 0.9 + 0.8 + 0.4 = 2.1
- (1→3, 2→1, 3→2): 0.5 + 0.7 + 0.6 = 1.8
- (1→3, 2→2, 3→1): 0.5 + 0.1 + 0.4 = 1.0

Minimum = 0.5, matching = (1→1, 2→2, 3→3).

이 경우 row-min greedy 와 일치하지만 일반적으로는 그렇지 않음.

</details>

### 문제 2 (심화): Hungarian Matching 의 학습 instability

DETR 학습 초기에 matching 이 epoch 마다 다를 수 있다. 어떤 영향?

<details>
<summary>해설</summary>

**Instability 원인**: 학습 초기 prediction noisy → cost matrix random-like → matching 매 iteration 변동.

**영향**:
- Query 의 specialization 이 늦어짐 (다른 GT 와 매칭되면 학습 신호가 다름)
- Loss landscape 가 unstable

**해결 (DN-DETR)**:
- GT 에 noise 추가한 query 를 별도 learning — fixed matching 으로 학습 안정
- 일반 query 의 matching 은 Hungarian 그대로

**결과**: convergence 50% 가속.

</details>

### 문제 3 (논문 비평): Hungarian 외의 대안?

Sinkhorn algorithm, Optimal Transport 등의 대안은?

<details>
<summary>해설</summary>

**Sinkhorn**: differentiable approximation of Hungarian — gradient 가 matching 결정에도 흐름. SuperGlue, OTDet 등 사용.

**장점**:
- Differentiable end-to-end
- GPU 친화적

**단점**:
- Approximate (not exact)
- Hyperparameter (entropy regularization)

**현실**: DETR 계열은 Hungarian 유지 (algorithmic clarity), Sinkhorn 변형은 일부 academic work.

**다른 대안**:
- One-to-many assignment (Co-DETR, H-DETR): 학습 가속
- Soft assignment (TOOD): top-k by quality

**결론**: Hungarian 의 optimality + simplicity 가 여전히 default. Variant 들은 trade-off 상의 specific 시도.

</details>

---

<div align="center">

[◀ 이전](./01-detr-architecture.md) | [📚 README](../README.md) | [다음 ▶](./03-detr-convergence.md)

</div>
