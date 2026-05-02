# 04. CornerNet & ExtremeNet — Point-Pair Matching (Law 2018, Zhou 2019)

## 🎯 핵심 질문

- 한 box 를 single center point 가 아니라 **두 corner (top-left + bottom-right)** 로 표현하는 motivation 은?
- Corner heatmap + embedding 으로 매칭하는 algorithm — 왜 anchor 와 다른 paradigm 인가?
- **Corner Pooling** 이 box edge 의 information 을 어떻게 corner 위치로 모으는가?
- ExtremeNet 의 4 extreme point + center 의 representation 이 CornerNet 보다 어떤 advantage 를 갖는가?
- Point-pair matching 이 production 에서 자리잡지 못한 이유와 그 historical 가치는?

## 🔍 왜 Point-Pair Matching 이 별도 Paradigm 인가

CornerNet 은 **detection 을 paired keypoint detection** 으로 재정의 — top-left + bottom-right corner 를 각각 heatmap 으로 검출 + embedding 으로 매칭. CenterNet (single center) 와 함께 anchor-free 의 두 갈래이지만, paired matching 의 algorithmic complexity 와 production training 의 어려움으로 mainstream 에 진입 못 함. 그러나 idea 는 (1) DETR 의 query-based matching, (2) Transformer detection 의 set prediction 에 prequel 로 영향. ExtremeNet (Zhou 2019) 은 4 extreme point + center 의 더 풍부한 표현으로 발전.

## 📐 수학적 선행 조건

- **Heatmap detection** (Ch4-03)
- **Embedding-based matching**: instance discrimination
- **Associative embedding** (Newell 2017): pose 에서 keypoint 그룹화
- **Hourglass network** (Newell 2016): pose 의 stacked refinement

## 📖 직관적 이해

```
CornerNet — Pair of Corners:

  Image
    ↓
  Hourglass network (deep, repeated)
    ↓
  Two heatmap predictions:
  
    Top-left heatmap         Bottom-right heatmap
    
       . . . . . .              . . . . . .
       . ●●. . . .              . . . . ●●.
       . ●●. . . .              . . . . ●●.
       . . . . . .              . . . . . .
       (corners 위치)            (corners 위치)
    
  Embedding head:
    각 corner 마다 1-d embedding (또는 small dim)
    같은 box 의 두 corner 는 비슷한 embedding 학습
  
  Matching:
    detect 된 모든 top-left 와 bottom-right 의
    embedding distance 작은 pair 만 valid box

Corner Pooling:

  TL corner 의 일반적 위치는 box 의 좌측-상단 — 그러나 객체의 visual 은
  보통 중심에 — corner 위치에는 explicit visual feature 적음.
  
  Solution: corner 위치에 box edge 의 max activation 을 모음.
  
  Top-left corner pooling:
    TL[i,j] = max(F_left[i,j], F_top[i,j])
      F_left[i,j] = max(F[i,j], F[i,j+1], ..., F[i,W-1])  ← right 방향 max
      F_top[i,j]  = max(F[i,j], F[i+1,j], ..., F[H-1,j])  ← down 방향 max
  
  → corner 위치에 box edge 의 strongest signal 이 모임

ExtremeNet — 4 Extreme Points + Center:

   . . . . . .
   . . T . . .   ← top-most (가장 위 픽셀)
   . . . . . .
   L . . . R .   ← left-most, right-most
   . . . . . .
   . . B . . .   ← bottom-most
   . . . . . .
                
   center (T+L+R+B 의 중심) 이 추가 검증
   
   match: T_y ≤ L_y, R_y, B_y; L_x ≤ T_x, R_x, B_x; etc.
```

**비유**: CenterNet 이 "각 사람을 한 점으로 표시" 라면, CornerNet 은 "각 사람을 머리꼭대기 + 발끝 두 점으로 표시 후 같은 사람의 두 점은 비슷한 색깔 (embedding)" 으로 매칭.

## ✏️ 엄밀한 정의

### 정의 CR.1: Corner Heatmap

각 class $k$ 에 대해 두 heatmap:
$$\hat T_k, \hat B_k \in [0, 1]^{H \times W}$$

- $\hat T_k$: top-left corner of class $k$ object
- $\hat B_k$: bottom-right

GT heatmap 은 각 GT 의 corner 에 Gaussian splat (Ch4-03 정의 CN.1).

### 정의 CR.2: Corner Embedding

각 corner 위치마다 embedding $e \in \mathbb{R}^{D}$ ($D = 1$ in original paper):
$$\hat E^t \in \mathbb{R}^{H \times W \times D}, \quad \hat E^b \in \mathbb{R}^{H \times W \times D}$$

같은 GT 의 두 corner: $e^t_g \approx e^b_g$.

### 정의 CR.3: Embedding Loss (Pull + Push)

GT 가 $N$ 개:

**Pull loss** (같은 box 의 두 corner 가 가까이):
$$L_{\text{pull}} = \frac{1}{N} \sum_{g} (e_g^t - e_g)^2 + (e_g^b - e_g)^2, \quad e_g = (e_g^t + e_g^b) / 2$$

**Push loss** (다른 box 의 corner 가 멀리):
$$L_{\text{push}} = \frac{1}{N(N-1)} \sum_{g \neq h} \max(0, \Delta - |e_g - e_h|)$$

paper: $\Delta = 1$.

### 정의 CR.4: Top-Left Corner Pooling

feature $F \in \mathbb{R}^{C \times H \times W}$ 에 대해:
$$F_{\text{left}}[i, j] = \max_{j \leq j' < W} F[i, j']$$
$$F_{\text{top}}[i, j] = \max_{i \leq i' < H} F[i', j]$$
$$\text{TLPool}(F)[i, j] = F_{\text{left}}[i, j] + F_{\text{top}}[i, j]$$

(또는 max).

### 정의 CR.5: Box Recovery from Corner Pair

매칭된 corner pair $(t, b)$ 에서:
$$\text{box} = (t_x, t_y, b_x, b_y)$$

직접 (x1, y1, x2, y2) 형태.

### 정의 CR.6: ExtremeNet — 4 Extreme Points

각 GT 가:
- $T = (T_x, T_y)$: highest $y$ 인 boundary pixel
- $L = (L_x, L_y)$: leftmost $x$
- $B = (B_x, B_y)$: lowest $y$
- $R = (R_x, R_y)$: rightmost $x$
- $C = ((T_x + B_x)/2, (L_y + R_y)/2)$: center

5 heatmap 으로 검출, geometric constraint 로 매칭.

## 🔬 정리와 증명

### 정리 CR.1: Corner Pooling 의 Information Aggregation

**명제**: corner 위치는 일반적으로 background pixel 이지만 corner pooling 으로 box interior 의 strong signal 을 가져온다.

**증명 (정성)**: object 의 visual feature (강한 activation) 은 보통 box 중심. Corner pixel 자체는 약한 activation.

corner pooling: top-left 위치 $(i, j)$ 의 출력 = "그 pixel 우측의 max + 하단의 max" → box interior 의 strong activation 이 corner 까지 propagate. 이로써 corner 위치에 box edge / interior 의 signal 이 모임. $\square$

> 💡 **함의**: corner pooling 없이 corner heatmap 만 학습하면 매우 어려움 — corner pooling 이 CornerNet 의 critical 한 architectural choice.

### 정리 CR.2: Embedding Matching 의 한계

**명제**: corner pair matching 의 시간복잡도는 $O(N^2)$ — $N$ 개 top-left × $N$ 개 bottom-right 의 모든 embedding distance 계산.

**증명**: 각 image 의 top-100 top-left + top-100 bottom-right → 100 × 100 = 10000 pair, 각 pair embedding distance + class 일치 확인 + geometric constraint (top-left 가 bottom-right 의 좌상). 약 10⁴ operation per image. $\square$

> 💡 **함의**: scale 가능하지만 single-pass detection 보다 inference cost 큼. CenterNet 의 single point 가 더 efficient — production 에서 CornerNet 채택률 낮음의 한 원인.

### 정리 CR.3: ExtremeNet 의 Geometric Validation

**명제**: 4 extreme point + center 의 geometric constraint 가 false matching 을 자연 제거.

**증명**: GT 의 정의상 $T_y \leq C_y \leq B_y$, $L_x \leq C_x \leq R_x$, $T_x \in [L_x, R_x]$, etc. 5 point 의 random 조합이 이 모든 constraint 를 만족할 확률 매우 낮음. 따라서 valid combination 만 box 후보. $\square$

> 💡 **결과**: embedding 없이 (또는 약한 embedding) 으로도 매칭 가능 — CornerNet 보다 robust.

### 정리 CR.4: CornerNet 의 mAP 가 anchor-based 와 비슷

**관찰**: COCO test-dev mAP — CornerNet (Hourglass-104): 42.1. 비교: RetinaNet (R-101+FPN) 39.1, Faster R-CNN (R-101+FPN) 36.2.

**이유**:
- Hourglass 의 deep representation
- Corner-based 가 large object 에 강 (anchor 의 size mismatch 회피)
- Embedding matching 이 multi-positive ambiguity 회피

**한계**:
- Inference 느림 (corner pooling + matching)
- 학습 어려움 (embedding loss 의 hyperparameter)
- Production deployment 가 복잡

> 💡 **함의**: Algorithm sophistication 과 production usability 의 trade-off — academically novel 이지만 mainstream 진입 어려움.

## 💻 구현 검증

### 실험 1: Corner Pooling 직접 구현

```python
import torch

def top_left_pool(F):
    """
    F: (B, C, H, W)
    """
    B, C, H, W = F.shape
    # Right direction: F[i, j:] max
    F_left = torch.zeros_like(F)
    cur_max = F[..., -1:].clone()  # initialize with rightmost column
    F_left[..., -1] = F[..., -1]
    for j in range(W - 2, -1, -1):
        cur_max = torch.maximum(cur_max, F[..., j:j+1])
        F_left[..., j:j+1] = cur_max
    # Down direction: F[i:, j] max
    F_top = torch.zeros_like(F)
    cur_max = F[..., -1:, :].clone()
    F_top[..., -1, :] = F[..., -1, :]
    for i in range(H - 2, -1, -1):
        cur_max = torch.maximum(cur_max, F[..., i:i+1, :])
        F_top[..., i:i+1, :] = cur_max
    return F_left + F_top

F = torch.tensor([[[
    [1., 2., 3.],
    [4., 5., 6.],
    [7., 8., 9.]
]]])
print("Original:")
print(F[0, 0])
print("\nTop-left pooling:")
print(top_left_pool(F)[0, 0])
# 각 위치 (i, j) 의 출력 = max(F[i, j:]) + max(F[i:, j])
```

### 실험 2: Embedding-based Pair Matching

```python
def match_corner_pairs(tl_pos, br_pos, tl_emb, br_emb,
                       max_dist=0.5, iou_constraint=True):
    """
    tl_pos, br_pos: (N, 2), (M, 2)
    tl_emb, br_emb: (N, D), (M, D)
    """
    pairs = []
    for i in range(len(tl_pos)):
        for j in range(len(br_pos)):
            # geometric constraint
            if iou_constraint:
                if tl_pos[i, 0] >= br_pos[j, 0] or tl_pos[i, 1] >= br_pos[j, 1]:
                    continue
            # embedding distance
            d = (tl_emb[i] - br_emb[j]).abs().sum().item()
            if d < max_dist:
                pairs.append((i, j, d))
    pairs.sort(key=lambda x: x[2])
    return pairs

# Synthetic
torch.manual_seed(0)
tl = torch.tensor([[10., 10.], [50., 50.]])
br = torch.tensor([[40., 40.], [80., 80.]])
tl_e = torch.tensor([[0.1], [0.9]])
br_e = torch.tensor([[0.15], [0.85]])
matches = match_corner_pairs(tl, br, tl_e, br_e)
print(f"Matches: {matches}")
# embedding 가까운 pair 매칭: (0, 0) 과 (1, 1)
```

### 실험 3: Pull/Push Embedding Loss

```python
def pull_push_loss(tl_emb, br_emb, n_gt):
    """
    tl_emb, br_emb: (n_gt, D) — same order
    """
    # Pull
    e_mean = (tl_emb + br_emb) / 2
    pull = ((tl_emb - e_mean)**2 + (br_emb - e_mean)**2).mean()
    # Push
    delta = 1.0
    push = 0.0
    for i in range(n_gt):
        for j in range(n_gt):
            if i == j: continue
            push += torch.clamp(delta - (e_mean[i] - e_mean[j]).abs(),
                                min=0).sum()
    push /= max(n_gt * (n_gt - 1), 1)
    return pull + push

tl_emb = torch.tensor([[0.1], [0.9], [0.5]])
br_emb = torch.tensor([[0.15], [0.85], [0.55]])
print(f"Pull+Push loss: {pull_push_loss(tl_emb, br_emb, 3).item():.4f}")
```

### 실험 4: ExtremeNet Geometric Validation

```python
def valid_extreme_combination(T, L, B, R):
    """T, L, B, R: each (2,) — (x, y)"""
    # T_y ≤ L_y, R_y, B_y
    if T[1] > L[1] or T[1] > R[1] or T[1] > B[1]:
        return False
    # B_y ≥ ...
    if B[1] < L[1] or B[1] < R[1]:
        return False
    # L_x ≤ T_x, R_x, B_x
    if L[0] > T[0] or L[0] > B[0]:
        return False
    if R[0] < T[0] or R[0] < B[0]:
        return False
    return True

# Valid combination
T = torch.tensor([100., 50.])
L = torch.tensor([60., 100.])
B = torch.tensor([100., 150.])
R = torch.tensor([140., 100.])
print(f"Valid: {valid_extreme_combination(T, L, B, R)}")  # True

# Invalid (T_y > B_y)
T_bad = torch.tensor([100., 200.])
print(f"Invalid: {valid_extreme_combination(T_bad, L, B, R)}")  # False
```

## 🔗 실전 활용

| Application | Status |
|-------------|--------|
| 일반 detection | 거의 사용 안 됨 (CenterNet/FCOS 가 우위) |
| Text detection (oriented box) | corner-based 가 유리 — paddle OCR 등 |
| Crowd counting | extreme point 가 dense scene 에 robust |
| Historical / academic | DETR / Transformer detection 의 prequel |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Pair matching $O(N^2)$** | inference cost | CenterNet 의 single point 가 더 efficient |
| **Embedding 학습 어려움** | pull/push hyperparameter | 학습 도중 collapse 위험 |
| **Hourglass 무거움** | training cost | ResNet 으로 대체 가능 |
| **Corner 의 spatial sparsity** | extreme point 학습 어려움 | corner pooling 이 보완 |
| **Production deployment 복잡** | matching 의 non-trivial logic | 단순한 single-point 가 선호 |

## 📌 핵심 정리

$$\boxed{\text{CornerNet: } (\hat T, \hat B, e^t, e^b) \text{ → match by } |e^t - e^b| < \Delta}$$

$$\boxed{\text{Corner Pooling: } \text{TL}[i, j] = \max_{j' \geq j} F[i, j'] + \max_{i' \geq i} F[i', j]}$$

| Method | Key idea | Limitation |
|--------|---------|-----------|
| **CornerNet** | TL + BR pair + embedding | $O(N^2)$ matching |
| **ExtremeNet** | 4 extreme + center | geometric validation 강 |
| **CenterNet** (Ch4-03) | single center point | size regression 한계 |

## 🤔 생각해볼 문제

### 문제 1 (기초): Corner pooling 의 receptive field

corner pooling 의 receptive field 가 일반 conv 와 어떻게 다른가?

<details>
<summary>해설</summary>

일반 conv: $k \times k$ kernel 의 local 영역.

Corner pooling (TL): 우측 + 하단 전체 row/column 의 max → **non-local receptive field**. 한 corner 위치가 image 의 절반 (오른쪽 하단) 에서 정보 수집.

이 non-locality 가 corner pooling 의 power — 그러나 efficiency cost.

</details>

### 문제 2 (심화): Embedding dimension D 의 효과

D = 1 (paper default) vs D = 128 의 trade-off?

<details>
<summary>해설</summary>

**D = 1**:
- 단순, 학습 빠름
- 인접 box 가 비슷한 embedding 으로 collapse 위험
- 대부분 dataset 에서 충분

**D 큼** (128):
- 더 많은 instance 구분 가능
- Crowded scene 에 robust
- 학습 어려움 (high-dim embedding 의 collapse)

**Paper choice**: D = 1 — surprising 하지만 충분. 대부분 image 의 GT 수가 적음.

CornerNet+ 변형: higher D 시도 — marginal improvement.

</details>

### 문제 3 (논문 비평): Point-pair 가 왜 mainstream 안 됐나?

CornerNet 은 좋은 아이디어 였지만 production 에서 거의 사용 안 됨. 왜?

<details>
<summary>해설</summary>

**Production 단점**:
- Matching 의 algorithmic complexity ($O(N^2)$)
- Embedding 학습 의 instability
- Hourglass 의 training cost
- Edge / mobile deployment 어려움 (matching 이 GPU-friendly 하지 않음)

**경쟁 paradigm 의 우위**:
- CenterNet: 더 단순, multi-task 일반화
- FCOS: per-pixel dense supervision
- DETR: end-to-end set prediction (matching 을 architecture-level 에서)

**Historical 가치**:
- "Detection 을 keypoint problem 으로" 의 첫 시도
- Embedding-based instance discrimination 의 idea (이후 SimCLR / contrastive learning 영향)
- DETR 의 set prediction loss 의 prequel

**결론**: CornerNet 은 academic milestone 이지만 production 에는 부적합. 그러나 그 idea 는 modern detector 의 prequel.

</details>

---

<div align="center">

[◀ 이전](./03-centernet.md) | [📚 README](../README.md) | [다음 ▶](../ch5-detr/01-detr-architecture.md)

</div>
