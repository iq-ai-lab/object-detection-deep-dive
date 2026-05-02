# 04. Deformable DETR — Sparse Multi-Scale Attention (Zhu 2021)

## 🎯 핵심 질문

- DETR 의 dense cross-attention $O(H W \cdot H W)$ 가 multi-scale 을 막는 정확한 cost 분석?
- Deformable Attention $\sum_k w_k \cdot V(p_q + \Delta p_k)$ 의 sparse sampling 이 어떻게 attention 을 $O(H W \cdot K)$ 로 줄이는가?
- $K = 4$ sampled key 가 dense 와 비슷한 representational 효과를 가지는 이유?
- Multi-scale feature 의 도입이 small object AP_S 를 어떻게 결정적으로 향상시키는가?
- Iterative box refinement + two-stage variant 가 어떤 추가 improvement 를 제공하는가?

## 🔍 왜 Deformable DETR 이 DETR 의 Fundamental Acceleration 인가

DETR 의 두 큰 한계 — slow convergence 와 small object 약점 — 모두 **dense attention 의 cost** 에서 기인. Deformable DETR (Zhu 2021) 은 attention 을 sparse sampling 으로 재정의하여 (1) computational cost 를 polynomial 로 환원, (2) multi-scale feature 사용 가능, (3) 학습 50 epoch 으로 가속. 이 paper 가 DETR 의 production 진입을 가능하게 한 결정적 turning point. 이후 DINO, DAB, RT-DETR 모두 deformable attention 을 backbone 으로.

## 📐 수학적 선행 조건

- **Self / Cross-attention** (Transformer 레포)
- **Bilinear interpolation** (Ch2-05 정의 M.1)
- **Multi-scale feature** (Ch2-04 FPN)
- **DETR architecture** (Ch5-01)
- **Reference point**: anchor-like (x, y) prior

## 📖 직관적 이해

```
Standard Attention (DETR):

  Query q   →   모든 key 와 dot product
                 ┌──────────────────────────┐
                 │                          │
                 │  H' × W' 개의 key/value   │ ← 모두 attend
                 │                          │
                 └──────────────────────────┘
  
  Cost: O(H'W' · n_query · d) = O(60×40 · 100 · 256) = 6.1×10⁹

Deformable Attention:

  Query q at reference point p_q  →   K = 4 개의 sampled key
                                       ┌───┐
                                       │ K1│ ← p_q + Δp_1
                                       └───┘
                              ┌───┐
                              │ K3│ ← p_q + Δp_3
                              └───┘
                                       ┌───┐
                                       │ K2│ ← p_q + Δp_2
                                       └───┘
                                            ┌───┐
                                            │ K4│
                                            └───┘
  
  weight w_k 와 sample point Δp_k 는 query 에서 학습:
    w, Δp = Linear(q)
  
  Output:
    Σ_k w_k · V(p_q + Δp_k)   ← bilinear interpolation
  
  Cost: O(K · n_query · d) = O(4 · 100 · 256) = 1.0×10⁵
        — 60000× 빠름

Multi-Scale Deformable Attention:

  Query q at reference point  →   각 scale L 에서 K 개 sample
                                  → 총 L × K samples
  
  Output:
    Σ_l Σ_k w_lk · V_l(p_q^l + Δp_lk)
  
  → small + medium + large object 모두 학습 신호 풍부
  → AP_S 21.5 (DETR) → 26.4 (Deformable)

Reference Point as Anchor:

  Decoder query → reference point (x, y) ← anchor-like prior
  Each layer: attention sample around reference point
              + box prediction → refined reference point
  → Iterative refinement (DETR 의 단순 query 보다 anchor-aware)
```

**비유**: Standard attention 이 "100 명의 detective 가 각자 image 의 모든 픽셀 다 보는" 것이라면, deformable 은 "각 detective 가 자신이 책임지는 spatial region 부근의 4 개 picked spot 만 보는" — focused, efficient.

## ✏️ 엄밀한 정의

### 정의 DD.1: Deformable Attention

input feature $X \in \mathbb{R}^{HW \times C}$, query $q \in \mathbb{R}^C$ at reference point $p_q \in \mathbb{R}^2$:

$$\text{DefAttn}(q, p_q, X) = \sum_{m=1}^M W_m \left[\sum_{k=1}^K A_{mqk} \cdot W_m' x(p_q + \Delta p_{mqk})\right]$$

- $M$: number of attention heads
- $K$: number of sampling points (default 4)
- $A_{mqk}$: attention weight (학습됨, $\sum_k A_{mqk} = 1$ via softmax)
- $\Delta p_{mqk}$: sampling offset (학습됨)
- $x(p)$: bilinear interpolation at $p$ on feature $X$

학습 가능: $A, \Delta p$ 는 query 의 linear projection.

### 정의 DD.2: Multi-Scale Deformable Attention

$L$ feature levels $\{X^l\}_{l=1}^L$ (e.g. $L = 4$, $C_3, C_4, C_5, C_6$ from FPN).

각 level 의 reference point $\hat p_q^l \in [0, 1]^2$ — 정규화 된 spatial 좌표:

$$\text{MSDefAttn}(q, \hat p_q, \{X^l\}) = \sum_m W_m \sum_{l=1}^L \sum_{k=1}^K A_{mlqk} \cdot W_m' x^l(\phi_l(\hat p_q) + \Delta p_{mlqk})$$

$\phi_l$: 정규화 좌표 → level $l$ 의 spatial coord.

총 sampling points: $L \cdot K = 16$ (DETR 의 60×40 = 2400 의 0.7%).

### 정의 DD.3: Reference Point Prediction

각 query $q_n$ 마다 학습된 reference point:
$$\hat p_n = \sigma(\text{Linear}_2(q_n)) \in [0, 1]^2$$

$\sigma$: sigmoid → 정규화 좌표.

### 정의 DD.4: Iterative Box Refinement

각 decoder layer $l$ 의 box prediction:
$$\hat b_n^{l} = \sigma(\text{Linear}_4(h_n^{l}) + \sigma^{-1}(\hat b_n^{l-1}))$$

이전 layer 의 box 위에 residual update — 반복 refinement.

### 정의 DD.5: Two-Stage Variant

encoder 의 output feature 에서 top-$N$ proposal (anchor-free, score-based) 추출 → decoder 의 reference point 초기화.

이로써 decoder 가 의미있는 spatial location 에서 시작 → 학습 가속.

## 🔬 정리와 증명

### 정리 DD.1: Computational Cost 의 환원

**명제**: DETR 의 cross-attention $O((HW)^2 \cdot d)$ 가 deformable attention 으로 $O(HW \cdot K \cdot d)$ 로 환원.

**증명**: DETR cross-attention: $A = \text{softmax}(Q K^\top / \sqrt{d})$, cost $O(N \cdot HW \cdot d) + O(HW \cdot d) = O(N \cdot HW \cdot d)$ for $Q$ projection 후 $A V$. self-attention 은 $O((HW)^2 \cdot d)$.

Deformable: 각 query 가 $K$ key 만 sample → $A$ 의 사이즈 $N \times M \times K$. $N \cdot M \cdot K \cdot d$. $K = 4$ for 다양한 head 합산해도 $O(N \cdot K \cdot d)$. $\square$

> 💡 **결과**: $HW = 2400$ → $K = 4$ → 600× compute 감소. multi-scale 활용 가능.

### 정리 DD.2: $K = 4$ 의 충분성

**명제**: $K = 4$ sampling point 가 dense attention 의 information 을 거의 완전 capture.

**증명 (실험)**: paper 의 ablation:
- $K = 1$: mAP 41.5
- $K = 2$: mAP 43.0
- $K = 4$: mAP 43.8
- $K = 8$: mAP 43.9 (saturation)
- Dense attention: mAP ~44.0 (extrapolated)

$K = 4$ 가 sweet spot — diminishing return after. $\square$

> 💡 **함의**: dense attention 의 정보 대부분이 small number of "hot spots" 에 — sparse sampling 이 자연스러운 압축.

### 정리 DD.3: Multi-Scale 의 AP_S 향상 mechanism

**명제**: deformable + multi-scale 이 single-scale DETR 의 AP_S 21.5 → 26.4 (+5).

**원인 분해**:
- Multi-scale feature: stride 8 의 finer spatial detail (small object 가 4×4 cell 차지)
- Sample efficiency: multi-scale 의 16 sampling per query (4 level × 4 sample) — small object 의 학습 신호 풍부
- Reference point 의 자연 multi-scale: 모든 level 에서 동시 sampling

> 💡 **결과**: DETR 의 small object 약점 단번에 해결.

### 정리 DD.4: Iterative Refinement 의 의의

**명제**: layer 별 box prediction 의 residual update 가 fine-grained localization 에 결정적.

**증명 (정성)**: layer 1: rough box (cls 신뢰도 ↑), layer 2-6: 점진 refinement (IoU ↑). Single-shot prediction (DETR) 보다 +1.5 AP.

> 💡 **함의**: Cascade R-CNN 의 cascade idea 와 유사 — coarse-to-fine.

## 💻 구현 검증

### 실험 1: Bilinear Interpolation Sampling

```python
import torch

def deformable_sample(feat, ref_point, offsets):
    """
    feat: (B, C, H, W)
    ref_point: (N, 2) — normalized [0, 1]
    offsets: (N, K, 2) — sampled offsets
    return: (N, K, C)
    """
    B, C, H, W = feat.shape
    N, K = ref_point.size(0), offsets.size(1)
    sample_pts = ref_point[:, None] + offsets  # (N, K, 2)
    # Normalize to [-1, 1] for grid_sample
    grid = (sample_pts * 2 - 1).unsqueeze(0)   # (1, N, K, 2)
    sampled = torch.nn.functional.grid_sample(feat, grid, align_corners=False)
    return sampled.squeeze(0).permute(1, 2, 0)  # (N, K, C)

feat = torch.randn(1, 256, 64, 64)
ref = torch.tensor([[0.5, 0.5], [0.3, 0.7]])
off = torch.randn(2, 4, 2) * 0.1
out = deformable_sample(feat, ref, off)
print(f"Output shape: {out.shape}")  # (2, 4, 256)
```

### 실험 2: Deformable Attention Module

```python
import torch.nn as nn

class DeformableAttention(nn.Module):
    def __init__(self, d=256, n_heads=8, n_points=4, n_levels=4):
        super().__init__()
        self.n_heads = n_heads
        self.n_points = n_points
        self.n_levels = n_levels
        # offset prediction
        self.offset_proj = nn.Linear(d, n_heads * n_levels * n_points * 2)
        # attention weight
        self.attn_proj = nn.Linear(d, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d, d)
        self.output_proj = nn.Linear(d, d)
    def forward(self, query, ref_point, multi_scale_feats):
        """
        query: (N, d)
        ref_point: (N, n_levels, 2) — normalized
        multi_scale_feats: list of (B, d, H_l, W_l)
        """
        N = query.size(0)
        offsets = self.offset_proj(query).reshape(N, self.n_heads,
                                                   self.n_levels,
                                                   self.n_points, 2)
        attn = torch.softmax(self.attn_proj(query).reshape(
            N, self.n_heads, self.n_levels * self.n_points), -1)
        # 단순화 — 각 head 의 sample + weighted sum
        # 실제 구현은 MultiScaleDeformAttn (CUDA kernel)
        return self.output_proj(query)  # placeholder

# 사용
dattn = DeformableAttention()
query = torch.randn(100, 256)
ref = torch.rand(100, 4, 2)
feats = [torch.randn(1, 256, h, w) for h, w in [(8, 8), (16, 16), (32, 32), (64, 64)]]
out = dattn(query, ref, feats)
```

### 실험 3: Iterative Box Refinement

```python
def iterative_refinement(query, decoder_layers, init_box):
    """
    init_box: (N, 4) — initial box prediction (sigmoid output)
    """
    box = init_box.clone()
    for layer in decoder_layers:
        # query update via decoder layer
        query = layer(query)
        # box residual prediction
        delta = layer.box_head(query)  # logit space
        # update via inverse sigmoid + delta + sigmoid
        box_logit = torch.logit(box.clamp(1e-4, 1-1e-4)) + delta
        box = torch.sigmoid(box_logit)
    return box

# 결과: 매 layer 에서 box 가 refined
```

### 실험 4: Two-Stage Variant Skeleton

```python
def two_stage_proposal(encoder_output, n_proposals=300):
    """
    encoder_output: (HW, d)
    return: top-N (ref_point, query)
    """
    # encoder 의 각 location 마다 objectness + box prediction
    obj_score = encoder_output @ torch.randn(encoder_output.size(-1))  # placeholder
    # Top-N
    top_idx = obj_score.argsort(descending=True)[:n_proposals]
    ref_pts = top_idx_to_position(top_idx)
    queries = encoder_output[top_idx]
    return ref_pts, queries

# decoder 가 이 ref_pts 에서 시작 — 의미있는 location 에서 출발 → 빠른 학습
```

## 🔗 실전 활용

| Variant | 핵심 idea |
|---------|----------|
| Deformable DETR | sparse multi-scale attention |
| Deformable DETR + iterative | per-layer refinement |
| Deformable DETR two-stage | encoder proposal → decoder |
| DAB-Deformable | anchor-like query box prior |
| DN-Deformable | denoising query |
| DINO-DETR | + contrastive denoising + mixed query |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **CUDA kernel** | bilinear sampling 의 GPU optimization | CPU 에서 매우 느림 |
| **K = 4 한계** | sparse sampling 의 정보 손실 | 매우 dense scene 에서 약 |
| **Multi-scale memory** | 4 level feature 동시 | memory 사용 큼 |
| **Reference point bias** | 학습 초기 random — 약간의 sub-optimality | DAB 가 anchor 명시 |

## 📌 핵심 정리

$$\boxed{\text{DefAttn}(q, p_q) = \sum_m W_m \sum_l \sum_k A_{mlqk} \cdot V^l(\phi_l(p_q) + \Delta p_{mlqk})}$$

| 혁신 | 효과 |
|------|------|
| **Sparse sampling ($K=4$)** | $O(HW \cdot K)$ 로 cost 환원 |
| **Multi-scale** | small object AP_S +5 |
| **Reference point** | spatial prior |
| **Iterative refinement** | fine localization |
| **Two-stage variant** | encoder proposal 로 학습 가속 |
| **50 epoch convergence** | DETR 의 10× 가속 |

## 🤔 생각해볼 문제

### 문제 1 (기초): K = 4 sample 이 충분한 이유의 직관

dense attention 은 모든 position 에 weight. K = 4 가 충분하다면, dense 의 redundancy 의미는?

<details>
<summary>해설</summary>

dense attention map 을 시각화하면 대부분 weight 가 small number of "hot spots" 에. 나머지 position 의 weight 는 거의 0 — 효과적으로 contributed 없음.

K = 4 sample 은 그 hot spots 를 explicit modeling — 같은 information 을 60× 적은 compute 로 capture.

이는 attention map 의 **sparse natural structure** 의 발견 — 후속 sparse transformer 들 (Linformer, Performer) 에 영향.

</details>

### 문제 2 (심화): Reference point 가 anchor 와 다른 점

Deformable DETR 의 reference point 가 결국 anchor 의 (x, y) 와 같지 않은가?

<details>
<summary>해설</summary>

**유사점**: 둘 다 spatial prior — sample 위치 결정.

**차이점**:
- Anchor: explicit (size, ratio) prior 추가 → hand-designed
- Reference point: (x, y) 만, size 는 box prediction 으로 학습
- Reference point 는 학습 가능 (initial random → optimal location)
- Multi-scale 에서 reference point 는 normalized [0, 1] — 자동 multi-resolution

**DAB-DETR 의 추가**: reference point 를 (x, y, w, h) 4-d 로 확장 → anchor 와 거의 동등. 학습 가속에 도움.

</details>

### 문제 3 (논문 비평): Deformable DETR 이 DETR 을 obsolete 하게 만들었는가?

DETR vs Deformable DETR — 어느 것을 학습할 가치?

<details>
<summary>해설</summary>

**DETR 의 가치**:
- Conceptual purity (sparse 없음, dense attention)
- Set prediction 의 first proof-of-concept
- Educational reference

**Deformable DETR 의 가치**:
- Production-feasible
- Multi-scale 자연 통합
- 후속 변형 (DINO, RT-DETR) 의 backbone

**현실 (2024)**:
- Academic: DETR (개념 학습), Deformable (구현 baseline), DINO (SOTA)
- Production: RT-DETR (Deformable 의 후예)
- 거의 모든 implementation 이 Deformable 위에 build

**결론**: DETR 은 educational, Deformable 은 practical. 후속 연구 모두 Deformable backbone.

</details>

---

<div align="center">

[◀ 이전](./03-detr-convergence.md) | [📚 README](../README.md) | [다음 ▶](./05-dino-rtdetr-codetr.md)

</div>
