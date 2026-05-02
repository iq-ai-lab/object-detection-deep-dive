# 04. RetinaNet & Focal Loss — Class Imbalance 의 수학적 해결 (Lin 2017)

## 🎯 핵심 질문

- One-stage detector 의 본질적 한계 — extreme class imbalance ($10^4$–$10^5$ anchor 중 대부분 background) — 가 왜 cross-entropy 로 해결 안 되는가?
- $FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log p_t$ 의 $(1 - p_t)^\gamma$ 가 왜 정확히 **exponential modulation** 인가? polynomial 이나 sigmoid 가 아닌 이유?
- $\gamma = 2$ 의 정량적 의미: $p_t = 0.9$ (easy) 시 $0.01\times$ CE, $p_t = 0.1$ (hard) 시 $0.81\times$ CE — 어떻게 도출되는가?
- $\alpha = 0.25$ 의 추가 weighting 이 $\gamma$-modulation 과 어떻게 결합하는가?
- RetinaNet 이 Focal Loss + FPN + ResNet 으로 처음 one-stage 가 two-stage 와 대등 (39.1 AP) 한 의의는?

## 🔍 왜 Focal Loss 가 detection 의 결정적 idea 였는가

One-stage 의 dense prediction (SSD, YOLO) 은 inference 가 빠르지만 mAP 는 two-stage (Faster R-CNN) 에 일관 뒤졌다. 그 원인이 backbone 이나 architectural 한계가 아니라 **loss function 의 class imbalance handling** 임을 Focal Loss 가 증명. Hard negative mining (SSD), $\lambda_{\text{noobj}}$ (YOLO) 같은 manual heuristic 을 단일 mathematical principle 로 통합 — modulating factor $(1-p_t)^\gamma$. 이후 Quality Focal Loss (GFL), Varifocal Loss 등 모든 dense detection 의 loss 가 Focal Loss 의 변주.

## 📐 수학적 선행 조건

- **Cross-entropy**: $\text{CE}(p, y) = -\log p_y$
- **Binary classification probability**: $p_t = p$ if $y = 1$, $p_t = 1 - p$ if $y = 0$ (sigmoid)
- **Class imbalance**: positive : negative ratio $\gg 1$
- **Hard negative mining** (Ch3-03)

## 📖 직관적 이해

```
Cross-Entropy 의 문제 (one-stage detection):

  CE(p_t) = -log(p_t)

  ┃ loss
 5┃ ●
 4┃ ●●
 3┃   ●●
 2┃     ●●●
 1┃        ●●●●●●●
 0┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━ p_t
  0.0    0.5         1.0
                    
  잘 분류된 example (p_t = 0.9):
    CE = -log(0.9) ≈ 0.10
  못 분류된 example (p_t = 0.1):
    CE = -log(0.1) ≈ 2.30
    
  비율 23 : 1 — 그러나 negative 가 10000:1 → 누적 background loss 가 압도

Focal Loss (γ = 2):

  FL(p_t) = -(1 - p_t)² log(p_t)
                 ↑
            modulating factor

  ┃ loss
 5┃ ●
 4┃ ●
 3┃  ●
 2┃    ●●
 1┃        ●●●
 0┃              ●●●●●●●●●●●●● ← easy example 거의 0
  ┗━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ p_t
  0.0    0.5         1.0

  잘 분류된 (p_t = 0.9): FL = (0.1)² · 0.10 = 0.001
  못 분류된 (p_t = 0.1): FL = (0.9)² · 2.30 = 1.86
  
  비율 1860 : 1 → easy example 의 누적 기여 압도적 감소
                  → background 가 더 이상 dominate 안 함

핵심 통찰:
  "잘 분류된 background 는 더 이상 학습 안 해도 됨"
  → modulating factor 가 자동 down-weight
```

**비유**: 시험 채점에서 모두에게 똑같이 점수를 매기면 (CE), 쉬운 문제 100개 푼 학생과 어려운 문제 10개 푼 학생이 같은 영향. Focal Loss 는 "쉬운 문제는 거의 무시, 어려운 문제 해석 어려움에 비례한 attention" — 분포의 tail 에 학습 집중.

## ✏️ 엄밀한 정의

### 정의 FL.1: $p_t$ Reformulation (binary)

binary classification: $y \in \{-1, +1\}$ (또는 $\{0, 1\}$), sigmoid output $p \in [0, 1]$:
$$p_t := \begin{cases} p & y = +1 \\ 1 - p & y = -1 \end{cases}$$

이 정의로 CE $= -\log p_t$ 가 양쪽 case 통합.

### 정의 FL.2: Focal Loss

$$FL(p_t) := -(1 - p_t)^\gamma \log p_t$$

paper default: $\gamma = 2$.

### 정의 FL.3: $\alpha$-Balanced Focal Loss

$$FL(p_t) := -\alpha_t (1 - p_t)^\gamma \log p_t$$

$$\alpha_t := \begin{cases} \alpha & y = +1 \\ 1 - \alpha & y = -1 \end{cases}$$

paper: $\alpha = 0.25$ — 즉 positive 에 작은 weight. 직관적으로 반대 같지만, $\gamma$ 의 modulation 이 이미 강력해서 $\alpha$ 는 fine-tune.

### 정의 FL.4: RetinaNet Architecture

ResNet + FPN backbone (Ch2-04 정의 P.2). 각 pyramid level 에 두 head:
- **Cls head**: $K \times A$ output (K class, A=9 anchor) — sigmoid
- **Box head**: $4 \times A$ output — smooth-L1

학습: cls loss = Focal Loss, box loss = smooth-L1, total $L = L_{\text{cls}} + L_{\text{box}}$.

### 정의 FL.5: Bias Initialization Trick

paper 의 detail: cls head 의 final layer bias $b = -\log((1 - \pi)/\pi)$, $\pi = 0.01$. 즉 학습 초기 모든 prediction 이 $p \approx 0.01$ → 학습 초반 explosive loss 회피.

## 🔬 정리와 증명

### 정리 FL.1: $\gamma$-Modulation 의 점근 행동

**명제**: $\gamma > 0$ 일 때 $(1 - p_t)^\gamma$ 는:
- $p_t \to 1$ 시 $\to 0$ — easy example 의 loss 가 0 으로 수렴
- $p_t \to 0$ 시 $\to 1$ — hard example 의 loss 가 CE 와 동일

**증명**: $(1 - p_t)^\gamma$ 가 $[0, 1]$ 의 연속 함수, $p_t = 0$ 에서 1, $p_t = 1$ 에서 0. 단조감소. $\gamma$ 가 클수록 감쇠 속도 빠름 ($p_t = 0.5$ 에서 $\gamma = 1$ 시 0.5, $\gamma = 2$ 시 0.25, $\gamma = 5$ 시 0.03). $\square$

> 💡 **결과**: easy example 의 loss 가 $(1-p_t)^\gamma$ 의 비율로 down-weighted, hard example 은 거의 영향 없음. 자동 hard mining.

### 정리 FL.2: Exponential Modulation 의 우위

**명제**: $(1 - p_t)^\gamma$ 의 exponential 은 polynomial $(1 - p_t)$ 의 단순 곱보다 더 강한 modulation 을 제공한다.

**증명**: $\gamma = 2$ 시 $p_t = 0.9$: $(0.1)^2 = 0.01$ — 100× 감쇠. polynomial $\gamma = 1$ 면 $0.1$ — 10× 감쇠. ratio 10×.

학습 도중 background 의 loss 누적: CE 만 → 모든 anchor 의 $\sum -\log p_t$, easy 가 dominant. FL ($\gamma=2$): $\sum (1-p_t)^2 (-\log p_t)$, easy 의 기여가 100× 줄어 hard 가 dominant. $\square$

> 💡 **함의**: $\gamma$ 가 1 일 때는 별 효과 없고, $\gamma = 5$ 정도면 너무 aggressive (hard 도 down-weight). $\gamma = 2$ 가 sweet spot — paper 의 ablation 에서 확인.

### 정리 FL.3: $\alpha = 0.25$ 의 역설적 정당성

**명제**: positive 는 더 중요할 텐데 $\alpha = 0.25 < 0.5$ 로 down-weight 한다. 그 이유는 $\gamma$-modulation 후 positive 의 effective weight 가 이미 충분히 크기 때문.

**증명 (정량)**: positive 의 $(1-p_t)^\gamma$ 가 학습 도중 ~$0.5$ 정도 (학습 중간), negative 의 $(1-p_t)^\gamma$ 가 ~$0.01$. 비율 $50 : 1$ 이미 positive 우세. 추가 $\alpha = 0.5$ 로 동일하게 두면 positive 가 over-weighted → $\alpha = 0.25$ 가 negative 에 small boost 로 균형. $\square$

> 💡 **결과**: $\alpha$ 와 $\gamma$ 의 결합 효과가 clean class balance — 단일 hyperparameter 가 아닌 두 축의 fine tuning.

### 정리 FL.4: RetinaNet 이 Two-Stage 와 대등한 의의

**관찰**: COCO test-dev mAP — RetinaNet (ResNet-101+FPN) 39.1, Faster R-CNN (ResNet-101+FPN) 36.2. **One-stage 가 two-stage 를 처음으로 능가**.

**원인 분해**:
1. **Focal Loss**: +5–7 mAP (class imbalance handling)
2. **FPN**: +3–4 mAP (multi-scale)
3. **ResNet-101 backbone**: +2 mAP (capacity)
4. **Anchor density**: 9 anchor / location 으로 dense 매칭

이 셋이 함께 — 어느 하나 빠지면 격차 회복 못 함. $\square$

> 💡 **결과**: detection paradigm 의 axis 가 "two-stage vs one-stage" 가 아니라 "loss + multi-scale + backbone" 으로 이동. 이후 YOLO v3+ 가 이 axis 를 그대로 따라감.

## 💻 구현 검증

### 실험 1: Focal Loss 손 구현 + γ Sweep 시각화

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def focal_loss(p_logits, targets, gamma=2.0, alpha=0.25):
    """
    p_logits: (N,) logits (binary)
    targets:  (N,) ∈ {0, 1}
    """
    p = torch.sigmoid(p_logits)
    p_t = p * targets + (1 - p) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    ce = -torch.log(p_t.clamp(min=1e-9))
    fl = alpha_t * (1 - p_t)**gamma * ce
    return fl.mean()

# γ sweep 시각화
p_t = torch.linspace(0.01, 0.99, 200)
ce = -torch.log(p_t)
plt.figure(figsize=(10, 5))
for gamma in [0, 0.5, 1, 2, 5]:
    fl = (1 - p_t)**gamma * ce
    plt.plot(p_t, fl, label=f'γ={gamma}')
plt.xlabel('p_t'); plt.ylabel('loss'); plt.legend()
plt.title('Focal Loss: easy examples down-weighted exponentially')
# γ=0 → CE, γ=2 → easy 의 loss ~ 0, γ=5 → 더 aggressive
```

### 실험 2: $\gamma$ 의 정량적 효과

```python
for gamma in [0, 1, 2, 5]:
    print(f"--- γ = {gamma} ---")
    for p_t in [0.99, 0.9, 0.5, 0.1, 0.01]:
        ce = -torch.log(torch.tensor(p_t)).item()
        fl = ((1 - p_t)**gamma) * ce
        ratio = fl / ce if ce > 0 else 0
        print(f"  p_t={p_t}: CE={ce:.3f}, FL={fl:.4f}, ratio={ratio:.4f}")
# γ=2, p_t=0.9: ratio = 0.01 — easy 가 100× 감쇠
# γ=2, p_t=0.1: ratio = 0.81 — hard 거의 그대로
```

### 실험 3: Toy Class Imbalance — CE vs FL

```python
# 1000 negative + 100 positive, 모두 학습 도중 random pred
torch.manual_seed(0)
n_pos, n_neg = 100, 10000
logits = torch.randn(n_pos + n_neg) * 0.5  # close to 0 → p ~ 0.5
targets = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)])
# CE per sample
ce_per = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
fl_per = focal_loss_per := \
    -(1 - (torch.sigmoid(logits)*targets + (1-torch.sigmoid(logits))*(1-targets)))**2 \
    * F.logsigmoid(logits) * targets - \
    (1 - (1-torch.sigmoid(logits)))**2 * 0  # 단순화 — 직접 계산

# 단순 비교
print(f"Total CE loss: {ce_per.sum():.1f}")
print(f"  pos contribution: {ce_per[targets > 0].sum():.1f}")
print(f"  neg contribution: {ce_per[targets == 0].sum():.1f}")
# negative 가 100× 더 많지만 loss 합도 100× → bg 가 학습 dominate
```

### 실험 4: Bias Initialization Trick

```python
import math
def init_cls_bias(layer, prior=0.01):
    """final cls layer 의 bias 를 -log((1-π)/π) 로 init"""
    bias_init = -math.log((1 - prior) / prior)
    layer.bias.data.fill_(bias_init)

# 효과: 학습 초기 sigmoid(b) ≈ 0.01 → 대부분 prediction 이 background 로 시작
# 학습 초반의 explosive bg loss 방지
import torch.nn as nn
cls_head = nn.Conv2d(256, 80 * 9, 1)
init_cls_bias(cls_head)
print(f"Initial bias: {cls_head.bias.mean().item():.3f}")  # ~ -4.6
print(f"Initial sigmoid: {torch.sigmoid(cls_head.bias).mean().item():.3f}")  # ~ 0.01
```

## 🔗 실전 활용

| Detector | Loss |
|----------|------|
| RetinaNet | Focal Loss (original) |
| FCOS | Focal Loss |
| YOLOv3+ | BCE + objectness — variant |
| Mask R-CNN | Smooth-L1 + CE (Focal 미사용) |
| Cascade R-CNN | CE per stage |
| GFL (Generalized Focal Loss) | Focal 의 일반화 — quality estimation |
| Varifocal Loss | 동일 idea, IoU-aware |
| DETR | CE + L1 + GIoU (Focal 미사용 — set prediction 으로 imbalance 자동 해결) |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Binary classification** | per-class sigmoid 가정 | softmax 변형도 가능 (Generalized FL) |
| **$\gamma$ hyperparameter** | dataset 마다 tuning | $\gamma = 2$ 가 robust default |
| **$\alpha$ tuning** | $\gamma$ 와 결합 효과 | 둘 동시 ablation 필요 |
| **Confidence calibration** | $p_t$ 가 calibrated 가정 | over-confident 시 modulation 부적합 |
| **Two-stage 에는 약함** | RPN 의 imbalance 가 이미 줄어듦 | two-stage 의 head 에서 효과 미미 |

## 📌 핵심 정리

$$\boxed{FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log p_t}$$

| $p_t$ | CE | FL ($\gamma=2$) | ratio |
|------|------|-----------------|-------|
| 0.99 | 0.010 | 0.0001 | 0.01 |
| 0.9  | 0.10 | 0.001 | 0.01 |
| 0.5  | 0.69 | 0.17  | 0.25 |
| 0.1  | 2.30 | 1.86  | 0.81 |
| 0.01 | 4.61 | 4.52  | 0.98 |

| 혁신 | 효과 |
|------|------|
| **$(1-p_t)^\gamma$ modulation** | 자동 hard mining |
| **Exponential decay** | polynomial 보다 강한 modulation |
| **$\alpha$-balance** | $\gamma$ 와 결합한 fine balance |
| **Bias init trick** | 초기 학습 안정 |
| **One-stage = Two-stage 대등 (RetinaNet 39.1 AP)** | detection paradigm 분기점 |

## 🤔 생각해볼 문제

### 문제 1 (기초): $\gamma = 0$ 의 Focal Loss?

$\gamma = 0$ 이면 Focal Loss 는 어떻게 되는가? 효과는?

<details>
<summary>해설</summary>

$(1 - p_t)^0 = 1$ → $FL = -\alpha_t \log p_t$ — 그냥 $\alpha$-balanced CE. modulating factor 효과 없음.

$\gamma = 0$ 일 때 $\alpha = 0.25$ 가 positive down-weight 으로 작용 → counterproductive. paper 의 ablation: $\gamma = 0, \alpha = 0.5$ → mAP 30.2; $\gamma = 0.5, \alpha = 0.25$ → 33.5; $\gamma = 2, \alpha = 0.25$ → 35.7. $\gamma$ 의 효과가 $\alpha$ 보다 훨씬 큼.

</details>

### 문제 2 (심화): Polynomial vs exponential modulation

$1 - p_t$ (linear) vs $(1 - p_t)^2$ (exponential) 의 학습 도중 dynamics 비교.

<details>
<summary>해설</summary>

학습 초기 ($p_t \approx 0.5$): linear factor 0.5, exponential 0.25 — 둘 다 비슷한 down-weight.

학습 후기 ($p_t \approx 0.9$): linear 0.1, exponential 0.01 — exponential 이 10× 더 강한 down-weight.

따라서:
- **Linear**: 학습 초기 영향 적고, 후기 모든 example 을 약간만 down-weight
- **Exponential**: 학습 후기에 easy 를 강하게 무시 → hard 에 학습 집중

dataset 에 따라 어느 것이 좋은지 다름. $\gamma$ 가 폴리노미얼 차수의 일반화 — $\gamma = 1$ linear, $\gamma = 2$ quadratic, ...

</details>

### 문제 3 (논문 비평): Focal Loss 가 정말 필요한가?

DETR (Ch5) 은 Focal Loss 없이 CE 만 사용해도 잘 동작한다. 차이점은?

<details>
<summary>해설</summary>

**DETR 의 imbalance 해결**:
- **Set prediction loss** + **Hungarian matching**: positive 의 수가 정확히 GT 수 (보통 3–10 per image)
- **No-object class**: 나머지 query 는 모두 ∅ class — class imbalance 가 architecture-level 에서 정의됨
- Anchor 가 없으므로 dense prediction 이 아님 — fixed N=100 query

**RetinaNet 의 imbalance**:
- Dense anchor (10⁴–10⁵) → background 가 압도
- Loss-level 해결 필수

**결론**: imbalance 자체가 본질이 아니라 architecture choice 의 부산물. Set prediction (DETR) 은 imbalance 를 architectural level 에서 회피, dense prediction (RetinaNet/YOLO) 은 loss-level 에서 해결.

**Hybrid**: Co-DETR (Zong 2023) 은 one-to-one + one-to-many assignment → DETR-like 와 RetinaNet-like 의 좋은 점 결합.

</details>

---

<div align="center">

[◀ 이전](./03-ssd.md) | [📚 README](../README.md) | [다음 ▶](./05-modern-yolo.md)

</div>
