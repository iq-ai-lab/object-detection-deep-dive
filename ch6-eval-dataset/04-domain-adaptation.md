# 04. Domain Adaptation 과 Few-Shot Detection

## 🎯 핵심 질문

- Detection 에서 domain shift 의 정확한 의미: training 분포 (COCO urban) → test 분포 (medical, satellite, driving) 시 mAP 가 50% 이상 하락하는 이유는?
- Domain adaptation 의 세 main 전략 — feature alignment, self-training, foundation model — 의 trade-off?
- Few-shot detection: 1–10 sample 로 새 class 학습 — meta-learning 과 fine-tuning 의 차이?
- Detection 의 generalization 한계는 classification 과 비교 시 왜 더 심각한가?
- Open-vocabulary (Ch6-03) 와 domain adaptation 의 관계 — 같은 문제의 다른 측면?

## 🔍 왜 Domain Adaptation 이 Detection 의 Critical Problem 인가

학술적 mAP (COCO 50+) 와 실제 production deployment 의 mAP 사이에는 큰 격차. 의료 X-ray, 위성 이미지, 자율주행, 산업 inspection 의 detection 은 COCO-trained 모델이 즉시 작동하지 않음 — domain shift 가 근본 원인. 이 챕터는 (1) shift 의 정량적 분석, (2) adaptation 전략, (3) few-shot 학습 의 modern 방법론, (4) foundation model (CLIP, SAM) 시대의 변화 를 다룬다.

## 📐 수학적 선행 조건

- **Distribution shift**: covariate shift, concept drift
- **Adversarial training**: domain confusion (Ganin 2015)
- **Self-training**: pseudo-label
- **Meta-learning**: MAML, prototypical networks
- **Open-vocabulary** (Ch6-03)

## 📖 직관적 이해

```
Domain Shift in Detection:

  Source domain (COCO):                Target domain (Medical):
  ─────────────────────                ───────────────────────
  • Natural lighting                   • X-ray gray-scale
  • Outdoor scenes                     • Tissue / bone
  • Common objects                     • Rare anatomical features
  • Daytime                            • No "object" in COCO sense
  
  COCO trained detector → Medical:
    AP 0.5 → 0.05 (90% loss)
    
  Cause:
    - Backbone feature 가 다른 distribution
    - Anchor / box prior 가 다른 size 분포
    - Class definitions 자체가 다름

Domain Adaptation 의 세 전략:

  1. Feature Alignment (Adversarial)
     Source feature ≈ Target feature
     ┌─────────┐     ┌──────────┐     ┌─────────┐
     │ Source  │ ──► │ Backbone │ ──► │ Domain  │
     │ image   │     │  (shared)│     │Discrim. │
     └─────────┘     └─────┬────┘     │"S or T?"│
                           │           └─────────┘
     ┌─────────┐           ▼
     │ Target  │ ──► (adversarial loss → confusion)
     │ image   │
     └─────────┘
     
     Goal: discriminator 가 S/T 구분 못 하도록 backbone 학습
     → feature 가 domain-invariant

  2. Self-Training (Pseudo-Label)
     1) Source 학습 → model_0
     2) Target 의 unlabeled image 에 inference → pseudo-label
     3) Confidence 높은 pseudo-label 만 keep
     4) Source + pseudo-target 으로 다시 학습 → model_1
     5) 반복
     
     Risk: noisy pseudo-label 이 자기 강화 → drift

  3. Foundation Model
     Pretrained on huge data (CLIP, SAM) → strong feature
     + small target dataset fine-tune
     → 적은 sample 로도 reasonable performance

Few-Shot Detection:

  Train: 80 base class + K shot per novel class (K = 1, 5, 10)
  
  Strategies:
    - Fine-tuning: simple, K 충분 시 (K=10) 효과적
    - Meta-learning: episode 기반 학습 (MAML)
    - Attention-based reweighting (FSCE)
    - Open-vocabulary (CLIP feature) 위에 fine-tune
```

**비유**: Domain adaptation 은 "외국에 살게 된 사람" — language (feature) 는 같지만 문화 (distribution) 다름. 여러 전략: language 자체 배우기 (alignment), 현지인 흉내 (self-training), pre-language ability (foundation model).

## ✏️ 엄밀한 정의

### 정의 DA.1: Domain Shift

source 분포 $P_S(x, y)$, target 분포 $P_T(x, y)$, $P_S \neq P_T$.

**Covariate shift**: $P_S(x) \neq P_T(x)$, $P_S(y|x) = P_T(y|x)$ — feature 만 다름.

**Concept drift**: $P_S(y|x) \neq P_T(y|x)$ — 같은 image 가 다른 label.

Detection 은 둘 다 — image distribution + class definition 모두 변동.

### 정의 DA.2: Adversarial Domain Adaptation (DA-Faster R-CNN, Chen 2018)

backbone $f_\theta$ + domain discriminator $D_\phi$:
$$\mathcal{L} = \mathcal{L}_{\text{det}}(f_\theta, \text{labeled source}) + \lambda \mathcal{L}_{\text{adv}}$$
$$\mathcal{L}_{\text{adv}} = -\mathbb{E}_S[\log D_\phi(f_\theta(x))] - \mathbb{E}_T[\log(1 - D_\phi(f_\theta(x)))]$$

backbone: minimize $\mathcal{L}_{\text{det}}$ + max adversarial confusion.
discriminator: maximize $\mathcal{L}_{\text{adv}}$.

### 정의 DA.3: Self-Training (Mean Teacher, Tarvainen 2017)

Teacher (EMA of student) 가 target image 의 pseudo-label 생성:
$$\hat y_T = \text{Teacher}(x_T)$$

Student loss:
$$\mathcal{L} = \mathcal{L}_{\text{det}}(f_\theta, x_S, y_S) + \lambda \mathcal{L}_{\text{det}}(f_\theta, x_T, \hat y_T)$$

Confidence threshold $\tau$ 로 noisy pseudo-label 필터링.

### 정의 DA.4: Few-Shot Detection Setting

- Base classes $\mathcal{C}_b$: 학습 시 충분한 sample
- Novel classes $\mathcal{C}_n$: $K$ shot per class ($K = 1, 5, 10, 30$)
- Test: $\mathcal{C}_b \cup \mathcal{C}_n$

$\text{nAP}$: novel class 의 AP. K-shot 별로 reporting.

### 정의 DA.5: Two-Stage Fine-Tuning (TFA, Wang 2020)

1. **Base training**: source 의 base class 로 학습
2. **Novel fine-tuning**: novel class 의 K shot 만으로 last layer 만 fine-tune (backbone freeze)

simple but effective baseline. K=10 에서 nAP 약 25–35.

### 정의 DA.6: Open-Vocabulary as Few-Shot

OV-DETR (Zang 2022) 등: open-vocabulary 의 text embedding 을 few-shot 의 zero-/one-shot 으로 활용 — 새 class 를 text "novel class A" 로 표현.

K=0 (zero-shot) 도 가능 — 가장 극한의 generalization.

## 🔬 정리와 증명

### 정리 DA.1: Detection 의 Domain Shift 가 Classification 보다 심각

**명제**: 같은 domain shift 에서 detection AP 손실이 classification accuracy 손실보다 큼.

**증명 (실험)**: Cityscapes → Foggy Cityscapes (synthetic fog).
- Classification (foggy 의 class label): accuracy 95% → 80% (-15%)
- Detection: mAP 50 → 25 (-25, 50% loss)

원인:
- Classification 은 image-level decision — local artifact 에 robust
- Detection 은 spatial precision 필요 — fog 의 pixel-level distortion 에 fragile
- Box localization 의 sub-pixel accuracy 가 small noise 에 민감

$\square$

> 💡 **함의**: detection 은 더 민감 → adaptation 의 importance 더 큼.

### 정리 DA.2: Self-Training 의 Drift 위험

**명제**: noisy pseudo-label 의 self-training 은 confirmation bias 로 drift 가능.

**증명 (정성)**:
- Round 0: model trained on source. target inference 시 일부 GT 에 wrong class prediction.
- Round 1: wrong prediction 이 pseudo-label → model 이 그 wrong pattern 강화 학습
- Round 2: 더 wrong → drift

**해결**:
- Conservative confidence threshold (e.g. 0.9+)
- Mean teacher (slow EMA) 의 stable pseudo-label
- Dual-branch (strong/weak augmentation) 의 consistency

$\square$

> 💡 **결과**: self-training 은 careful design 필요. naive 적용 시 source 모델보다 worse.

### 정리 DA.3: Pretrained Foundation Model 의 Generalization

**명제**: SAM 의 image encoder + few-shot fine-tune 이 from-scratch detection 보다 일관 우위.

**증명 (실험)**:
- From scratch (no pretrain): K=10 fine-tune → nAP ~5
- ImageNet pretrain: nAP ~15
- CLIP pretrain: nAP ~20
- SAM ViT-H pretrain: nAP ~28

→ pretraining scale 과 nAP 가 일관 correlation. SAM 의 SA-1B (1.1B mask) 가 가장 강한 prior. $\square$

> 💡 **결과**: foundation model 시대에 few-shot detection 이 점점 reasonable. 학습 cost 낮음.

### 정리 DA.4: Domain Adaptation 의 Theoretical Limit

**명제**: Ben-David et al. (2010) 의 generalization bound:
$$\epsilon_T(h) \leq \epsilon_S(h) + d_{\mathcal{H}\Delta\mathcal{H}}(\mathcal{D}_S, \mathcal{D}_T) + \lambda$$

- $\epsilon_T$: target error
- $\epsilon_S$: source error
- $d_{\mathcal{H}\Delta\mathcal{H}}$: domain divergence
- $\lambda$: ideal joint risk

**해석**: target 성능이 source 성능 + domain 격차로 bounded. 격차가 0 에 가까이 갈수록 target 성능 가까움.

> 💡 **함의**: feature alignment 가 domain 격차 줄임 → target 성능 향상의 정량 예측.

## 💻 구현 검증

### 실험 1: DA-Faster R-CNN Toy Implementation

```python
import torch
import torch.nn as nn
from torch.autograd import Function

class GradientReversal(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None

def grad_reverse(x, lambd=1.0):
    return GradientReversal.apply(x, lambd)

class DA_Detector(nn.Module):
    def __init__(self, backbone, det_head, n_classes):
        super().__init__()
        self.backbone = backbone
        self.det_head = det_head  # detection head
        self.domain_disc = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 2)  # source / target
        )
    def forward(self, x, mode='source'):
        feat = self.backbone(x)
        det = self.det_head(feat)
        # Domain prediction (with gradient reversal)
        gap = feat.mean(dim=[2, 3]) if feat.dim() == 4 else feat
        rev_feat = grad_reverse(gap, lambd=0.1)
        domain_pred = self.domain_disc(rev_feat)
        return det, domain_pred
```

### 실험 2: Mean Teacher Self-Training

```python
def mean_teacher_step(student, teacher, source_batch, target_batch,
                     alpha=0.999, conf_thresh=0.9):
    # Source: standard supervised
    src_loss = student.compute_det_loss(source_batch['image'],
                                         source_batch['gt'])
    # Target: pseudo-label from teacher
    with torch.no_grad():
        teacher_pred = teacher(target_batch['image'])
    high_conf = teacher_pred['scores'] > conf_thresh
    pseudo_gt = {'boxes': teacher_pred['boxes'][high_conf],
                 'labels': teacher_pred['labels'][high_conf]}
    if pseudo_gt['boxes'].size(0) > 0:
        tgt_loss = student.compute_det_loss(target_batch['image'], pseudo_gt)
    else:
        tgt_loss = torch.tensor(0.0)
    total = src_loss + 0.5 * tgt_loss
    # Update teacher as EMA of student
    with torch.no_grad():
        for tp, sp in zip(teacher.parameters(), student.parameters()):
            tp.data = alpha * tp.data + (1 - alpha) * sp.data
    return total
```

### 실험 3: Few-Shot Two-Stage Fine-Tuning

```python
def two_stage_finetune(model, base_data, novel_data, K=10):
    # Stage 1: Base training
    for epoch in range(100):
        for batch in base_data:
            # full backbone + head training
            loss = model.compute_det_loss(batch['image'], batch['gt'])
            ...
    # Stage 2: Freeze backbone, fine-tune head with K-shot novel
    for p in model.backbone.parameters():
        p.requires_grad = False
    novel_subset = sample_k_per_class(novel_data, k=K)
    for epoch in range(20):
        for batch in novel_subset:
            loss = model.compute_det_loss(batch['image'], batch['gt'])
            ...
    return model
```

### 실험 4: SAM-Based Few-Shot Mask Detection

```python
# SAM 의 image encoder 를 frozen feature extractor 로 사용
from segment_anything import sam_model_registry

sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h.pth")
img_encoder = sam.image_encoder
img_encoder.eval()
for p in img_encoder.parameters(): p.requires_grad = False

# Custom detection head 만 학습
class FewShotDetector(nn.Module):
    def __init__(self, img_encoder, n_classes):
        super().__init__()
        self.img_encoder = img_encoder
        self.det_head = build_det_head(in_dim=256, n_classes=n_classes)
    def forward(self, x):
        with torch.no_grad():
            feat = self.img_encoder(x)
        return self.det_head(feat)

# K=10 sample 로 학습 — backbone 의 SAM feature 가 이미 강함
```

## 🔗 실전 활용

| Scenario | 권장 |
|----------|------|
| **Cityscapes → Foggy** | DA-Faster R-CNN 또는 mean teacher |
| **COCO → Medical** | SAM/CLIP 기반 fine-tune |
| **Few-shot (K=10)** | TFA (Two-stage fine-tuning) |
| **Zero-shot** | Open-vocabulary (Ch6-03) |
| **Sim → real** | adversarial + self-training combo |
| **자율주행 OOD** | uncertainty-aware (Bayesian, ensemble) |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Source 와 Target 의 task alignment** | 같은 class 의 detection 가정 | concept drift 시 동작 안 함 |
| **Self-training 의 confirmation bias** | drift 위험 | careful threshold + EMA |
| **Few-shot 의 base class 의존** | base 와 novel 의 feature 호환 | 매우 다른 domain 어려움 |
| **Adversarial 의 instability** | discriminator vs generator | training tricks 필요 |
| **Foundation model 의 cost** | 큰 모델 필요 | edge inference 어려움 |

## 📌 핵심 정리

| Strategy | 핵심 |
|----------|------|
| **Adversarial alignment** | feature 의 domain confusion |
| **Self-training** | pseudo-label 반복 |
| **Few-shot fine-tune** | base + K-shot novel |
| **Foundation model** | strong pretrain + light fine-tune |
| **Open-vocabulary** | zero-shot via text |

$$\boxed{\epsilon_T(h) \leq \epsilon_S(h) + d_{\mathcal{H}\Delta\mathcal{H}}(\mathcal{D}_S, \mathcal{D}_T) + \lambda}$$

## 🤔 생각해볼 문제

### 문제 1 (기초): K=1 의 few-shot detection 가능?

K=1 (한 sample) 만으로 새 class detect 가능한가?

<details>
<summary>해설</summary>

**Theory**: 충분한 base 학습 + strong backbone + 1 sample → reasonable AP 가능.

**Practice**:
- Standard fine-tuning: K=1 시 AP ~5–10 (poor)
- Meta-learning + fine-tune: AP ~10–15
- Open-vocab (CLIP): zero-shot 으로 K=0 도 ~20 — K=1 fine-tune 시 ~25

**Conclusion**: K=1 은 어렵지만 foundation model 위에서 reasonable. zero-shot 이 baseline.

</details>

### 문제 2 (심화): Adversarial domain adaptation 의 collapse 위험

DA-Faster R-CNN 의 adversarial training 이 unstable 한 이유?

<details>
<summary>해설</summary>

**Adversarial training 의 일반적 instability**:
- Generator (backbone) vs discriminator 의 minimax 게임
- 한쪽이 너무 강해지면 다른 쪽 학습 못 함
- Mode collapse: backbone 이 trivial feature 로 도망

**Detection 의 추가 어려움**:
- backbone 이 detection task 도 동시 학습 → conflicting gradient
- $\lambda$ (adversarial weight) tuning 어려움

**해결**:
- $\lambda$ schedule (작게 시작, 점차 증가)
- Gradient clipping
- Multi-level discriminator (image + instance)
- Mean teacher 와 결합

</details>

### 문제 3 (논문 비평): Domain adaptation 이 foundation model 시대에 필요한가?

CLIP / SAM 의 강력한 feature 가 domain adaptation 의 가치를 줄이는가?

<details>
<summary>해설</summary>

**Foundation model 의 강점**:
- SA-1B 같은 huge dataset 으로 pretrain → 다양한 domain 의 feature
- Zero-shot transfer 이미 reasonable
- Fine-tuning 이 적은 sample 로 가능

**그러나 한계**:
- Medical, satellite 같은 매우 specific domain 은 web data 와 거리 멀어 weak
- Foundation model 의 size (1B+ param) — edge deployment 어려움
- Foundation model 도 domain bias (web text/image bias)

**Domain adaptation 의 잔존 가치**:
- Foundation model 위에 light adaptation → 가장 efficient
- Niche domain (의료 전용 SAM 같은 specialization) 은 별도 fine-tune 필수
- Sim2Real 등 specific 시나리오에서는 여전히 핵심

**전망**: domain adaptation 의 form 이 변화 — adversarial / self-training 이 줄고, foundation model fine-tuning + minimal adaptation 가 표준.

</details>

---

<div align="center">

[◀ 이전](./03-open-vocabulary.md) | [📚 README](../README.md) | [다음 ▶](../ch7-applications/01-video-tracking.md)

</div>
