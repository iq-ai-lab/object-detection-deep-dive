# 02. IoU 와 Box Regression Loss 의 진화

## 🎯 핵심 질문

- IoU 가 evaluation metric 으로는 자연스럽지만 **loss function** 으로 쓰면 어떤 문제가 생기는가?
- Smooth-L1 / L2 box regression 이 왜 IoU 와 직접 상관되지 않는가?
- GIoU (Rezatofighi 2019) 의 enclosing box term $|C \setminus (A \cup B)| / |C|$ 는 정확히 어떤 IoU 의 한계를 해결하는가?
- DIoU 의 center distance penalty, CIoU 의 aspect ratio term 은 각각 어떤 수렴 속도/품질 개선을 주는가?
- 현대 detector (YOLOv8 · DETR · DINO) 는 어떤 box loss 를 쓰며, 그 선택의 동기는?

## 🔍 왜 IoU 의 진화가 중요한가

**Detection 의 box quality** 는 IoU 로 평가하는데, 학습 loss 가 L1/L2 이면 평가-학습 불일치 (proxy gap) 가 발생한다. GIoU/DIoU/CIoU 는 이 gap 을 줄이려는 일련의 시도이며, 각 변형이 **이전 변형의 어떤 실패 모드** 를 어떻게 해결했는지를 추적하면 modern detector 의 loss 선택을 이해할 수 있다.

## 📐 수학적 선행 조건

- **Set algebra**: $|A \cap B|, |A \cup B|, |C \setminus S|$
- **Smallest enclosing box**: 두 axis-aligned rectangle 을 모두 포함하는 가장 작은 axis-aligned rectangle
- **Differentiability of $\min, \max$ on $\mathbb{R}$**: subgradient 의미에서 거의 모든 곳에서 differentiable
- **L1 / L2 / Smooth-L1 loss** (선행)

## 📖 직관적 이해

```
Case A: 박스 비겹침 (disjoint)
  ┌───┐
  │ A │            B
  └───┘          ┌───┐
                 │   │
                 └───┘
  IoU = 0    (모든 disjoint pair 가 같은 값)
  Gradient = 0  → 학습 불가

Case B: 한 박스가 다른 박스 안
  ┌─────────┐
  │   ┌──┐  │
  │   │ B│  │   (A ⊃ B)
  │   └──┘  │
  └─────────┘ A
  IoU 는 |B|/|A| 만 의존, 위치 정보 X
  → DIoU 의 center distance 가 해결

Case C: 같은 IoU, 다른 모양
  ┌────┐     ┌──────┐
  │    │     │      │
  │    │     │      │
  │    │     │      │
  └────┘     └──────┘
   tall       wide   같은 IoU 라도 aspect ratio 차이
  → CIoU 의 aspect term 이 해결
```

**비유**: IoU 는 "겹침 비율" 만 보는데, 실제로 학습이 잘 되려면 (1) 안 겹치는 정도, (2) 중심 어긋난 정도, (3) 모양 차이 까지 다층적인 신호가 필요하다. GIoU → DIoU → CIoU 는 이 신호들을 차례대로 추가한 것이다.

## ✏️ 엄밀한 정의

### 정의 2.1: GIoU (Rezatofighi et al. 2019)

두 box $A, B$ 와 그 둘을 모두 포함하는 smallest enclosing axis-aligned rectangle $C$ 에 대해:
$$\text{GIoU}(A, B) := \text{IoU}(A, B) - \frac{|C \setminus (A \cup B)|}{|C|} \in [-1, 1]$$

**Loss**: $\mathcal{L}_{\text{GIoU}} = 1 - \text{GIoU}$.

### 정의 2.2: DIoU (Zheng et al. 2020)

두 box 의 중심을 $\rho_A, \rho_B$, $C$ 의 대각선 길이를 $d_C$ 라 할 때:
$$\text{DIoU}(A, B) := \text{IoU}(A, B) - \frac{\|\rho_A - \rho_B\|_2^2}{d_C^2}$$

### 정의 2.3: CIoU (Zheng et al. 2020)

aspect ratio penalty:
$$v := \frac{4}{\pi^2} \left(\arctan \frac{w_A}{h_A} - \arctan \frac{w_B}{h_B}\right)^2$$

trade-off coefficient $\alpha = v / (1 - \text{IoU} + v)$. 그러면:
$$\text{CIoU}(A, B) := \text{DIoU}(A, B) - \alpha v$$

## 🔬 정리와 증명

### 정리 2.1: IoU Loss 는 disjoint box pair 에서 plateau 를 갖는다

**명제**: $A \cap B = \emptyset$ 인 모든 box pair 에서 $\text{IoU}(A, B) = 0$. 따라서 disjoint 영역에서 $\nabla_{\hat b} \text{IoU} = 0$ (a.e.).

**증명**: 정의에 의해 $|A \cap B| = 0 \Rightarrow \text{IoU} = 0$. 작은 perturbation $\hat b + \epsilon$ 가 여전히 disjoint 하면 IoU 는 $0$ 으로 유지. 따라서 거의 모든 disjoint 영역에서 gradient 가 0. $\square$

> 💡 **함의**: Disjoint pair 가 학습 초기에 흔하다. IoU loss 만으로는 이 영역에서 학습 신호가 없다. L1 / Smooth-L1 이 함께 쓰이거나 GIoU 로 대체.

### 정리 2.2: GIoU 는 disjoint 영역에서도 의미있는 gradient 를 제공한다

**명제**: $A \cap B = \emptyset$ 일 때 $\text{GIoU}(A, B) = -|C \setminus (A \cup B)| / |C| \neq 0$ 이며, $|C|$ 가 $A, B$ 의 위치에 smooth 하게 의존하므로 gradient 가 일반적으로 0 이 아니다.

**증명**: $A \cap B = \emptyset \Rightarrow |A \cup B| = |A| + |B|$. 그러면:
$$\text{GIoU} = 0 - \frac{|C| - |A| - |B|}{|C|} = -1 + \frac{|A| + |B|}{|C|}$$

$C$ 는 $A, B$ 모두 포함하는 smallest box 이므로 $|C| \geq |A| + |B|$ (equality 는 $A, B$ 정렬+인접 시). 따라서 $\text{GIoU} \in [-1, 0)$. $A$ 또는 $B$ 의 좌표 변화가 $|C|$ 의 변화를 유도, gradient 존재. $\square$

> 💡 **결과**: GIoU 는 disjoint pair 도 "거리에 비례한 페널티" 를 받게 만든다 → 학습이 가능.

### 정리 2.3: DIoU 의 수렴 속도 우위 (정성적)

**관찰**: 한 박스가 다른 박스 내부 (포함 관계) 일 때 GIoU 는 IoU 와 같은 값 ($|A \cap B|/|A \cup B| - 0$), 즉 GIoU 가 추가 신호를 못 준다. DIoU 는 center distance term 으로 이 경우에도 "중심이 일치할 때까지" 의 gradient 를 준다.

**증명 스케치**: $A \subset B$ 이면 $C = B$, $|C \setminus (A \cup B)| = 0 \Rightarrow$ GIoU = IoU. DIoU 는 $\|\rho_A - \rho_B\|_2^2 / d_C^2$ 이 0 이 아니므로 추가 페널티. $A$ 의 중심을 $B$ 의 중심으로 옮기는 gradient 가 명확하게 존재. $\square$

> 💡 **YOLOv4/v5/v8 의 선택**: 학습 속도 + 최종 IoU 모두 향상되어 CIoU 가 default.

## 💻 NumPy / PyTorch 구현 검증

### 실험 1: IoU vs GIoU 의 disjoint plateau 비교

```python
import torch
import matplotlib.pyplot as plt

def box_area(b):
    return (b[..., 2] - b[..., 0]).clamp(0) * (b[..., 3] - b[..., 1]).clamp(0)

def iou_pair(a, b):
    lt = torch.max(a[..., :2], b[..., :2])
    rb = torch.min(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(0).prod(-1)
    union = box_area(a) + box_area(b) - inter
    return inter / union.clamp(1e-9)

def giou_pair(a, b):
    iou = iou_pair(a, b)
    # 정확한 inter / union
    inter_lt = torch.max(a[..., :2], b[..., :2])
    inter_rb = torch.min(a[..., 2:], b[..., 2:])
    inter = (inter_rb - inter_lt).clamp(0).prod(-1)
    union = box_area(a) + box_area(b) - inter
    # smallest enclosing box C
    encl_lt = torch.min(a[..., :2], b[..., :2])
    encl_rb = torch.max(a[..., 2:], b[..., 2:])
    enclose = (encl_rb - encl_lt).clamp(0).prod(-1)
    return iou - (enclose - union) / enclose.clamp(1e-9)

# A 를 고정, B 를 우측으로 멀리 옮기면서 IoU vs GIoU 비교
A = torch.tensor([0., 0., 10., 10.])
ious, gious = [], []
shifts = torch.linspace(0, 50, 50)
for s in shifts:
    B = torch.tensor([s, 0., s + 10., 10.])
    ious.append(iou_pair(A, B).item())
    gious.append(giou_pair(A, B).item())
# IoU 는 s=10 이후 계속 0, GIoU 는 단조감소
```

### 실험 2: DIoU center-distance penalty

```python
def diou_pair(a, b):
    iou = iou_pair(a, b)
    cax = (a[..., 0] + a[..., 2]) / 2
    cay = (a[..., 1] + a[..., 3]) / 2
    cbx = (b[..., 0] + b[..., 2]) / 2
    cby = (b[..., 1] + b[..., 3]) / 2
    rho2 = (cax - cbx)**2 + (cay - cby)**2
    lt = torch.min(a[..., :2], b[..., :2])
    rb = torch.max(a[..., 2:], b[..., 2:])
    diag2 = ((rb - lt)**2).sum(-1)
    return iou - rho2 / diag2.clamp(1e-9)

# A ⊂ B 일 때 GIoU = IoU 인데 DIoU 는 center 차이를 잡음
A = torch.tensor([2., 2., 6., 6.])
B = torch.tensor([0., 0., 10., 10.])  # B 가 A 를 포함
print(f"IoU={iou_pair(A,B):.3f}, GIoU={giou_pair(A,B):.3f}, DIoU={diou_pair(A,B):.3f}")
```

### 실험 3: CIoU aspect-ratio term

```python
import math

def ciou_pair(a, b):
    iou = iou_pair(a, b)
    # center distance / diag
    cax = (a[..., 0] + a[..., 2]) / 2; cay = (a[..., 1] + a[..., 3]) / 2
    cbx = (b[..., 0] + b[..., 2]) / 2; cby = (b[..., 1] + b[..., 3]) / 2
    rho2 = (cax - cbx)**2 + (cay - cby)**2
    lt = torch.min(a[..., :2], b[..., :2])
    rb = torch.max(a[..., 2:], b[..., 2:])
    diag2 = ((rb - lt)**2).sum(-1)
    # aspect ratio
    wa, ha = a[..., 2] - a[..., 0], a[..., 3] - a[..., 1]
    wb, hb = b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]
    v = (4 / math.pi**2) * (torch.atan(wa / ha.clamp(1e-9))
                            - torch.atan(wb / hb.clamp(1e-9)))**2
    alpha = v / (1 - iou + v + 1e-9)
    return iou - rho2 / diag2.clamp(1e-9) - alpha * v

# tall vs wide 같은 IoU 라도 CIoU 는 차별화
A = torch.tensor([0., 0., 4., 10.])   # tall
B = torch.tensor([0., 0., 10., 4.])   # wide
C = torch.tensor([0., 0., 4., 10.])   # 같은 모양
print(f"A vs B: IoU={iou_pair(A,B):.3f}, CIoU={ciou_pair(A,B):.3f}")
print(f"A vs C: IoU={iou_pair(A,C):.3f}, CIoU={ciou_pair(A,C):.3f}")
```

### 실험 4: Loss landscape 비교 (1D toy)

```python
# Target box 고정, prediction 을 1D 로 옮기면서 loss 표면 그리기
target = torch.tensor([5., 0., 15., 10.])
shifts = torch.linspace(-20, 30, 200)
losses = {"L1": [], "IoU": [], "GIoU": [], "DIoU": [], "CIoU": []}
for s in shifts:
    pred = torch.tensor([s, 0., s + 10., 10.])
    losses["L1"].append((pred - target).abs().sum().item())
    losses["IoU"].append(1 - iou_pair(pred, target).item())
    losses["GIoU"].append(1 - giou_pair(pred, target).item())
    losses["DIoU"].append(1 - diou_pair(pred, target).item())
    losses["CIoU"].append(1 - ciou_pair(pred, target).item())
# IoU 는 disjoint 구간 에서 평탄 (1.0), GIoU/DIoU/CIoU 는 단조 감소
```

## 🔗 실전 활용

| Detector | Box Loss | 동기 |
|----------|----------|------|
| Faster R-CNN | Smooth-L1 | early era, IoU loss 미성숙 |
| YOLOv3 | Squared error | 단순, 빠른 학습 |
| YOLOv4 | CIoU | aspect-aware, 수렴 빠름 |
| YOLOv5/v8 | CIoU (default) | production 표준 |
| RetinaNet | Smooth-L1 | Focal loss 와 결합 |
| FCOS | IoU loss | per-pixel regression 에 자연 |
| DETR | L1 + GIoU | set prediction 의 matching cost 에서도 동일 |
| DINO-DETR | L1 + GIoU | DETR 계승, GIoU 가 안정 |

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Axis-aligned 가정** | 모든 box 가 image axis 정렬 | rotated object 는 별도 IoU 정의 필요 (rotated GIoU) |
| **Convex shape** | rectangle 만 다룸 | mask IoU 는 별도 (Ch2-05) |
| **CIoU 의 trade-off $\alpha$ stop-gradient** | $\alpha$ 의 미분이 없음 | 구현 시 `with torch.no_grad()` 권장 |
| **Numerical stability** | $\arctan$ 계산 시 $h \to 0$ 위험 | clamp 필수 |

## 📌 핵심 정리

$$\boxed{\text{IoU} = \frac{|A \cap B|}{|A \cup B|}, \quad \text{GIoU} = \text{IoU} - \frac{|C \setminus (A \cup B)|}{|C|}}$$

$$\boxed{\text{DIoU} = \text{IoU} - \frac{\|\rho_A - \rho_B\|^2}{d_C^2}, \quad \text{CIoU} = \text{DIoU} - \alpha v}$$

| 변형 | 추가 신호 | 해결한 한계 |
|------|----------|------------|
| **IoU loss** | overlap 비율 | (baseline) |
| **GIoU** | enclosing box 페널티 | disjoint plateau |
| **DIoU** | center distance | A ⊂ B 의 IoU 무차별 |
| **CIoU** | aspect ratio | tall vs wide 무차별 |

## 🤔 생각해볼 문제

### 문제 1 (기초): GIoU 의 범위가 [-1, 1] 임을 보이시오

<details>
<summary>해설</summary>

$\text{IoU} \in [0, 1]$, $|C \setminus (A \cup B)| / |C| \in [0, 1]$, 둘이 동시에 1 이 될 수 없음 (IoU = 1 이면 $A = B \Rightarrow C = A \cup B$, 두 번째 항 = 0).

상한: $\text{GIoU} \leq 1$ ($A = B$ 일 때).
하한: $\text{IoU} = 0, |C \setminus (A \cup B)|/|C| \to 1$ 일 때 $-1$ 에 접근.

</details>

### 문제 2 (심화): DIoU 가 GIoU 의 어떤 케이스를 해결하는지 그림으로 분석

<details>
<summary>해설</summary>

**Case 1**: $A \subset B$. GIoU = IoU (둘 다 0.4 라 하자) — 학습 신호가 단순 IoU 와 같음. DIoU 는 center 차이를 추가로 penalty. $A$ 의 중심을 $B$ 중심으로 옮기는 gradient 명확.

**Case 2**: $A, B$ 인접해서 $|C| \approx |A| + |B|$ — GIoU 가 거의 0. DIoU 도 비슷하지만 center 차이가 작아 추가 차별 미미. 이 경우 두 metric 거의 동등.

**Case 3**: 회전된 박스 (rotated)는 axis-aligned $C$ 의 정의가 부적절 — rotated DIoU 변형 필요.

</details>

### 문제 3 (논문 비평): CIoU 가 정말 필요한가?

CIoU 의 aspect term 이 실험적으로는 작은 개선 (mAP +0.3~0.5) 인데, 추가 hyperparameter (의 미분 정지) 와 numerical 위험이 있다. 더 단순한 SIoU (Gevorgyan 2022) 가 등장했다. SIoU 의 motivating idea 와 trade-off 를 논의하시오.

<details>
<summary>해설</summary>

**SIoU (Scylla-IoU)** 는 angle cost + distance cost + shape cost + IoU cost 의 명시적 분해. CIoU 의 aspect term 이 monotone 보장이 안 되는 case 가 있다는 점을 지적.

장점: angle term 이 회전 시 더 직접적, 수렴 빠름.

단점: 4 개 term 의 weight 가 다시 hyperparameter, 이론적 근거 약함.

YOLOv8 의 default 는 여전히 CIoU. SIoU 는 일부 변형에서만 채택. **결론**: 학습 dataset 분포에 따라 ablation 필요, 단일 정답 없음.

</details>

---

<div align="center">

[◀ 이전](./01-task-formalization.md) | [📚 README](../README.md) | [다음 ▶](./03-map-precise.md)

</div>
