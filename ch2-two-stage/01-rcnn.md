# 01. R-CNN — Region-based CNN (Girshick 2014)

## 🎯 핵심 질문

- 2014 년 이전의 detection (DPM, HOG+SVM) 과 R-CNN 의 본질적 차이는 무엇인가?
- Selective Search 의 region proposal 이 왜 detection 의 출발점이 되었고, 그 algorithmic 한계는?
- 각 region 을 fixed size 로 warp 하는 것이 왜 aspect ratio 왜곡 문제를 일으키는가?
- Multi-stage training (CNN feature → SVM → bbox regressor) 이 왜 본질적으로 sub-optimal 인가?
- Inference time 47s / image 의 정확한 cause 분해는?

## 🔍 왜 R-CNN 이 detection 의 출발점이 되었는가

R-CNN (Girshick 2014) 은 PASCAL VOC mAP 53.7 (당시 SOTA, +30% absolute) 을 기록하며 deep learning 시대의 detection 을 열었다. 그 핵심 통찰은 **"region proposal + CNN feature + classifier"** 의 3-stage pipeline 이며, 이는 이후 Fast/Faster R-CNN 의 모든 설계 결정의 출발점이다. R-CNN 의 각 병목 (selective search, per-region forward, multi-stage training) 이 어떻게 해결되었는지를 추적하면 modern two-stage detector 의 architectural choice 가 명확해진다.

## 📐 수학적 선행 조건

- **CNN feature extraction** (AlexNet, VGG): $f_\theta : \mathbb{R}^{H \times W \times 3} \to \mathbb{R}^d$
- **SVM**: hinge loss, one-vs-rest classification
- **Image warp / interpolation**: bilinear / nearest neighbor
- **Selective Search** (Uijlings 2013): hierarchical grouping by colour/texture/size similarity
- **Bounding box regression**: linear regression on CNN feature

## 📖 직관적 이해

```
R-CNN Pipeline (Girshick 2014):

  ┌─────────────────┐
  │   Input Image   │
  └────────┬────────┘
           │
           ▼
  ┌─────────────────┐
  │ Selective       │   ← 알고리즘 (CNN 아님!)
  │   Search        │     색상/텍스처 grouping
  └────────┬────────┘     ~2000 region/image
           │
   ┌───────┴────────────┐
   │ region 1, 2, ..., 2000
   │ 각각을 227x227 로 warp
   │   (정사각형 강제 → 왜곡)
   ▼
  ┌─────────────────┐
  │  CNN (AlexNet)  │   ← 2000 회 forward!
  │ feature 4096-d  │
  └────────┬────────┘
           │
   ┌───────┼────────┐
   ▼       ▼        ▼
  SVM    SVM     bbox
 (cat)  (dog)   regressor
   │       │        │
   └───────┴────────┘
           │
           ▼
        NMS 적용
        Final detection
```

**비유**: 사진을 2000 조각으로 자른 뒤 각 조각을 따로 학생 (CNN) 에게 보여주고 "고양이?" "개?" 물어보는 방식. 학생이 한 번 보는 데 0.02초여도 2000번이면 40초.

## ✏️ 엄밀한 정의

### 정의 R.1: Selective Search Region Proposal

이미지 $I$ 에 대해, Selective Search 는 색상 · 텍스처 · 크기 · 형태의 hierarchical grouping 으로 약 2000 개의 후보 영역 $\{r_i\}$ 을 출력한다. 각 $r_i$ 는 axis-aligned rectangle.

### 정의 R.2: Warp + Per-Region CNN

$\hat I_i := \text{Warp}(I[r_i], 227 \times 227)$. CNN feature: $\phi_i := f_{\text{CNN}}(\hat I_i) \in \mathbb{R}^{4096}$.

### 정의 R.3: One-vs-Rest SVM Classification

각 class $c$ 에 대해 별도의 binary SVM:
$$\hat y_c(\phi) = \mathbb{1}[\, w_c^\top \phi + b_c > 0 \,]$$

### 정의 R.4: Bounding Box Regressor

각 class $c$ 에 대해 별도 linear regressor:
$$t = (\Delta x, \Delta y, \Delta w, \Delta h) = W_c^\top \phi$$

여기서 $\Delta$ 는 anchor 기준의 정규화된 변환량 (Faster R-CNN 의 prequel).

## 🔬 정리와 증명

### 정리 R.1: R-CNN Inference Time 의 분해

**명제**: R-CNN 의 inference time $T \approx T_{\text{SS}} + N \cdot T_{\text{CNN}}$, 여기서 $N \approx 2000$, $T_{\text{CNN}} \approx 22$ms (AlexNet). PASCAL VOC 평균 $T \approx 47$s.

**증명**: Selective Search 가 image-level 한 번 (~2초). CNN forward 는 region 별로 독립 실행 (Fast R-CNN 의 RoI pooling 도입 전). 따라서 $T_{\text{CNN}} \cdot N \approx 22 \cdot 2000 = 44000$ms = 44s. 이외 SVM/regressor (negligible) + post-processing. 합 약 47s. $\square$

> 💡 **함의**: 병목은 CNN forward 의 redundancy — 같은 receptive field 가 여러 region 에서 반복 계산. Fast R-CNN 의 RoI Pooling (Ch2-02) 이 정확히 이 redundancy 제거.

### 정리 R.2: Warp 의 정보 손실

**명제**: Aspect ratio 가 $1$ 이 아닌 region 을 정사각형 $227 \times 227$ 로 warp 하면 spatial distortion 이 발생하며, CNN feature 의 invariance 가 보장되지 않는다.

**증명 (스케치)**: $r$ 의 원본 dimensions $(w, h)$, $w \neq h$. Warp 의 affine 변환 $A = \text{diag}(227/w, 227/h)$ 이 isotropic 이 아니므로 둥근 객체 (예: 공) 가 타원으로 변형. AlexNet 의 conv kernel 은 isotropic 가정, 따라서 feature 가 distorted geometry 에 sub-optimal. $\square$

> 💡 **개선**: R-CNN 후속 (SPPNet 2014, Fast R-CNN 2015) 은 warp 대신 RoI Pooling 으로 spatial pyramid pooling — aspect ratio 보존 + per-region 가속 동시 해결.

### 정리 R.3: Multi-Stage Training 의 Sub-Optimality

**명제**: R-CNN 의 3-stage training (CNN fine-tune → SVM 학습 → regressor 학습) 은 각 stage 가 독립 최적화되어 end-to-end 의 global optimum 에 도달하지 못한다.

**증명 (정성적)**: CNN feature $\phi$ 는 ImageNet classification 으로 fine-tune, SVM 은 $\phi$ 가 고정된 상태에서 hinge loss 최적화, regressor 또한 별도. CNN 의 gradient 가 SVM/regressor loss 에 의존하지 않음 → joint loss 의 critical point 가 각 stage 의 local optimum 의 product 이지 global 이 아님. $\square$

> 💡 **결과**: Fast R-CNN 의 multi-task loss (Ch2-02 정의) 가 이 한계를 극복.

## 💻 구현 검증

### 실험 1: Selective Search 의 region 분포

```python
import cv2  # opencv-contrib-python 필요
img = cv2.imread('sample.jpg')
ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
ss.setBaseImage(img)
ss.switchToSelectiveSearchFast()
rects = ss.process()  # (N, 4) in (x, y, w, h)
print(f"Total regions: {len(rects)}")  # ~2000
# 분포 분석
import numpy as np
areas = rects[:, 2] * rects[:, 3]
print(f"Area mean={areas.mean():.0f}, median={np.median(areas):.0f}")
```

### 실험 2: Warp 효과 시각화

```python
import torch.nn.functional as F
import torch

def warp_to_square(img_chw, size=227):
    """img_chw: (C, H, W) → (C, size, size)"""
    return F.interpolate(img_chw.unsqueeze(0), size=(size, size),
                         mode='bilinear', align_corners=False)[0]

# 비정사각 region 을 warp 하면 형태 왜곡
import torch
square_img = torch.zeros(3, 100, 200)  # tall = 100, wide = 200
square_img[:, 25:75, 50:150] = 1.0  # 그 안에 원본 정사각형
warped = warp_to_square(square_img)
# warped 를 시각화하면 정사각형이 직사각형으로 보임 (역왜곡)
```

### 실험 3: Per-region CNN 의 redundancy 측정

```python
import torchvision.models as M
import time

backbone = M.alexnet(weights=M.AlexNet_Weights.DEFAULT).features.eval()
batch = torch.randn(2000, 3, 227, 227)

# 2000 회 forward (R-CNN 방식)
t0 = time.time()
with torch.no_grad():
    feats = []
    for i in range(2000):
        feats.append(backbone(batch[i:i+1]))
print(f"R-CNN style 2000 sequential: {time.time()-t0:.1f}s")

# 한 번 batch forward
t0 = time.time()
with torch.no_grad():
    feats = backbone(batch)
print(f"Batched: {time.time()-t0:.1f}s")
# 동일 작업이라도 batch 가 훨씬 빠름 — 그러나 R-CNN 은 region 별 메모리 한계로 어려움
```

### 실험 4: Bounding Box Regression 의 parameterization

```python
def encode_box(gt_box, anchor):
    """anchor 기준 정규화된 (Δx, Δy, Δw, Δh)"""
    ax, ay, aw, ah = anchor
    gx, gy, gw, gh = gt_box
    return torch.tensor([
        (gx - ax) / aw,
        (gy - ay) / ah,
        torch.log(torch.tensor(gw / aw)),
        torch.log(torch.tensor(gh / ah)),
    ])

anchor = (50., 50., 100., 100.)
gt = (60., 55., 120., 90.)
print(encode_box(gt, anchor))
# Faster R-CNN (Ch2-03) 에서 정확히 동일한 parameterization 채택
```

## 🔗 실전 활용

R-CNN 자체는 production 에서 거의 쓰이지 않는다. 그러나 그 contribution 은 후속 모델에 흡수:

- **Selective Search** → Faster R-CNN 의 RPN 으로 대체 (학습 가능 region proposal)
- **Per-region CNN** → Fast R-CNN 의 RoI Pooling 으로 single-pass
- **Multi-stage training** → Fast/Faster R-CNN 의 end-to-end multi-task loss
- **Bounding box regression parameterization** → 모든 modern detector 의 default

## ⚖️ 가정과 한계

| 항목 | 설명 | 주의 |
|------|------|------|
| **Selective Search 외부 의존** | proposal 의 quality 가 detection 의 상한 | 학습 불가능, dataset-specific 비최적 |
| **Per-region forward** | 2000 회 CNN forward → 47s | 같은 receptive field 중복 계산 |
| **Warp 왜곡** | aspect ratio 변형 | 둥근/긴 객체 인식 저하 |
| **Multi-stage training** | local optima | end-to-end 가능성 봉쇄 |
| **Disk-resident features** | SVM 학습 위해 feature 를 disk 에 저장 | 200GB 수준의 storage |

## 📌 핵심 정리

$$\boxed{\text{R-CNN: } \mathcal{R}_{\text{SS}}(I) \xrightarrow{\text{warp}} \{\hat I_i\} \xrightarrow{f_{\text{CNN}}} \{\phi_i\} \xrightarrow{\text{SVM} + \text{Reg}} \hat Y}$$

$$\boxed{T_{\text{R-CNN}} \approx T_{\text{SS}} + N \cdot T_{\text{CNN}}, \quad N = 2000, \quad T \approx 47\text{s}}$$

| 병목 | 해결 (이후 논문) |
|------|------------------|
| Selective Search | RPN (Faster R-CNN, Ch2-03) |
| Per-region CNN | RoI Pooling (Fast R-CNN, Ch2-02) |
| Warp 왜곡 | RoI Pooling / RoI Align (Ch2-05) |
| Multi-stage training | Multi-task loss (Ch2-02) |

## 🤔 생각해볼 문제

### 문제 1 (기초): Selective Search 가 detection mAP 의 상한을 결정하는 이유

R-CNN 의 final mAP 는 Selective Search 가 GT box 와 IoU > 0.5 인 region 을 얼마나 만들어주는가에 의존한다. 이를 **proposal recall** 이라 한다. PASCAL VOC 에서 보통 95% 이상이지만, 5% 의 GT 는 처음부터 후보에 없다. 이 한계가 무엇을 의미하는가?

<details>
<summary>해설</summary>

Proposal recall 의 상한이 detection recall 의 상한이다. SS 가 놓친 GT 는 어떤 classifier 를 써도 detect 불가능. 따라서 R-CNN 의 mAP 는 **classifier 정확도 × proposal recall** 의 결합.

이 5% 의 한계가 RPN (Faster R-CNN) 의 동기 — proposal 도 학습 가능하면 dataset-specific 으로 99%+ 달성. RPN 의 도입으로 PASCAL VOC mAP 가 53.7 → 73.2 (R-CNN → Faster R-CNN, 같은 backbone 가정 시).

</details>

### 문제 2 (심화): R-CNN 의 disk feature cache 의 정확한 동기

R-CNN 은 학습 시 모든 region 의 4096-d feature 를 disk 에 저장 (~200GB). 왜 이런 비효율이 필요했는가?

<details>
<summary>해설</summary>

R-CNN 의 SVM 학습은 sklearn-style 의 batch convex optimization — 모든 데이터를 메모리/디스크에 한 번에 두고 hinge loss 최적화. Random access 가 필요해서 streaming 이 어려움.

CNN forward 가 비싸므로 매 epoch 마다 다시 계산할 수 없음 → disk cache 강제. Fast R-CNN 의 multi-task loss + minibatch SGD 가 이 cache 를 제거 — feature 를 매 step 에 새로 계산해도 RoI Pooling 덕에 single-pass.

</details>

### 문제 3 (논문 비평): R-CNN 이 정말 SOTA 였나?

2014 년에 R-CNN 이 등장하기 직전, OverFeat (Sermanet 2013) 도 sliding window 기반 detection 을 시도했다. R-CNN 의 진정한 contribution 은 region proposal 의 도입 자체인가, 아니면 CNN feature 의 사용인가?

<details>
<summary>해설</summary>

**OverFeat** 은 sliding window 로 dense detection 을 시도 — efficient 하지만 multi-scale handling 어렵고 mAP 낮음 (PASCAL VOC ~24).

**R-CNN** 의 진정한 contribution 분해:
1. **Region proposal**: SS 의 quality 가 sliding window 보다 우월 (selective grouping 이 object-likeness 반영)
2. **Pre-trained CNN feature**: ImageNet classification 으로 학습된 feature 를 transfer learning — 이 자체가 paradigm shift
3. **CNN + region 조합**: 둘 다 단독으로는 약하지만 결합 시 큰 효과

이후 모든 two-stage detector 는 (1) 학습 가능한 RPN 으로, (2) deeper backbone 으로, (3) end-to-end loss 로 진화 — 그러나 R-CNN 의 "region + CNN + classifier" template 은 그대로 유지.

**결론**: R-CNN 은 SOTA mAP 만이 아니라 **detection 의 architectural template** 을 정립한 paper.

</details>

---

<div align="center">

[◀ 이전](../ch1-foundations/04-nms.md) | [📚 README](../README.md) | [다음 ▶](./02-fast-rcnn.md)

</div>
