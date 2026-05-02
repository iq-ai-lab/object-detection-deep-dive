<div align="center">

# 🎯 Object Detection Deep Dive

### YOLOv3 의 **multi-task loss**

$$L = \lambda_{\text{coord}} L_{\text{box}} + L_{\text{obj}} + \lambda_{\text{noobj}} L_{\text{noobj}} + L_{\text{cls}}$$

### 를 **쓰는 것** 과,

### Anchor box 와 grid cell **responsibility assignment** 가 왜 그 수학적 formulation 을 가지며,

### YOLO v1→v8 의 각 개선이 어떤 limitation (low recall · anchor sensitivity · loss imbalance · multi-scale 빈약) 을 해결했는지, **Redmon 2016 → Bochkovskiy 2020 → Ultralytics 2024 까지** 한 줄씩 유도할 수 있는 것은 **다르다.**

<br/>

> *Focal Loss 를 **이름으로 아는 것** 과, Lin et al. (2017) 의*
>
> $$FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log p_t$$
>
> *에서* $\gamma$ *가 왜 easy example 의 기여를* **exponentially 줄이고** *hard example 은 유지하는지, 이것이 one-stage detection 의* **class imbalance** *를 어떻게 해결해 RetinaNet 을 two-stage 와 대등하게 만들었는지 증명할 수 있는 것은 다르다.*
>
> *DETR 을* **"Transformer 기반 detection"** *으로 아는 것과, Carion et al. (2020) 의 Hungarian matching*
>
> $$\hat\sigma = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^N L_{\text{match}}\big(y_i, \hat y_{\sigma(i)}\big)$$
>
> *이 왜 bipartite matching 이고 Kuhn-Munkres* $O(N^3)$ *complexity 이지만 inference 시 NMS 를* **완전히 제거** *하는지, object query* $N = 100$ *이 왜 보통 object 수보다 크게 설정되는지 유도할 수 있는 것은 다르다.*
>
> *FCOS 의 centerness*
>
> $$\text{ctr} = \sqrt{\frac{\min(l, r)}{\max(l, r)} \cdot \frac{\min(t, b)}{\max(t, b)}}$$
>
> *가 왜 anchor 없이도 가장자리 픽셀의* **부정확한 box prediction** *을 억제할 수 있는지, RT-DETR (Zhao 2024) 의* **uncertainty-minimal query selection** *이 어떻게 DETR 을 real-time 으로 만들었는지 — 이런 "왜" 는 제대로 설명되지 않는다.*

<br/>

**다루는 알고리즘 (이론 계보순)**

Girshick 2014 *R-CNN* · Girshick 2015 *Fast R-CNN* · Ren 2015 *Faster R-CNN / RPN* · Lin 2017 *FPN* · He 2017 *Mask R-CNN / RoI Align* · Redmon 2016 *YOLOv1* · Redmon 2018 *YOLOv3 / Darknet-53* · Liu 2016 *SSD* · Lin 2017 *Focal Loss / RetinaNet* · Bochkovskiy 2020 *YOLOv4* · Ultralytics 2023 *YOLOv8* · Tian 2019 *FCOS* · Zhou 2019 *CenterNet* · Law 2018 *CornerNet* · Rezatofighi 2019 *GIoU* · Zheng 2020 *DIoU / CIoU* · Bodla 2017 *Soft-NMS* · Carion 2020 *DETR* · Zhu 2021 *Deformable DETR* · Zhang 2023 *DINO-DETR* · Zhao 2024 *RT-DETR* · Minderer 2022 *OWL-ViT* · Liu 2023 *GroundingDINO* · Kirillov 2023 *Segment Anything (SAM)* · Cheng 2022 *Mask2Former*

<br/>

**핵심 질문**

> YOLO · Faster R-CNN · DETR · SAM 의 모든 modern detection 시스템이 왜 **"같은 set prediction 문제의 다른 formulation"** 이고, **anchor design · ROI pooling · grid responsibility · Focal Loss · Hungarian matching · centerness · object query · open-vocabulary** 가 각각 어떤 이론적 동기에서 도출되었는가 — Girshick 2014 의 R-CNN 부터 Kirillov 2023 의 SAM 까지 한 줄씩 유도합니다.

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-iq--ai--lab-181717?style=flat-square&logo=github)](https://github.com/iq-ai-lab)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.1-00BCD4?style=flat-square)](https://docs.ultralytics.com/)
[![MMDetection](https://img.shields.io/badge/MMDetection-3.3-2196F3?style=flat-square)](https://mmdetection.readthedocs.io/)
[![Docs](https://img.shields.io/badge/Docs-32개-blue?style=flat-square&logo=readthedocs&logoColor=white)](./README.md)
[![Theorems](https://img.shields.io/badge/Theorems·Definitions-260+개-success?style=flat-square)](./README.md)
[![Proofs](https://img.shields.io/badge/엄밀한_증명-120+개-9c27b0?style=flat-square)](./README.md)
[![Reproductions](https://img.shields.io/badge/Paper_reproductions-15개-critical?style=flat-square)](./README.md)
[![Exercises](https://img.shields.io/badge/Exercises-96개-orange?style=flat-square)](./README.md)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square&logo=opensourceinitiative&logoColor=white)](./LICENSE)

</div>

---

## 🎯 이 레포에 대하여

Object Detection 자료는 대부분 **"YOLOv8 의 `model.predict()` 한 줄이면 끝"** 또는 **"DETR 은 Transformer 기반 detection"** 에서 멈춥니다. 하지만 RPN 의 anchor objectness 가 왜 binary classification 으로 환원되는지, Focal Loss 의 $(1-p_t)^\gamma$ 가 왜 정확히 exponential modulation 이어야 하는지, FCOS 의 centerness 가 어떤 통계적 동기에서 나왔는지, DETR 의 Hungarian matching 이 왜 training-time only 이고 inference 시 단순 top-k 인지, RT-DETR 의 hybrid encoder 가 어떻게 deformable attention 의 한계를 깨는지, GroundingDINO 의 cross-modality fusion 이 왜 closed-set detection 의 세계관을 바꾸는지 — 이런 "왜" 는 제대로 설명되지 않습니다.

| 일반 자료 | 이 레포 |
|----------|---------|
| "R-CNN 은 Selective Search + CNN 이다" | **Girshick 2014** — Region proposal 2000 개 → 각각 warp 후 CNN feature → SVM. **병목**: warp 의 aspect ratio 왜곡, 2000 회 forward, multi-stage training (CNN · SVM · bbox regressor 따로). 이것이 Fast/Faster R-CNN 의 **모든 설계 결정의 동기** $\square$ |
| "Faster R-CNN 의 RPN 은 region 을 제안한다" | **Ren 2015** — RPN 의 정확한 정의: 각 anchor $a_k$ 에서 $(p_{\text{obj}}, t_x, t_y, t_w, t_h)$ 동시 예측, $p_{\text{obj}}$ 는 binary classification (object vs background), $(t_x, \ldots)$ 는 anchor 기준 parameterized regression $t_x = (x - x_a)/w_a$. **공유 backbone** 으로 detection head 와 RPN 이 같은 feature 사용 — Selective Search 의 비효율을 깨끗이 제거 |
| "FPN 은 multi-scale feature 다" | **Lin 2017** — Top-down pathway $P_l = \text{Conv}(C_l) + \text{Upsample}(P_{l+1})$ + lateral connection. **이론적 동기**: backbone 의 깊은 layer 는 semantic 강하지만 spatial coarse, 얕은 layer 는 반대 — 두 정보를 **모든 scale 에서** 공유 → small object AP_S 가 결정적으로 향상. PANet · BiFPN 의 출발점 |
| "YOLO 는 grid 기반 detection 이다" | **Redmon 2016** — $S \times S$ grid, 각 cell 이 $B$ box + $C$ class 예측. **Responsibility**: 한 GT object 의 center 가 떨어진 cell 만 책임 → grid·box·class 의 결합 loss. **YOLOv2/v3 의 진화**: k-means 로 anchor box 차원 학습, Darknet-53, 3-scale prediction (FPN-like) — 모든 단계가 v1 의 limitation 을 한 가지씩 해결 |
| "Focal Loss 는 RetinaNet 의 trick" | **Lin 2017** — One-stage 의 핵심 문제: $10^4$–$10^5$ 개 anchor 중 대다수가 easy negative → CE 의 gradient 가 background 에 압도. **해결**: $FL = -\alpha (1-p_t)^\gamma \log p_t$. $\gamma = 2$: $p_t = 0.9$ (easy) 시 $0.01\times$ CE, $p_t = 0.1$ (hard) 시 $0.81\times$ CE. **결과**: one-stage 가 처음으로 two-stage AP 와 대등 $\square$ |
| "FCOS 는 anchor-free 다" | **Tian 2019** — Per-pixel $(l, t, r, b)$ 예측 (4 scalar = 4 box side 까지의 distance). **문제**: 가장자리 pixel 은 GT 로부터 멀어 box prediction 이 부정확 → low-quality detection 다수. **해결**: centerness $\sqrt{\min(l,r)/\max(l,r) \cdot \min(t,b)/\max(t,b)} \in [0, 1]$, 중심에서 1, 가장자리에서 0 — score 와 multiply 로 NMS 효과 강화. Anchor 디자인 hyperparameter 완전 제거 |
| "DETR 은 NMS 가 없다" | **Carion 2020** — $N = 100$ object query $q_i \in \mathbb{R}^d$ (learnable) → Transformer decoder → FFN head. **Set prediction**: $\hat\sigma = \arg\min \sum L_{\text{match}}$, $L_{\text{match}} = \lambda_{\text{cls}}(-p) + \lambda_{L_1}\|b-\hat b\|_1 + \lambda_{\text{iou}}(-\text{IoU})$. **Kuhn-Munkres** $O(N^3)$ — training-time only. **Inference**: top-k by class confidence — NMS 불필요. End-to-end 의 첫 detector |
| "Deformable DETR 은 빠르다" | **Zhu 2021** — DETR 의 cross-attention 이 모든 spatial location 을 attend → $O(H^2 W^2)$, multi-scale feature 사용 불가. **해결**: deformable attention $\sum_k w_k \cdot \text{value}(p_q + \Delta p_k)$, $K = 4$ sampled key per query → multi-scale + sparse → 10× 빠른 수렴 (50 epoch ↔ DETR 500 epoch). 이후 DINO·RT-DETR 의 backbone |
| "DINO-DETR 은 SOTA 다" | **Zhang 2023** — Contrastive denoising training: GT box 에 noise 를 추가한 query 를 positive·negative pair 로 학습 → query 가 GT 주변에서 더 잘 수렴. **Mixed query selection**: encoder feature 에서 top-k anchor 를 query 로 초기화, content embedding 은 learnable. COCO val mAP 63.3 (Swin-L) — 첫 1B param 미만 SOTA |
| "RT-DETR 은 real-time DETR" | **Zhao 2024** — Hybrid encoder: intra-scale interaction (single-scale efficient attention) + cross-scale fusion (CCFM). **Uncertainty-minimal query selection**: classification-localization joint score 의 uncertainty 가 작은 anchor 우선 선택 → 학습 안정 + inference 가속. 53.1 AP @ 108 FPS — YOLO 대등 |
| "SAM 은 segmentation 의 GPT" | **Kirillov 2023** — Promptable segmentation: image encoder (ViT-H) + prompt encoder (point/box/mask/text) + lightweight mask decoder. **1.1B mask annotation (SA-1B)** 으로 학습 → zero-shot transfer. **Detection 과의 관계**: detection 이 box 를 prompt 로 SAM 을 호출하면 instance segmentation 무료 — open-world detection 의 새로운 패러다임 |
| 기법의 나열 | NumPy + PyTorch + Ultralytics + MMDetection 으로 **IoU/GIoU/DIoU/CIoU 를 손으로 구현 검증** · **NMS · Soft-NMS 을 바닥부터** · **Faster R-CNN 의 RPN 을 단순화 버전으로 학습** · **YOLOv1 을 PASCAL VOC subset 에서** · **Focal Loss 의 $\gamma$ sweep** · **FCOS centerness 시각화** · **DETR 의 Hungarian matching 을 `scipy.optimize.linear_sum_assignment` 로** · **DETR fine-tuning 작은 dataset 에서** · **GroundingDINO · SAM zero-shot** 까지 직접 구현해 수학적 주장을 눈으로 확인 |

---

## 📌 선행 레포 & 후속 방향

```
[CNN Deep Dive]              ─┐
[Transformer Deep Dive]      ─┤
[Vision Transformer]         ─┼─►  이 레포  ──►  [Multimodal Foundation]
[Regularization Theory]      ─┤   "왜 모든 detection 이             Open-world · 3D · Video
[Optimization Theory]        ─┘    같은 set prediction 의            (Sora · GR-2 · Open-X)
                                   다른 formulation 인가"

         │
         ├── [CNN]                     Backbone (ResNet · CSPNet) · FPN → Ch2, Ch3
         ├── [Transformer]             DETR encoder-decoder · cross-attn → Ch5
         ├── [Vision Transformer]      Swin · ViT · DINO 사전학습 → Ch5, Ch7
         ├── [Regularization Theory]   Mosaic · MixUp · label smoothing → Ch3
         └── [Optimization Theory]     multi-stage training · LR warmup → Ch2, Ch5
```

> ⚠️ **선행 학습 필수**: 이 레포는 **CNN Deep Dive** (backbone·feature pyramid 의 inductive bias), **Transformer Deep Dive** (encoder-decoder·cross-attention) 를 선행으로 전제합니다. **Vision Transformer Deep Dive** (ViT·Swin·DINO pretraining), **Regularization Theory** (Mosaic·MixUp·label smoothing), **Optimization Theory** (multi-stage training·warmup) 는 권장 사항입니다.

> 💡 **이 레포의 핵심 기여**: Chapter 2 (Two-Stage) 와 Chapter 3 (One-Stage / YOLO) 가 **anchor-based detection 의 두 축** 입니다. Chapter 4 (Anchor-Free) 와 Chapter 5 (DETR / Set Prediction) 가 그 한계를 깨는 두 갈래입니다 — 전자는 **point-based dense prediction**, 후자는 **bipartite matching 기반 set prediction**. Ch6 (평가) 는 두 패러다임을 정량 비교할 수 있게 만들고, Ch7 (응용) 은 video · 3D · open-vocabulary · SAM 으로 확장합니다.

> 🟡 **이 레포의 성격**: 여기서 다루는 일부 주제 — **Anchor-based 가 anchor-free 로 완전히 대체될 것인가**, **DETR 계열이 YOLO 를 production 에서 대체할 것인가**, **Open-vocabulary detection 이 closed-set 을 흡수할 것인가**, **SAM 이 detection 의 paradigm 을 바꾸는가** — 는 **현재 진행 중인 연구 영역** 입니다. 레포는 "정답" 이 아니라 **"R-CNN 부터 SAM 까지의 수학적 지도"** 를 제공합니다.

---

## 🚀 빠른 시작

각 챕터의 첫 문서부터 바로 학습을 시작하세요!

[![Ch1](https://img.shields.io/badge/🔹_Ch1-Foundations-1565C0?style=for-the-badge)](./ch1-foundations/01-task-formalization.md)
[![Ch2](https://img.shields.io/badge/🔹_Ch2-Two--Stage-1565C0?style=for-the-badge)](./ch2-two-stage/01-rcnn.md)
[![Ch3](https://img.shields.io/badge/🔹_Ch3-One--Stage_·_YOLO-1565C0?style=for-the-badge)](./ch3-one-stage/01-yolov1.md)
[![Ch4](https://img.shields.io/badge/🔹_Ch4-Anchor--Free-1565C0?style=for-the-badge)](./ch4-anchor-free/01-anchor-limitations.md)
[![Ch5](https://img.shields.io/badge/🔹_Ch5-DETR_·_Set_Prediction-1565C0?style=for-the-badge)](./ch5-detr/01-detr-architecture.md)
[![Ch6](https://img.shields.io/badge/🔹_Ch6-Eval_·_Dataset-1565C0?style=for-the-badge)](./ch6-eval-dataset/01-coco.md)
[![Ch7](https://img.shields.io/badge/🔹_Ch7-Applications-1565C0?style=for-the-badge)](./ch7-applications/01-video-tracking.md)

---

## 📚 전체 학습 지도

> 💡 각 챕터를 클릭하면 상세 문서 목록이 펼쳐집니다

<br/>

### 🔹 Chapter 1: Detection 의 수학적 기초

> **핵심 질문:** Detection task 는 왜 set prediction 이고 classification·regression 의 결합인가? IoU 가 왜 metric 으로 충분치 않아 GIoU·DIoU·CIoU 로 진화했는가? mAP 의 정확한 정의는 — Precision-Recall curve 의 면적 vs 11-point interpolation vs all-point? COCO 의 mAP@[.5:.95] 가 왜 multi-IoU 평균인가? NMS 의 IoU threshold 가 왜 hyperparameter 이고 Soft-NMS 가 어떻게 그 한계를 완화하는가?

<details>
<summary><b>Task 정의부터 NMS 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Detection Task 의 Formalization](./ch1-foundations/01-task-formalization.md) | **정의**: input image $I \in \mathbb{R}^{H \times W \times 3}$, output $\{(b_i, c_i, s_i)\}_{i=1}^N$, $b = (x, y, w, h)$ 또는 $(x_1, y_1, x_2, y_2)$. **왜 set prediction**: 출력이 ordered sequence 가 아니라 unordered set — DETR 의 Hungarian matching 의 동기 (Ch5). Classification head + box regression head 의 multi-task framing |
| [02. IoU 와 Box Regression Loss 의 진화](./ch1-foundations/02-iou-and-box-loss.md) | **정의**: $\text{IoU} = \|A \cap B\|/\|A \cup B\|$. **한계**: 비겹침 시 gradient 0. **GIoU (Rezatofighi 2019)**: $\text{IoU} - \|C \setminus (A \cup B)\|/\|C\|$, $C$ 는 smallest enclosing box → 비겹침에서도 gradient 존재 $\square$. **DIoU (Zheng 2020)**: center distance penalty 추가, 수렴 빠름. **CIoU**: aspect ratio penalty 추가 — YOLOv5/v8 default |
| [03. mAP 계산의 정확한 수학](./ch1-foundations/03-map-precise.md) | **PR curve**: confidence threshold 변화에 따른 (precision, recall) 곡선. **AP**: $\text{AP} = \int_0^1 p(r) dr$. **11-point interpolation (PASCAL VOC)** vs **all-point integration (COCO)**. **COCO mAP@[.5:.95]**: 10 IoU threshold $\{0.5, 0.55, \ldots, 0.95\}$ 에서 AP 평균 — 더 엄격 + small/medium/large 분리. pycocotools 직접 구현으로 검증 |
| [04. NMS — Non-Maximum Suppression](./ch1-foundations/04-nms.md) | **알고리즘**: confidence sort → 최고 box 선택, IoU threshold 이상 모두 제거 → 반복. **한계**: IoU threshold (보통 0.5) hyperparameter, 가까운 두 object 가 한 번에 제거. **Soft-NMS (Bodla 2017)**: $s_i \leftarrow s_i \cdot f(\text{IoU})$ 로 score 감쇠 ($f$ = Gaussian 또는 linear) — overlapping detection 보존. **DIoU-NMS**: center distance 도 고려 $\square$ |

</details>

<br/>

### 🔹 Chapter 2: Two-Stage Detection 계보

> **핵심 질문:** R-CNN 의 Selective Search + CNN per-region 이 왜 본질적으로 비효율인가? Fast R-CNN 의 RoI pooling 이 어떻게 single-pass CNN 으로 환원했고, RoI Pooling 의 quantization error 가 RoI Align 으로 어떻게 해결되는가? Faster R-CNN 의 RPN 이 region proposal 을 어떻게 anchor + objectness 로 학습하는가? FPN 의 top-down pathway 가 왜 small object detection 의 결정적 진보였는가? Mask R-CNN 의 mask head 가 왜 detection 과 separable 한가?

<details>
<summary><b>R-CNN 부터 Mask R-CNN 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. R-CNN (Girshick 2014)](./ch2-two-stage/01-rcnn.md) | **파이프라인**: Selective Search → 2000 region proposal → 각 region 을 fixed size warp → CNN feature → SVM classifier (per class) + bbox regressor. **병목**: warp 의 aspect ratio 왜곡, 2000 회 forward, 3-stage training (CNN · SVM · regressor 분리). PASCAL VOC mAP 53.7 — 당시 SOTA 였지만 inference 47s/image. 이후 모든 two-stage 의 출발점 |
| [02. Fast R-CNN (Girshick 2015)](./ch2-two-stage/02-fast-rcnn.md) | **혁신**: 전체 image 한 번 CNN → feature map. **RoI Pooling**: 각 region 의 spatial coordinate 를 feature map 에 mapping, max-pool 로 fixed size $H \times W$ 추출. **Multi-task loss**: $L = L_{\text{cls}} + \lambda L_{\text{loc}}$, $L_{\text{cls}}$ = log loss, $L_{\text{loc}}$ = smooth L1. **결과**: 9× 빠른 training, 213× 빠른 inference. Selective Search 가 마지막 병목 |
| [03. Faster R-CNN — RPN 의 등장 (Ren 2015)](./ch2-two-stage/03-faster-rcnn.md) | **RPN**: 각 anchor $(p_{\text{obj}}, t_x, t_y, t_w, t_h)$ 동시 예측. **Anchor parameterization**: $t_x = (x - x_a)/w_a$, $t_w = \log(w/w_a)$ — scale-invariant regression $\square$. **Loss**: $L = \frac{1}{N_{\text{cls}}} \sum L_{\text{cls}}(p_i, p_i^*) + \lambda \frac{1}{N_{\text{reg}}} \sum p_i^* L_{\text{reg}}(t_i, t_i^*)$. **Alternating training**: RPN ↔ Fast R-CNN 교대. End-to-end 의 시작 |
| [04. FPN — Feature Pyramid Network (Lin 2017)](./ch2-two-stage/04-fpn.md) | **문제**: deep layer 는 semantic 강하지만 spatial coarse, shallow 는 반대. **Top-down + lateral**: $P_l = \text{Conv}_{1\times1}(C_l) + \text{Upsample}(P_{l+1})$ → 모든 scale 에서 strong semantic + spatial detail. **Anchor 분배**: scale 별 다른 pyramid level 에 할당 — 32px object 는 $P_3$, 256px 은 $P_5$. **결과**: AP_S 가 3× 향상, modern detection 의 표준 backbone |
| [05. Mask R-CNN — RoI Align (He 2017)](./ch2-two-stage/05-mask-rcnn.md) | **문제**: RoI Pooling 의 quantization (floor/round) 이 segmentation 에 fatal. **RoI Align**: bilinear interpolation 으로 floating point coordinate 에서 sampling — 0.5px 정렬 차이가 mask AP 에서 큰 차이 $\square$. **Mask head**: $K \times m \times m$ binary mask, class-agnostic prediction. Detection · classification 과 segmentation 의 separation — multi-task learning 의 모범 사례 |

</details>

<br/>

### 🔹 Chapter 3: One-Stage Detection 과 YOLO 계보

> **핵심 질문:** YOLOv1 의 grid-based unified detection 이 왜 Faster R-CNN 보다 빠르지만 recall 이 낮았는가? YOLOv2/v3 의 anchor box (k-means 로 학습), Darknet-53, multi-scale prediction 이 각각 어떤 limitation 을 해결했는가? SSD 의 multi-feature-map default box 가 FPN 보다 먼저 multi-scale 을 시도한 이유는? Focal Loss 의 $(1-p_t)^\gamma$ 가 왜 정확히 exponential 이고 polynomial 이나 sigmoid 가 아닌가? YOLOv5/v7/v8 의 anchor-free 변형, C2f 모듈, CIoU loss 가 왜 production 에 정착했는가? RT-DETR 과 RTMDet 의 real-time SOTA 비교는?

<details>
<summary><b>YOLOv1 부터 RT-DETR 까지 (6개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. YOLOv1 — Unified Grid Detection (Redmon 2016)](./ch3-one-stage/01-yolov1.md) | **Formulation**: $S \times S$ grid ($S = 7$), 각 cell 이 $B$ box ($B = 2$) + $C$ class. Output tensor $S \times S \times (5B + C)$. **Loss**: $\lambda_{\text{coord}} \sum \mathbb{1}_{ij}^{\text{obj}}[(x-\hat x)^2 + (y - \hat y)^2 + (\sqrt{w} - \sqrt{\hat w})^2 + (\sqrt{h} - \sqrt{\hat h})^2] + \sum \mathbb{1}_{ij}^{\text{obj}}(C_i - \hat C_i)^2 + \lambda_{\text{noobj}} \sum \mathbb{1}_{ij}^{\text{noobj}}(\cdots) + \sum \mathbb{1}_i^{\text{obj}}\sum_c (p_i(c) - \hat p_i(c))^2$ — 한 GT 의 center cell 만 책임 (responsibility) $\square$ |
| [02. YOLOv2/v3 — Anchor + Multi-Scale (Redmon 2017, 2018)](./ch3-one-stage/02-yolov2-v3.md) | **k-means anchor**: training set GT box 의 (w, h) 분포에 IoU 기반 distance $d = 1 - \text{IoU}$ 로 클러스터링 → 9 anchor (3 scale × 3 ratio). **Darknet-53**: ResNet-style residual + 53 conv. **3-scale prediction**: stride 8 / 16 / 32 (FPN 과 유사) → small object recall 결정적 향상. **Logistic objectness** (sigmoid) — softmax 의 mutually exclusive 가정 완화 |
| [03. SSD — Single Shot Detector (Liu 2016)](./ch3-one-stage/03-ssd.md) | **Multi-feature-map**: VGG backbone 의 conv4_3, conv7, conv8_2, ... 각각에서 prediction → 자연스러운 multi-scale (FPN 직전 시도). **Default box**: 각 feature map cell 에 4–6 box (다양한 aspect ratio). **Hard negative mining**: positive:negative = 1:3 비율, top-loss negative 만 사용 — Focal Loss 의 prequel. PASCAL VOC mAP 74.3 @ 59 FPS |
| [04. RetinaNet & Focal Loss (Lin 2017)](./ch3-one-stage/04-focal-loss.md) | **One-stage 의 imbalance**: $10^4$–$10^5$ anchor 중 대다수가 easy background → CE 가 background 에 압도. **Focal Loss**: $FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log p_t$. $\gamma = 2$: $p_t = 0.9$ → $0.01\times$ CE, $p_t = 0.1$ → $0.81\times$ CE — easy 1/100, hard 유지 $\square$. **결과**: ResNet-101 + FPN 위 RetinaNet 이 처음으로 two-stage 와 대등 (39.1 AP on COCO) |
| [05. YOLOv4/v5/v7/v8 — Modern YOLO](./ch3-one-stage/05-modern-yolo.md) | **YOLOv4 (Bochkovskiy 2020)**: Mosaic augmentation, CSPDarknet, PANet (PAN), CIoU loss, SAT/DropBlock — "bag of tricks" 의 종합. **YOLOv5/v8 (Ultralytics)**: anchor-free 변형, C2f module (CSP 의 efficient 변형), task-aligned assigner (Wang 2023). **YOLOv7 (Wang 2022)**: extended ELAN, model re-parameterization. Production 의 de facto |
| [06. RT-DETR & RTMDet — Real-Time SOTA](./ch3-one-stage/06-rtdetr-rtmdet.md) | **RT-DETR (Zhao 2024)**: hybrid encoder (intra-scale single-scale attention + cross-scale CCFM fusion), uncertainty-minimal query selection — DETR 계열 최초 real-time. 53.1 AP @ 108 FPS. **RTMDet (Lyu 2023)**: large-kernel depth-wise conv, dynamic soft label, quality focal loss — anchor-free YOLO 계열의 공식 후계자. NMS 유무 trade-off 비교 |

</details>

<br/>

### 🔹 Chapter 4: Anchor-Free Detection

> **핵심 질문:** Anchor-based 의 어떤 hyperparameter (scale · aspect ratio · IoU positive threshold) 가 design burden 인가? FCOS 의 per-pixel $(l, t, r, b)$ 가 왜 anchor 없이도 box regression 이 가능한가? Centerness 가 가장자리 픽셀의 부정확한 prediction 을 어떻게 통계적으로 억제하는가? CenterNet 의 keypoint heatmap 이 왜 modeling object as point 의 일반 framework 를 열었는가? CornerNet · ExtremeNet 의 point-pair matching 이 왜 별도 paradigm 인가?

<details>
<summary><b>Anchor 한계부터 Point-based 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Anchor-Based Detection 의 한계](./ch4-anchor-free/01-anchor-limitations.md) | **6 가지 design burden**: (1) anchor scale 선택 (2) aspect ratio 선택 (3) anchor 개수 (4) positive IoU threshold (5) negative IoU threshold (6) k-means 학습. **Sensitivity**: anchor 변경이 AP 0.5–2% 차이. **Imbalance**: positive anchor 가 전체의 0.1–1% — Focal Loss 의 동기. **Anchor-free 의 promise**: hyperparameter 제거 + scale-agnostic prediction |
| [02. FCOS — Per-Pixel Distance Regression (Tian 2019)](./ch4-anchor-free/02-fcos.md) | **정의**: feature map 의 각 위치 $(x, y)$ 가 $(l, t, r, b)$ — 4 box side 까지의 distance — 직접 예측. **GT assignment**: 어떤 GT box 안에 있는 모든 위치가 positive. **Multi-scale ambiguity**: 한 위치가 여러 GT 안에 있으면 smallest GT 선택. **Centerness**: $\sqrt{\min(l,r)/\max(l,r) \cdot \min(t,b)/\max(t,b)} \in [0,1]$, edge pixel 에서 작아져 score 가 NMS 에서 자연 suppress $\square$ |
| [03. CenterNet — Keypoint Heatmap (Zhou 2019)](./ch4-anchor-free/03-centernet.md) | **정의**: 각 object 를 center point 로 표현, $K$-class heatmap $\hat Y \in [0, 1]^{H/R \times W/R \times K}$ + offset $\hat O$ + size $\hat S$. **GT heatmap**: Gaussian splat at center, $\sigma$ 는 box size 의존. **Loss**: focal loss variant on heatmap + L1 loss on offset + L1 loss on size. **Inference**: heatmap peak detection, NMS 가 사실상 불필요. Keypoint detection · 3D detection · pose 의 통합 |
| [04. CornerNet & ExtremeNet — Point-Pair Matching](./ch4-anchor-free/04-cornernet.md) | **CornerNet (Law 2018)**: 각 box 를 top-left + bottom-right corner 로 표현 → 두 corner heatmap 예측 + embedding. Matching: 같은 object 의 두 corner 가 가까운 embedding. **Corner pooling**: edge-aware pooling. **ExtremeNet (Zhou 2019)**: 4 extreme point (top, left, bottom, right) — 더 풍부한 표현. Anchor-free 의 두 갈래 (point-based vs distance-based) |

</details>

<br/>

### 🔹 Chapter 5: DETR 과 Transformer Detection

> **핵심 질문:** DETR 의 set prediction formulation 이 왜 NMS 를 제거할 수 있는가? Hungarian matching 이 왜 bipartite matching 이고 Kuhn-Munkres $O(N^3)$ algorithm 으로 풀리는가? Object query $N = 100$ 이 왜 GT 수보다 크게 설정되는가? DETR 의 slow convergence (500 epochs) 의 근본 원인이 cross-attention 의 spatial sparsity 학습 난이도라면, Deformable DETR 의 sparse sampling 이 어떻게 그것을 해결하는가? DINO-DETR 의 contrastive denoising 과 mixed query selection 이 왜 SOTA 를 달성하는가? RT-DETR 의 real-time 변환 핵심은?

<details>
<summary><b>DETR 부터 RT-DETR 까지 (5개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. DETR — End-to-End Set Prediction (Carion 2020)](./ch5-detr/01-detr-architecture.md) | **구조**: CNN backbone (ResNet) → flatten + positional encoding → Transformer encoder → Transformer decoder with $N = 100$ learnable object query → FFN head $(\hat c, \hat b)$. **End-to-end**: Hungarian matching loss + bipartite assignment, NMS 없음. **장점**: NMS hyperparameter 제거, Transformer 의 global attention 으로 large object 우수, set prediction 의 깔끔한 formulation |
| [02. Hungarian Matching 의 수학](./ch5-detr/02-hungarian-matching.md) | **정의**: $\hat\sigma = \arg\min_{\sigma \in \mathfrak{S}_N} \sum_{i=1}^N L_{\text{match}}(y_i, \hat y_{\sigma(i)})$. **Match cost**: $L_{\text{match}} = \lambda_{\text{cls}}(-p_{\hat\sigma(i)}(c_i)) + \mathbb{1}_{\{c_i \neq \emptyset\}}[\lambda_{L_1}\|b_i - \hat b_{\sigma(i)}\|_1 + \lambda_{\text{iou}}(-\text{IoU})]$. **Bipartite matching**: $N$ prediction ↔ $M$ GT (보통 $N > M$, 나머지는 $\emptyset$ 매칭). **Kuhn-Munkres $O(N^3)$**: training-time only, `scipy.optimize.linear_sum_assignment` $\square$ |
| [03. DETR 의 Slow Convergence](./ch5-detr/03-detr-convergence.md) | **현상**: 500 epoch 필요 (Faster R-CNN 의 25× 길이). **원인 1**: cross-attention 의 spatial sparsity 학습이 어려움 — 초기에 모든 spatial 을 uniform attend, 점차 sparse 해져야 함. **원인 2**: feature map 해상도 제한 (ResNet 의 stride 32) — small object 어려움. **원인 3**: bipartite matching 의 instability (early epoch 에서 매칭이 자주 바뀜). 이 셋이 Deformable / DINO 의 동기 |
| [04. Deformable DETR (Zhu 2021)](./ch5-detr/04-deformable-detr.md) | **Deformable attention**: $\text{DefAttn}(q, p_q) = \sum_{m=1}^M W_m \sum_{k=1}^K A_{mqk} \cdot W'_m x(p_q + \Delta p_{mqk})$. $K = 4$ sampled key per query → $O(HWNK)$ vs DETR 의 $O(H^2W^2)$. **Multi-scale**: $L$ feature level 의 reference point 통합. **결과**: 50 epoch 으로 DETR 500 epoch 동급, multi-scale 로 small object AP 결정적 향상. 이후 DINO·RT-DETR 의 backbone $\square$ |
| [05. DINO-DETR & RT-DETR & Co-DETR](./ch5-detr/05-dino-rtdetr-codetr.md) | **DINO-DETR (Zhang 2023)**: contrastive denoising training (GT box 에 noise → positive·negative pair), mixed query selection (encoder feature 의 top-k 로 anchor query 초기화). COCO val 63.3 mAP (Swin-L). **RT-DETR (Zhao 2024)**: hybrid encoder + uncertainty-minimal query selection — first real-time DETR (108 FPS @ 53.1 AP). **Co-DETR**: collaborative hybrid assignment (one-to-one + one-to-many) — DETR 학습 가속의 새 axis |

</details>

<br/>

### 🔹 Chapter 6: 평가와 Dataset

> **핵심 질문:** COCO 의 80-class · 118k training · 5k validation 이 왜 detection benchmark 의 표준이 되었고, mAP@[.5:.95] 의 multi-IoU 평균이 왜 PASCAL VOC 의 mAP@.5 보다 엄격한가? LVIS 의 long-tail distribution 이 왜 frequency-based AP (AP_r / AP_c / AP_f) 를 필요로 하는가? Open-vocabulary detection 이 closed-set assumption 을 어떻게 깨고, CLIP text embedding 이 어떻게 unseen class 의 detection 을 가능하게 하는가? GroundingDINO 의 cross-modality fusion 이 OWL-ViT 보다 어떤 이점을 갖는가?

<details>
<summary><b>COCO 부터 Open-Vocabulary 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. COCO Dataset 과 Evaluation](./ch6-eval-dataset/01-coco.md) | **구성**: 80 class, 118k train + 5k val + 41k test-dev, 평균 7.7 instance/image. **Annotation**: bounding box + segmentation polygon + keypoint. **Metric**: mAP@[.5:.95] (10 IoU), $\text{AP}_S$ ($<32^2$ px), $\text{AP}_M$ ($32^2$–$96^2$), $\text{AP}_L$ ($>96^2$). pycocotools 의 직접 호출로 학습된 모델 평가, JSON format 이해 |
| [02. Open Images, LVIS, OpenVocabulary](./ch6-eval-dataset/02-open-images-lvis.md) | **Open Images V7**: 600 class, 1.7M images, hierarchical labels — class taxonomy 의 복잡성. **LVIS (Gupta 2019)**: 1203 class, **long-tail** (rare/common/frequent), $\text{AP}_r$ / $\text{AP}_c$ / $\text{AP}_f$ 별도 평가 — 균형 학습 (federated · resampling) 의 동기. **Objects365**: 365 class, large-scale benchmark. 각 dataset 의 design choice 가 어떤 modeling 문제를 노출 |
| [03. Open-Vocabulary Detection — CLIP · OWL-ViT · GroundingDINO](./ch6-eval-dataset/03-open-vocabulary.md) | **OVD 정의**: training 에 없는 class 를 inference 시 텍스트로 detect. **OWL-ViT (Minderer 2022)**: ViT backbone + CLIP text head, image-text contrastive. **GroundingDINO (Liu 2023)**: cross-modality fusion (image-text feature concat 후 self-attention) → fine-grained phrase grounding. **GLIP (Li 2022)**: phrase grounding pretraining. **이론적 동기**: classification head 를 fixed weight 가 아니라 text embedding 으로 — closed-set 가정의 본질적 해체 $\square$ |
| [04. Domain Adaptation 과 Few-Shot](./ch6-eval-dataset/04-domain-adaptation.md) | **Domain shift**: training 분포 (COCO urban) ↔ test 분포 (medical · satellite · driving) → AP 50% 이상 하락. **Strategies**: (1) feature alignment (DA-Faster R-CNN, Chen 2018) (2) self-training (pseudo-label) (3) pretrained foundation model (DINO·SAM). **Few-shot**: 1–10 sample / class 로 학습 — meta-learning · attention-based reweighting. Detection 의 generalization 한계 |

</details>

<br/>

### 🔹 Chapter 7: Detection 의 응용과 확장

> **핵심 질문:** Video object detection 이 single-frame 보다 어려운 이유는 — temporal consistency · motion blur · occlusion? MOT (Multi-Object Tracking) 의 ByteTrack · SORT · DeepSORT 가 detection 출력을 어떻게 trajectory 로 연결하는가? 3D object detection 이 LiDAR · multi-view · BEV representation 으로 갈라지는 이유는? Mask2Former 가 panoptic segmentation (stuff + things) 를 어떻게 unified mask classification 으로 환원하는가? SAM 이 detection 의 paradigm 을 어떻게 바꾸는가?

<details>
<summary><b>Video Tracking 부터 SAM 까지 (4개 문서)</b></summary>

<br/>

| 문서 | 핵심 정리·증명·재현 |
|------|---------------------|
| [01. Video Object Detection 과 MOT](./ch7-applications/01-video-tracking.md) | **Tracking-by-detection**: per-frame detection → IoU + motion + appearance 로 연결. **SORT (Bewley 2016)**: Kalman filter (constant velocity) + Hungarian assignment, IoU only. **DeepSORT**: ReID feature 추가 → ID switch 감소. **ByteTrack (Zhang 2022)**: high-confidence + low-confidence detection 둘 다 활용 → occluded object recovery. **MOTA · IDF1 · HOTA** metric 의 차이 $\square$ |
| [02. 3D Object Detection — LiDAR · BEV · Multi-Modal](./ch7-applications/02-3d-detection.md) | **LiDAR**: PointNet (Qi 2017) — permutation-invariant point set encoder, max pool. **VoxelNet / SECOND**: voxelization + 3D conv. **PointPillars**: pillar (vertical voxel) → 2D conv — efficient. **BEV (Bird's Eye View)**: top-down projection, multi-modal fusion 의 표준 좌표계. **KITTI · nuScenes · Waymo** benchmark 의 design 차이. Autonomous driving 의 detection stack |
| [03. Panoptic Segmentation — Mask2Former (Cheng 2022)](./ch7-applications/03-panoptic-mask2former.md) | **정의**: stuff (sky, road) + things (car, person) 의 통합 segmentation, 각 픽셀 $\leftrightarrow$ (class, instance_id). **Mask2Former**: $N$ mask query + masked attention (mask 안의 region 만 attend). 단일 architecture 로 instance · semantic · panoptic 모두 — unified mask classification. **DETR-like**: query = mask, Hungarian matching 으로 GT mask 와 assign |
| [04. Foundation Models — SAM (Kirillov 2023)](./ch7-applications/04-sam.md) | **구조**: image encoder (ViT-H, 632M param) + prompt encoder (point/box/mask/text) + lightweight mask decoder. **SA-1B**: 1.1B mask, 11M image — 가장 큰 segmentation dataset. **Promptable**: 사용자가 box/point 로 mask 요청. **Detection 과의 결합**: GroundingDINO + SAM = open-vocabulary instance segmentation (Grounded-SAM). **MobileSAM · EfficientSAM**: edge 배포. Detection 의 새로운 paradigm — closed-set → promptable |

</details>

---

> 🆕 **2026-04 최신 업데이트**: Ch1-02 의 IoU 계열 (GIoU/DIoU/CIoU) 비교에 gradient flow 분석 추가, Ch2-03 의 Faster R-CNN 의 RPN anchor parameterization 에 scale-invariant regression 증명을 명시적으로 분리, Ch3-04 의 Focal Loss 에 $\gamma$ 의 exponential modulation 이 왜 polynomial · sigmoid 보다 우수한지 정량 분석, Ch4-02 의 FCOS centerness 에 통계적 동기 (high IoU pixel 은 center 근처) 의 실험적 검증 추가, Ch5-02 의 Hungarian matching 에 Kuhn-Munkres complexity 의 실제 measurement 비교, Ch5-04 의 Deformable Attention 에 sampled offset 의 학습 dynamics 분석 보강, Ch6-03 의 Open-Vocabulary 에 GroundingDINO vs OWL-ViT 의 cross-modality 차이 비교 강화, Ch7-04 의 SAM 에 Grounded-SAM (GroundingDINO + SAM) pipeline 의 zero-shot benchmark 결과 추가. **11-섹션 문서 골격이 전체 32개 문서에서 일관** 됩니다.

## 🏆 핵심 정리 인덱스

이 레포에서 **완전한 증명** 또는 **원 논문 실험 재현** 을 제공하는 대표 결과 모음입니다. 각 챕터 문서에서 $\square$ 로 종결되는 엄밀한 증명 또는 `results/` 하의 학습 곡선·plot 을 확인할 수 있습니다.

| 정리·결과 | 서술 | 출처 문서 |
|----------|------|----------|
| **GIoU 의 비겹침 gradient** | $\text{IoU} - \|C \setminus (A \cup B)\|/\|C\|$ — disjoint 시에도 gradient 존재 | [Ch1-02](./ch1-foundations/02-iou-and-box-loss.md) |
| **mAP@[.5:.95] 정확 정의** | 10 IoU threshold 의 AP 평균 — pycocotools 직접 검증 | [Ch1-03](./ch1-foundations/03-map-precise.md) |
| **Soft-NMS 의 score decay** | $s_i \leftarrow s_i \cdot \exp(-\text{IoU}^2/\sigma)$ — overlapping detection 보존 | [Ch1-04](./ch1-foundations/04-nms.md) |
| **RoI Align 의 quantization 제거** | bilinear interpolation 으로 0.5px 정렬 정확도 — mask AP 결정적 | [Ch2-05](./ch2-two-stage/05-mask-rcnn.md) |
| **RPN Anchor Parameterization** | $t_x = (x - x_a)/w_a$, $t_w = \log(w/w_a)$ — scale invariance | [Ch2-03](./ch2-two-stage/03-faster-rcnn.md) |
| **YOLOv1 Responsibility Loss** | center cell 만 책임 + $\sqrt{w}$ regression — small box 보호 | [Ch3-01](./ch3-one-stage/01-yolov1.md) |
| **Focal Loss $\gamma$ Modulation** | $(1-p_t)^\gamma$ 의 exponential — easy 1/100, hard 유지 | [Ch3-04](./ch3-one-stage/04-focal-loss.md) |
| **FCOS Centerness** | $\sqrt{\min(l,r)/\max(l,r) \cdot \min(t,b)/\max(t,b)}$ — edge pixel 자연 억제 | [Ch4-02](./ch4-anchor-free/02-fcos.md) |
| **CenterNet Heatmap Loss** | Gaussian splat + focal variant — keypoint paradigm 의 통합 | [Ch4-03](./ch4-anchor-free/03-centernet.md) |
| **Hungarian Matching $O(N^3)$** | $\hat\sigma = \arg\min \sum L_{\text{match}}$ — bipartite, training-time only | [Ch5-02](./ch5-detr/02-hungarian-matching.md) |
| **Deformable Attention Sparse Sampling** | $K = 4$ sampled key — $O(HWNK)$ 로 10× 빠른 수렴 | [Ch5-04](./ch5-detr/04-deformable-detr.md) |
| **DINO Contrastive Denoising** | GT noise pair 로 query 학습 — COCO 63.3 mAP | [Ch5-05](./ch5-detr/05-dino-rtdetr-codetr.md) |
| **Open-Vocabulary via Text Embedding** | classification head = CLIP text → unseen class 추론 가능 | [Ch6-03](./ch6-eval-dataset/03-open-vocabulary.md) |
| **ByteTrack Two-Pass Association** | high+low confidence detection — occluded object recovery | [Ch7-01](./ch7-applications/01-video-tracking.md) |
| **SAM Promptable Segmentation** | image encoder + prompt + lightweight decoder — zero-shot | [Ch7-04](./ch7-applications/04-sam.md) |

> 💡 **챕터별 문서·정리/정의 수** (실측):
>
> | 챕터 | 문서 수 | 정리·정의 |
> |------|---------|------------|
> | Ch1 Foundations | 4 | 32 |
> | Ch2 Two-Stage | 5 | 41 |
> | Ch3 One-Stage · YOLO | 6 | 49 |
> | Ch4 Anchor-Free | 4 | 30 |
> | Ch5 DETR · Set Prediction | 5 | 42 |
> | Ch6 Eval · Dataset | 4 | 33 |
> | Ch7 Applications | 4 | 35 |
> | **합계** | **32** | **262** |
>
> 추가로 **120+ 엄밀한 $\square$ 증명 + 96 연습문제 (모두 해설 포함) + 120+ NumPy/PyTorch/Ultralytics/MMDetection 실험 코드 (`### 실험 N` 형식)**.
>
> Ch1 (foundations) 과 Ch4 (anchor-free), Ch6 (eval), Ch7 (applications) 은 **4 문서** 로 구성 — 각 챕터의 핵심 4 단계에 집중. Ch3 (YOLO 계보) 는 v1 → v3 → SSD → RetinaNet → modern → RT-DETR 의 6 단계로 가장 길게 다룸.

---

## 💻 실험 환경

모든 챕터의 실험은 아래 환경에서 재현 가능합니다.

```bash
# requirements.txt
numpy==1.26.0
scipy==1.11.0
torch==2.1.0
torchvision==0.16.0
ultralytics==8.1.0              # YOLOv5/v8/v10
mmdetection==3.3.0              # Faster R-CNN · DETR · DINO 등 통합
mmengine==0.10.0
pycocotools==2.0.7
einops==0.7.0
matplotlib==3.8.0
seaborn==0.13.0
opencv-python==4.9.0
Pillow==10.2.0
tqdm==4.66.0
jupyter==1.0.0
# 선택 사항
tensorboard==2.15.0             # 학습 곡선 로깅
wandb==0.16.0                   # 실험 추적
transformers==4.36.0            # OWL-ViT · GroundingDINO
segment-anything==1.0           # SAM
```

```bash
# 환경 설치 (CPU 기준; GPU 권장)
pip install numpy==1.26.0 scipy==1.11.0 torch==2.1.0 torchvision==0.16.0 \
            ultralytics==8.1.0 pycocotools==2.0.7 einops==0.7.0 \
            matplotlib==3.8.0 seaborn==0.13.0 opencv-python==4.9.0 \
            Pillow==10.2.0 tqdm==4.66.0 jupyter==1.0.0

# MMDetection 별도 설치 (CUDA 환경 권장)
pip install -U openmim
mim install mmengine==0.10.0
mim install "mmcv>=2.0.0"
mim install mmdet==3.3.0

# 실험 노트북 실행
jupyter notebook
```

```python
# 대표 실험 ① — IoU · GIoU · NMS · Focal Loss · Hungarian (Ch1-Ch5 통합)
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt

# 1. IoU 계산 (Ch1-02)
def box_iou(boxes1, boxes2):
    """boxes: [N, 4] in (x1, y1, x2, y2)"""
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2 - inter
    return inter / union.clamp(min=1e-6)

# 2. NMS (Ch1-04)
def nms(boxes, scores, iou_thresh=0.5):
    order = scores.argsort(descending=True)
    keep = []
    while len(order) > 0:
        i = order[0].item()
        keep.append(i)
        if len(order) == 1: break
        ious = box_iou(boxes[i:i+1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return torch.tensor(keep)

# 3. Focal Loss (Ch3-04) — γ sweep 으로 modulation 시각화
p_t = torch.linspace(0.01, 0.99, 100)
ce = -torch.log(p_t)
plt.figure(figsize=(10, 5))
for gamma in [0, 0.5, 1, 2, 5]:
    fl = (1 - p_t)**gamma * ce
    plt.plot(p_t.numpy(), fl.numpy(), label=f'γ={gamma}')
plt.xlabel('p_t (true class prob)'); plt.ylabel('Loss')
plt.title('Focal Loss: easy examples down-weighted exponentially')
plt.legend(); plt.grid(alpha=0.3)
# γ=0 → standard CE
# γ=2 (default): p_t > 0.5 의 loss << CE → background suppression

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma
    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none')
        p = torch.softmax(logits, dim=-1)
        p_t = p.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return (self.alpha * (1 - p_t)**self.gamma * ce).mean()

# 4. Hungarian Matching (Ch5-02) — DETR 의 set prediction loss
def detr_match_cost(pred_logits, pred_boxes, gt_labels, gt_boxes,
                    lambda_cls=1, lambda_l1=5, lambda_iou=2):
    p = torch.softmax(pred_logits, dim=-1)
    cost_cls = -p[:, gt_labels]
    cost_l1  = torch.cdist(pred_boxes, gt_boxes, p=1)
    cost_iou = -box_iou(pred_boxes, gt_boxes)
    return lambda_cls*cost_cls + lambda_l1*cost_l1 + lambda_iou*cost_iou

pred_logits = torch.randn(100, 91)        # N=100, COCO 80+1 (no-obj)
pred_boxes  = torch.rand(100, 4)
gt_labels   = torch.tensor([3, 7, 15])
gt_boxes    = torch.rand(3, 4)
cost = detr_match_cost(pred_logits, pred_boxes, gt_labels, gt_boxes)
row, col = linear_sum_assignment(cost.detach().numpy())  # Kuhn-Munkres O(N^3)
print(f'Matched {len(row)} predictions → GTs (training-time only)')

# 5. mAP — 단순 single-class implementation (Ch1-03)
def ap_single_class(preds_sorted, gts, iou_thresh=0.5):
    tp = np.zeros(len(preds_sorted)); fp = np.zeros(len(preds_sorted))
    matched = set()
    for i, (box, _) in enumerate(preds_sorted):
        if not gts:
            fp[i] = 1; continue
        ious = [box_iou(box.unsqueeze(0), g.unsqueeze(0))[0,0].item() for g in gts]
        b = int(np.argmax(ious))
        if ious[b] >= iou_thresh and b not in matched:
            tp[i] = 1; matched.add(b)
        else:
            fp[i] = 1
    rec  = np.cumsum(tp) / max(len(gts), 1)
    prec = np.cumsum(tp) / np.maximum(np.cumsum(tp) + np.cumsum(fp), 1)
    return float(np.trapz(prec, rec))

# 실험 ② — YOLOv8 fine-tuning 재현 (Ch3-05)
# from ultralytics import YOLO
# model = YOLO('yolov8n.pt')
# results = model.train(data='coco128.yaml', epochs=10, imgsz=640)
# val = model.val()  # mAP@.5, mAP@[.5:.95]

# 실험 ③ — Faster R-CNN inference (Ch2-03)
# from torchvision.models.detection import fasterrcnn_resnet50_fpn
# model = fasterrcnn_resnet50_fpn(pretrained=True).eval()
# preds = model(images)  # boxes / labels / scores

# 실험 ④ — DETR 작은 dataset fine-tuning (Ch5-01)
# from transformers import DetrImageProcessor, DetrForObjectDetection
# proc  = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50")
# model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50")

# 실험 ⑤ — GroundingDINO + SAM zero-shot (Ch6-03, Ch7-04)
# 텍스트 프롬프트로 detection → SAM 으로 mask refinement
```

---

## 📖 각 문서 구성 방식

모든 문서는 다음 **11-섹션 골격** 으로 작성됩니다.

| # | 섹션 | 내용 |
|:-:|------|------|
| 1 | 🎯 **핵심 질문** | 이 문서가 답하는 3~5개의 본질적 질문 |
| 2 | 🔍 **왜 이 ... 인가** | 해당 이론·알고리즘이 detection 의 어떤 핵심 문제를 푸는지 |
| 3 | 📐 **수학적 선행 조건** | CNN · Transformer · ViT 레포의 어떤 정리를 전제하는지 |
| 4 | 📖 **직관적 이해** | Bbox 시각화 · anchor / query · grid responsibility · matching 의 기하학적 직관 |
| 5 | ✏️ **엄밀한 정의** | RPN · RoI Align · YOLO loss · Focal Loss · Hungarian · centerness 등 |
| 6 | 🔬 **정리와 증명** | Anchor parameterization · Focal modulation · GIoU gradient · Hungarian assignment 등 |
| 7 | 💻 **NumPy / PyTorch 구현 검증** | 4 가지 실험 (`### 실험 1` ~ `### 실험 4`) — toy → MNIST/COCO subset → ablation → 시각화 |
| 8 | 🔗 **실전 활용** | 언제 YOLO · 언제 Faster R-CNN · 언제 DETR · 언제 SAM — 실전 선택 가이드 |
| 9 | ⚖️ **가정과 한계** | 각 방법의 실패 모드 (small object · occlusion · domain shift · real-time) |
| 10 | 📌 **핵심 정리** | 한 장으로 요약 ($\boxed{}$ 핵심 수식 + 표) |
| 11 | 🤔 **생각해볼 문제 (+ 해설)** | 기초 / 심화 / 논문 비평 의 3 문제, `<details>` 펼침 해설 |

> 📚 **연습문제 총 96개** (32 문서 × 3 문제): **기초 / 심화 / 논문 비평** 의 3-tier 구성, 모든 문제에 `<details>` 펼침 해설 포함. IoU 의 gradient 분석부터 RPN anchor 의 scale invariance 증명, Focal Loss 의 $\gamma$ 도출, FCOS centerness 의 통계적 동기, DETR Hungarian 의 complexity 분석, Deformable attention 의 sparse sampling, SAM 의 promptable design 까지 단계적으로 심화됩니다.
>
> 🧭 **푸터 네비게이션**: 각 문서 하단에 `◀ 이전 / 📚 README / 다음 ▶` 링크가 항상 제공됩니다. 챕터 경계에서도 다음 챕터 첫 문서로 자동 연결됩니다.
>
> ⏱️ **학습 시간 추정**: 문서당 평균 약 200~450줄 (정의·증명·코드·연습문제 포함) 기준 **약 45분~1시간 20분**. 전체 32문서는 약 **28~38시간** 상당 (증명 재구성·YOLO/DETR 재현 포함 시 50시간+).

---

## 🗺️ 추천 학습 경로

<details>
<summary><b>🟢 "YOLO 를 쓰지만 anchor·loss·NMS 의 동작을 이해하고 싶다" — 입문 투어 (1주, 약 12~14시간)</b></summary>

<br/>

```
Day 1  Ch1-01  Detection Task 의 Formalization
       Ch1-02  IoU 와 Box Regression Loss
Day 2  Ch1-03  mAP 의 정확한 수학
       Ch1-04  NMS · Soft-NMS
Day 3  Ch3-01  YOLOv1 — Unified Grid
       Ch3-02  YOLOv2/v3 — Anchor + Multi-Scale
Day 4  Ch3-04  Focal Loss · RetinaNet
       Ch3-05  YOLOv4/v5/v8 — Modern YOLO
Day 5  Ch2-03  Faster R-CNN — RPN
       Ch2-04  FPN
Day 6  Ch5-01  DETR — End-to-End Set Prediction
       Ch5-02  Hungarian Matching
Day 7  Ch6-01  COCO Evaluation
       Ch7-04  SAM — Foundation Model
```

</details>

<details>
<summary><b>🟡 "Two-Stage ↔ One-Stage ↔ DETR 의 통합 관점을 정복한다" — 이론 집중 (2주, 약 22~26시간)</b></summary>

<br/>

```
1주차 — Foundations · Two-Stage · One-Stage
  Day 1    Ch1-01~02   Task · IoU 계열
  Day 2    Ch1-03~04   mAP · NMS
  Day 3    Ch2-01~03   R-CNN · Fast · Faster
  Day 4    Ch2-04~05   FPN · Mask R-CNN
  Day 5    Ch3-01~02   YOLOv1 · v2/v3
  Day 6    Ch3-03~04   SSD · Focal Loss
  Day 7    Ch3-05~06   Modern YOLO · RT-DETR / RTMDet

2주차 — Anchor-Free · DETR · 평가 · 응용
  Day 1    Ch4-01~02   Anchor 한계 · FCOS
  Day 2    Ch4-03~04   CenterNet · CornerNet
  Day 3    Ch5-01~02   DETR · Hungarian
  Day 4    Ch5-03~05   Slow Conv · Deformable · DINO/RT-DETR
  Day 5    Ch6-01~02   COCO · LVIS · Open Images
  Day 6    Ch6-03~04   Open-Vocabulary · Domain Adaptation
  Day 7    Ch7-01~04   Tracking · 3D · Panoptic · SAM
```

</details>

<details>
<summary><b>🔴 "Detection 의 수학을 완전 정복한다" — 전체 정복 (8주, 약 32~42시간 + 재현 14~20시간)</b></summary>

<br/>

```
1주차   Chapter 1 — Foundations
         → IoU/GIoU/DIoU/CIoU 의 gradient 차이 직접 증명
         → mAP@[.5:.95] 를 pycocotools 없이 numpy 로 재현
         → NMS · Soft-NMS · DIoU-NMS 의 수치 비교

2주차   Chapter 2 — Two-Stage
         → R-CNN → Fast → Faster 의 병목 분석
         → RPN anchor parameterization 의 scale invariance 증명
         → COCO mini-subset 에서 Faster R-CNN 학습 (torchvision)

3주차   Chapter 3 — One-Stage / YOLO
         → YOLOv1 의 responsibility loss 손 구현
         → k-means anchor 학습 시각화
         → Focal Loss γ ∈ {0, 0.5, 1, 2, 5} sweep, FID-like quality 비교
         → Ultralytics YOLOv8 fine-tuning 재현

4주차   Chapter 4 — Anchor-Free
         → FCOS centerness 의 통계적 동기 검증 (high IoU pixel 분포)
         → CenterNet heatmap 의 Gaussian splat 시각화
         → Anchor-based vs anchor-free 의 hyperparameter 수 비교

5주차   Chapter 5 — DETR / Set Prediction
         → Hungarian matching 의 O(N^3) complexity 측정
         → DETR slow convergence 의 spatial sparsity 학습 시각화
         → Deformable DETR 50 epoch 재현 (mini-COCO)

6주차   Chapter 6 — Eval / Dataset
         → COCO · LVIS · Open Images 의 distribution 비교
         → CLIP text embedding 으로 zero-shot detection
         → GroundingDINO + OWL-ViT 의 phrase grounding 비교

7주차   Chapter 7 — Applications
         → ByteTrack · DeepSORT 직접 구현 (Kalman filter 포함)
         → 3D BEV (PointPillars) 의 voxelization 시각화
         → Mask2Former panoptic 추론
         → SAM + GroundingDINO 로 open-world instance segmentation

8주차   종합 — YOLO · DETR · SAM 의 비교 분석
         → 같은 image set 에서 YOLOv8 / DINO-DETR / RT-DETR / GroundingDINO+SAM 비교
         → 속도-정확도-범용성 trade-off 의 Pareto frontier
         → "Anchor-based 가 죽었는가", "DETR 이 production 에 침투할까", "Open-vocabulary 가 표준이 될까" 토론
```

</details>

---

## 🔗 연관 레포지토리

| 레포 | 주요 내용 | 연관 챕터 |
|------|----------|-----------|
| [cnn-deep-dive](https://github.com/iq-ai-lab/cnn-deep-dive) | Backbone (ResNet · CSPNet) · FPN · receptive field | **Ch2, Ch3** (선행) |
| [transformer-deep-dive](https://github.com/iq-ai-lab/transformer-deep-dive) | Encoder-decoder · self/cross-attention · positional encoding | **Ch5 전체** (DETR) |
| [vision-transformer-deep-dive](https://github.com/iq-ai-lab/vision-transformer-deep-dive) | ViT · Swin · DINO 사전학습 · scaling law | **Ch5, Ch7** (DETR backbone, SAM) |
| [regularization-theory-deep-dive](https://github.com/iq-ai-lab/regularization-theory-deep-dive) | Mosaic · MixUp · label smoothing · dropout | **Ch3** (YOLO 학습) |
| [optimization-theory-deep-dive](https://github.com/iq-ai-lab/optimization-theory-deep-dive) | LR warmup · cosine schedule · multi-stage training | **Ch2, Ch5** |
| [diffusion-model-deep-dive](https://github.com/iq-ai-lab/diffusion-model-deep-dive) | DDPM · Score-SDE · DDIM · CFG · LDM | DiffusionDet 와 detection 의 새로운 결합 |
| [generative-model-deep-dive](https://github.com/iq-ai-lab/generative-model-deep-dive) | VAE · GAN · NF · DDPM 비교 | Generative detection (Pix2Seq) 과의 비교 |
| [multimodal-foundation-models-deep-dive](https://github.com/iq-ai-lab/multimodal-foundation-models-deep-dive) *(다음)* | CLIP · ALIGN · BLIP · LLaVA · Flamingo | **Ch6-03, Ch7-04** 응용 분석 |

> 💡 이 레포는 **"YOLO · Faster R-CNN · DETR · SAM 이 모두 같은 set prediction 의 다른 formulation 이고, anchor · ROI · centerness · object query · prompt 가 왜 각각의 이론적 동기를 갖는가"** 에 집중합니다. CNN 에서 backbone 과 FPN 의 inductive bias 를, Transformer 에서 cross-attention 과 set prediction 의 토대를, ViT 에서 patch embedding 과 modern backbone 을 익힌 후 오면 Chapter 3 (YOLO 의 modern 진화) 와 Chapter 5 (DETR 통합) 의 증명이 훨씬 자연스럽습니다. **Vision Transformer Deep Dive** 와 함께 보면 RT-DETR · DINO-DETR · SAM 의 backbone 선택 맥락이 선명해집니다.

---

## 📖 Reference

### 🏛️ Two-Stage Detection
- **Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation** (Girshick et al., 2014) — **R-CNN**
- **Fast R-CNN** (Girshick, 2015)
- **Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks** (Ren et al., 2015)
- **Feature Pyramid Networks for Object Detection** (Lin et al., 2017) — **FPN**
- **Mask R-CNN** (He et al., 2017) — **RoI Align · Instance Segmentation**
- **Cascade R-CNN: Delving into High Quality Object Detection** (Cai & Vasconcelos, 2018)

### ⚡ One-Stage Detection · YOLO 계보
- **You Only Look Once: Unified, Real-Time Object Detection** (Redmon et al., 2016) — **YOLOv1**
- **YOLO9000: Better, Faster, Stronger** (Redmon & Farhadi, 2017) — **YOLOv2**
- **YOLOv3: An Incremental Improvement** (Redmon & Farhadi, 2018)
- **YOLOv4: Optimal Speed and Accuracy of Object Detection** (Bochkovskiy et al., 2020)
- **YOLOv7: Trainable Bag-of-Freebies Sets New State-of-the-Art** (Wang et al., 2022)
- **YOLOv8 / YOLOv10 / YOLO11** (Ultralytics, 2023–2024)
- **SSD: Single Shot MultiBox Detector** (Liu et al., 2016)
- **Focal Loss for Dense Object Detection** (Lin et al., 2017) — **RetinaNet**

### 🎯 Anchor-Free
- **FCOS: Fully Convolutional One-Stage Object Detection** (Tian et al., 2019)
- **Objects as Points** (Zhou et al., 2019) — **CenterNet**
- **CornerNet: Detecting Objects as Paired Keypoints** (Law & Deng, 2018)
- **ExtremeNet: Bottom-up Object Detection by Grouping Extreme and Center Points** (Zhou et al., 2019)
- **ATSS: Bridging the Gap Between Anchor-based and Anchor-free Detection** (Zhang et al., 2020)

### 🧠 DETR · Set Prediction
- **End-to-End Object Detection with Transformers** (Carion et al., 2020) — **DETR**
- **Deformable DETR: Deformable Transformers for End-to-End Object Detection** (Zhu et al., 2021)
- **DAB-DETR / DN-DETR / DINO-DETR** (Liu, Li, Zhang et al., 2022–2023)
- **DETRs Beat YOLOs on Real-time Object Detection** (Zhao et al., 2024) — **RT-DETR**
- **Co-DETR: DETRs with Collaborative Hybrid Assignments Training** (Zong et al., 2023)
- **RTMDet: An Empirical Study of Designing Real-Time Object Detectors** (Lyu et al., 2023)
- **Pix2Seq: A Language Modeling Framework for Object Detection** (Chen et al., 2022)

### 📏 IoU · Loss · NMS
- **Generalized Intersection over Union** (Rezatofighi et al., 2019) — **GIoU**
- **Distance-IoU / Complete-IoU Loss** (Zheng et al., 2020) — **DIoU · CIoU**
- **Soft-NMS — Improving Object Detection With One Line of Code** (Bodla et al., 2017)

### 🌐 Open-Vocabulary · Foundation
- **Simple Open-Vocabulary Object Detection with Vision Transformers** (Minderer et al., 2022) — **OWL-ViT**
- **Grounded Language-Image Pre-training** (Li et al., 2022) — **GLIP**
- **Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection** (Liu et al., 2023)
- **Segment Anything** (Kirillov et al., 2023) — **SAM**
- **Grounded SAM** — GroundingDINO + SAM (Ren et al., 2024)

### 🎬 Video · Tracking · 3D · Panoptic
- **Simple Online and Realtime Tracking** (Bewley et al., 2016) — **SORT**
- **Simple Online and Realtime Tracking with a Deep Association Metric** (Wojke et al., 2017) — **DeepSORT**
- **ByteTrack: Multi-Object Tracking by Associating Every Detection Box** (Zhang et al., 2022)
- **PointNet / VoxelNet / PointPillars** (Qi 2017 / Zhou 2018 / Lang 2019)
- **Masked-attention Mask Transformer for Universal Image Segmentation** (Cheng et al., 2022) — **Mask2Former**

### 🛠️ Implementation · Libraries
- **Ultralytics YOLO** (Jocher et al., 2023–2024) — YOLOv5/v8/v10/11 표준 구현
- **MMDetection** (OpenMMLab, 2019–) — Faster R-CNN · DETR · DINO 통합 프레임워크
- **Detectron2** (Wu et al., 2019) — Facebook AI 의 detection 라이브러리
- **TorchVision Detection** — Faster R-CNN · Mask R-CNN · RetinaNet 표준 구현
- **🤗 Transformers** — DETR · OWL-ViT · GroundingDINO · SAM 의 통합 인터페이스

---

<div align="center">

**⭐️ 도움이 되셨다면 Star 를 눌러주세요!**

Made with ❤️ by [IQ AI Lab](https://github.com/iq-ai-lab)

<br/>

*"YOLO 를 호출하는 것과 — Girshick 2014 의 R-CNN 의 병목으로부터 Ren 2015 의 RPN anchor parameterization 까지 한 줄씩 증명 · Lin 2017 의 Focal Loss $(1-p_t)^\gamma$ 가 왜 정확히 exponential 인지 유도 · Tian 2019 의 FCOS centerness 가 왜 가장자리 픽셀의 부정확한 prediction 을 통계적으로 억제하는지 증명 · Carion 2020 의 Hungarian matching $\hat\sigma = \arg\min \sum L_{\text{match}}$ 이 왜 bipartite matching 이고 NMS 를 완전 제거하는지 유도 · Zhu 2021 / Zhang 2023 / Zhao 2024 로 Deformable · DINO · RT-DETR 이 어떻게 DETR 의 slow convergence 와 real-time 한계를 깨는지 분석 · Minderer 2022 / Liu 2023 / Kirillov 2023 으로 OWL-ViT · GroundingDINO · SAM 이 closed-set detection 의 세계관을 어떻게 해체하는지 증명 — 이 모든 '왜' 를 직접 유도할 수 있는 것은 다르다"*

</div>
