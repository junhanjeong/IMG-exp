<h1 align="center">Audio Does Matter: Importance-Aware Multi-Granularity Fusion for Video Moment Retrieval</h1>

Repo for ACM MM'25 paper "*Audio Does Matter: Importance-Aware Multi-Granularity Fusion for Video Moment Retrieval*". This paper proposes solutions for the Video Moment Retrieval task from an audio-visual collaborative perspective.


You can find our pre-print paper from [arxiv](https://arxiv.org/abs/2508.04273).

![framework](figures/framework.jpg)


## Table of Contents

* [Environments](#Set-up-the-Environment)
* [Data](#Data-Preparation)
* [Data Root](#Data-Root-설정)
* [Training](#Training)
* [Inference](#Inference)
* [Acknowledgement](#Acknowledgement)
* [Citation](#Citation-💖)


## Set up the Environment

* **Ubuntu 20.04**
* **CUDA 12.0**
* **Python 3.7**
* **torch 1.13.1**
* **torchvision 0.7.0**

Use Anaconda and easily build up the required environment by

```bash
cd IMG
conda env create -f env.yml
```

## Data Preparation

Follow previous work [ADPN](https://github.com/hlchen23/ADPN-MM), we use GloVe-840B-300d for text embeddings, I3D/CLIP+SF/InternVideo2 visual features and PANNs audio features for Charades-STA dataset, and I3D visual features and VGGish audio features for ActivityNet Captions dataset. 

We have also prepared CLIP + SlowFast and InternVideo2 features, CLIP features are extracted by ourselves, SlowFast features is derived from [here](https://github.com/wjun0830/CGDETR), while InternVideo2 features is derived from [here](https://huggingface.co/cg1177). 

We already prepare all data below.

Download [here](https://drive.google.com/drive/folders/1yu9-7SFVUKCbO1dgMcODGdaE1mIBkDsC?usp=sharing) to get Charades-STA features and Activitynet-Caption's audio features and json files. 

Download [here](https://mega.nz/folder/gv93jDSI#U9Qf1ZuKdP8cIJj5sdK0bw) to get Activitynet-Captions i3d features and GloVe embeddings, touch `IMG/data/features`, and ensure the following directory structure.

```
|--data
|  |--dataset
|     |--activitynet
|     |     |--train_qid.json
|     |     |--val_1_qid.json
|     |     |--val_2_qid.json
|     |--charades
|     |     |--charades_sta_test_qid.txt
|     |     |--charades_sta_train_qid.txt
|     |     |--charades.json
|     |     |--charades_audiomatter_qid.txt
|     |     |--charades_sta_train_tvr_format.jsonl
|     |     |--charades_sta_test_tvr_format.jsonl
|     |     |--charades_audiomatter_test_tvr_format.jsonl
|  |--features
|     |--activitynet
|     |     |--audio
|     |     |     |--VGGish.pickle
|     |     |--i3d_video
|     |     |     |--feature_shapes.json
|     |     |     |--v___c8enCfzqw.npy
|     |     |     |--...(*.npy)
|     |--charades
|     |     |--audio
|     |     |     |--0A8CF.npy
|     |     |     |--...(*.npy)
|     |     |--i3d_video
|     |     |     |--feature_shapes.json
|     |     |     |--0A8CF.npy
|     |     |     |--...(*.npy)
|     |     |--clip_features
|     |     |     |--visual_features
|     |     |     |     |--0A8CF.npy
|     |     |     |     |--...(*.npy)
|     |     |     |--slowfast_features
|     |     |     |     |--0A8CF.npz
|     |     |     |     |--...(*.npz)
|     |     |     |--text_features
|     |     |     |     |--qid_0.npy
|     |     |     |     |--...(*.npy)
|     |     |--iv2_features
|     |     |     |--visual_features_6b
|     |     |     |     |--0A8CF.pt
|     |     |     |     |--...(*.pt)
|     |     |     |--llama2_txt
|     |     |     |     |--qid0.pt
|     |     |     |     |--...(*.pt)
```


## Data Root 설정

- 기본값: `/raid/mailab/data` (config 인자 `--data_root`로 변경 가능)
- 요구 구조: 위의 디렉토리 트리를 `data_root` 하위에 그대로 배치하세요.
- 예시 실행:
  - 기본값 사용: `python main.py --task charadesAM --visual_features i3d`
  - 절대 경로 지정: `python main.py --task activitynet --visual_features i3d --data_root /raid/mailab/data`
  - 로컬 `./data` 사용: `python main.py --task charades --visual_features clip+sf --data_root $(pwd)/data`

변경점 요약: 기존에는 현재 폴더의 `data/`가 고정이었으나, 이제 모든 데이터 접근(예: `features/`, `dataset/`, GloVe, 오디오/비디오 피처)이 `--data_root`를 기준으로 동작합니다.


## Training

```bash
python main.py --task <charades|activitynet|charadesAM> --mode train --gpu_idx <GPU INDEX>
```

## Inference


```bash
python main.py --task <charades|activitynet|charadesAM> --mode test --gpu_idx <GPU INDEX>
```

Change the config `model_name` in `main.py` to the model_name of `your checkpoint`.



## Acknowledgement

We follow the repo [ADPN](https://github.com/hlchen23/ADPN-MM) and [VSLNet](https://github.com/26hzhang/VSLNet) for the code-running framework to quickly implement our work. We appreciate these great jobs.

This work was supported by the Pioneer and Leading Goose R\&D Program of Zhejiang (No. 2024C01110), National Natural Science Foundation of China (No. 62472385), Young Elite Scientists Sponsorship Program by China Association for Science and Technology (No. 2022QNRC001), Public Welfare Technology Research Project of Zhejiang Province (No. LGF21F020010), Fundamental Research Funds for the Provincial Universities of Zhejiang (No. FR2402ZD) and Zhejiang Provincial High-Level Talent Special Support Program.

## Citation

If you find IMG useful for your project or research, welcome to 🌟 this repo.

## 새로 구현한 것
수정 방향을 코드에 반영했습니다. 이제 아래 스케줄로 학습이 동작합니다:
- Stage 1 (Epoch 1–30): PPModule 미사용. fusion 비율 0.5 고정.
- Stage 2 (Epoch 31–60): PPModule만 학습. 나머지 전체 Frozen.
- Stage 3 (Epoch 61–100): 전체 Unfreeze 후 End-to-End 학습.

핵심 변경 사항

- 학습 단계 전환:
    - Stage 판단 함수(_get_stage)로 3단계 스케줄 제어.
    - Stage 전환 시마다 optimizer/scheduler 재구성(남은 step 기준), grad freeze/unfreeze 적용.
- PPModule 제어:
    - Stage 1: p_warm=0.0으로 전달해 fusion을 0.5로 고정(코드상 PPModule forward는 호출되더라도 grad는 0, 그리고 optimizer에서 PPModule 파라미터를 제외하여 AdamW의
decoupled weight decay도 적용되지 않도록 처리).
    - Stage 2: p_warm=1.0으로 PPModule의 예측값만 사용. 오직 PPModule 파라미터만 학습.
    - Stage 3: p_warm=1.0, 전체 파라미터 학습.
- Optimizer/Scheduler:
    - Stage별로 파라미터 그룹을 엄격히 분리하여 AdamW가 Frozen 파라미터를 업데이트하거나 weight decay를 적용하지 않도록 함.
    - 스케줄러는 각 Stage 시작 시 남은 step 수로 새로 생성.
- 유지한 것:
    - 기존 KL/Saliency 손실, 평가/로그 로직은 그대로 유지.
    - IMGNet/IMGNet4VLM의 forward는 p_warm만 Stage별로 고정값을 넣어 제어.

수정 파일

- main.py
    - Stage 스케줄 적용, freeze/unfreeze, optimizer/scheduler 재구성, p_warm 단계별 고정.
    - transformers에서 get_linear_schedule_with_warmup 직접 임포트 추가.

주요 구현 포인트

- Stage 전환 시 Freeze/Unfreeze
    - Stage 1: PPModule 파라미터 requires_grad=False, 나머지 True + optimizer에서 PPModule 제외.
    - Stage 2: PPModule만 requires_grad=True, 나머지 False + optimizer에 PPModule만 포함.
    - Stage 3: 전체 requires_grad=True + optimizer에 전체 포함.
- p_warm 제어
    - Stage 1: 0.0 → ParameterPredictor의 true_global = 0.5만 사용되도록.
    - Stage 2/3: 1.0 → ParameterPredictor 출력(예측값) 100% 사용.

실행 방법

- python main.py --task charades --mode train --gpu_idx 0
    - 기본 100에폭으로 위 스케줄이 자동 적용됩니다.

참고

- Stage 1에서 “PPModule 사용하지 않고”라는 요구사항은 기능적으로 p_warm=0.0으로 동일 효과가 나옵니다. 여기에 더해 optimizer에서 PPModule 파라미터를 완전히 제외하여
weight decay까지 차단했습니다.
- 필요 시 Stage 1에서 PPModule forward 자체를 완전히 건너뛰는 최적화도 추가할 수 있습니다. 원하시면 IMGNet/IMGNet4VLM의 forward에 Stage 신호를 넣어 ap = 0.5 텐서로
바로 세팅하도록 바꿔드릴게요.

추가 확인 원하시는 점

- Stage별 학습률이나 warmup 정책을 달리 쓰고 싶으시면 알려주세요(예: Stage 2에서 낮은 LR).
