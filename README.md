# Rank-MTL

**EEG-only driver emotion recognition with training-time driving supervision.**

Rank-MTL fits separate binary classifiers for valence and arousal. Each combines three regional EEG views. Self-rating order supplies a ranking loss. During training, a second head predicts statistics of longitudinal acceleration residuals. The optimizer projects conflicting auxiliary gradients before updating the shared encoder. Prediction uses only EEG.

**当前版本** 使用统一的情绪标签划分规则。请在新目录重新生成预处理数据，避免混用旧标签。驾驶数据仅用于辅助训练，推理只输入 EEG。

## Quick start / 快速开始

Tested on Python 3.12 with PyTorch 2.7.1. Use a clean virtual environment. For GPU training, install a CUDA-compatible PyTorch build for your system. CPU execution is supported.

~~~bash
python -m pip install -r requirements.txt
python prepare.py --demo
python train.py
python evaluate.py
python export.py
python predict.py runs/example.npz
~~~

上述命令生成随机模拟信号，训练 36 折留一模型，导出权重并用 EEG 推理。模拟结果仅用于验证程序。真实数据和模型权重均不随仓库发布。

The demo creates 36 synthetic drivers with two trials each. Its scores have no scientific meaning. The last command prints one row per trial. V and A denote valence and arousal. Class 1 denotes a high rating.

## PPB-Emo

Obtain the data under the dataset authors' terms. See [Li et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01557-2). Point the two directory arguments at the folders **directly containing participant subfolders**. Use a new output directory for each dataset.

~~~bash
# Linux / macOS
export RANK_RUN=runs/ppb
# Windows PowerShell: $env:RANK_RUN="runs/ppb"
python prepare.py --labels data/Emotion_label.xlsx --eeg data/Physiological_data --driving data/Driving_behavioural_data
python train.py
python evaluate.py
python export.py
python predict.py runs/ppb/example.npz
~~~

Keep the environment variable set for every step. The default output folder is runs beside the source files. Preparation requires an empty destination. Repeating training or export in the same directory replaces matching outputs.

真实数据流程从原始 CSV 和评分表开始。设置 RANK_RUN 后，在同一终端执行后续命令。请勿把数据、运行目录、模型或逐试次结果提交到 GitHub。

- **prepare.py** aligns clocks, filters EEG, extracts EEG windows and builds driver-disjoint splits. This implementation expects the 240 released trials and 36 retained drivers. The reference preprocessing retained 143 trials and 1,167 windows. Usable trials have a complete window in each 10-second third.
- **features.py / channel_map.csv** define the three regional views and input channel order. Group indices in features.py are zero-based. The CSV records the original montage and one-based input order.
- **targets.py** normalizes driving targets on training drivers only. The additional lateral features and ridge teacher support the experimental decay comparator. The adaptive model uses only three longitudinal targets.
- **train.py** trains the single-task control (STL), Rank-MTL (adaptive) and decay comparator in parallel. The default workflow uses leave-one-driver-out evaluation with separate training, validation and test drivers. Epoch selection uses validation accuracy, then cross-entropy.
- **export.py** refits on all drivers at the median selected epochs. These deployment models are separate from the held-out predictions.
- **predict.py** expects a trusted local TorchScript model and a NumPy archive for one driver. No driving signals or emotion labels are required.

## Evaluation and ablations

The adaptive arm is Rank-MTL. The decay comparator is excluded from the tables below.

After training, run **python evaluate.py --ablations** to fit the electrode and no-ranking controls and write ablations.csv in the run directory. Single-view rows use the driver-baseline pair alone. STL retains ranking. The plain evaluation command writes fixed.csv.

完成训练后运行 python evaluate.py --ablations 可复现下表。结果为 36 名驾驶员等权平均准确率和样本标准差，单位为百分比。下列数值来自真实数据，模拟数据不会得到这些结果。

| Model | Valence | Arousal |
|---|---:|---:|
| Rank-MTL | 61.97 ± 33.47 | 70.13 ± 28.48 |
| Electrodes, one view | 48.79 ± 29.69 | 58.75 ± 33.38 |
| Electrodes, three views | 50.89 ± 31.03 | 63.90 ± 32.98 |
| Regions, one view | 57.76 ± 32.07 | 63.52 ± 32.06 |
| No ranking | 61.90 ± 33.16 | 67.95 ± 29.72 |
| No driving loss (STL) | 59.72 ± 33.44 | 68.55 ± 27.76 |

These results are exploratory. We used the same cohort to select and evaluate the model, including comparisons with the ablations. Independent evaluation is needed.

### Other local baselines (summary only)

These results use the same threshold and cohort. The separate baseline trainers are outside this repository.

| Model | Valence | Arousal |
|---|---:|---:|
| DE + LR | 54.87 ± 29.65 | 65.05 ± 29.10 |
| DE + SVM | 55.09 ± 26.79 | 66.75 ± 29.36 |
| EEGNet | 47.29 ± 29.07 | 57.63 ± 31.15 |
| DGCNN | 52.78 ± 30.31 | 63.66 ± 24.47 |
| TSception | 49.58 ± 27.62 | 65.68 ± 28.81 |
| EEG Conformer | 43.39 ± 27.65 | 61.05 ± 28.90 |

## EEG input contract

| Key | Shape | Contents |
| --- | --- | --- |
| windows | N × 29 × 1000 | Cleaned EEG, zero for masked channels |
| trial | N | Integer trial ID per window |
| selected | N | Boolean mask of windows used for classification |

Use at least two selected trials from the same driver. Covariance alignment uses all supplied windows and centering uses the selected trials together. This is offline calibration. Only load checkpoints you trust. The local example generated from real data contains participant EEG and should stay private.
