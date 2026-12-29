# Rank-MTL

**EEG-only driver emotion recognition with training-time driving supervision.**

Rank-MTL fits separate binary classifiers for valence and arousal. Each combines three regional EEG views. Self-rating order supplies a ranking loss. During training, a second head predicts statistics of longitudinal acceleration residuals. The optimizer projects conflicting auxiliary gradients before updating the shared encoder. Prediction uses only EEG.

## Quick start / 快速开始

Tested on Python 3.12 with PyTorch 2.7.1. Use a clean virtual environment. For GPU training, install a CUDA-compatible PyTorch build for your system. CPU execution is supported.

~~~bash
python -m pip install -r requirements.txt
python prepare.py --demo
python train.py
python export.py
python predict.py runs/example.npz
~~~

上述命令生成随机模拟信号，训练 36 折留一模型，导出权重并用 EEG 推理。模拟结果仅用于验证程序。真实数据和模型权重均不随仓库发布。

The demo creates 36 synthetic drivers with two trials each. Its scores have no scientific meaning. The last command prints one row per trial. V and A denote valence and arousal. A nonnegative logit predicts class 1 (rating at least 4 on the 1–9 scale).

## PPB-Emo

Obtain the data under the dataset authors' terms. See [Li et al., Scientific Data, 2022](https://doi.org/10.1038/s41597-022-01557-2). Point the two directory arguments at the folders **directly containing participant subfolders**. Use a new output directory for each dataset.

~~~bash
# Linux / macOS
export RANK_RUN=runs/ppb
# Windows PowerShell: $env:RANK_RUN="runs/ppb"
python prepare.py --labels data/Emotion_label.xlsx --eeg data/Physiological_data --driving data/Driving_behavioural_data
python train.py
python export.py
python predict.py runs/ppb/example.npz
~~~

Keep the environment variable set for every step. The default output folder is runs beside the source files. Preparation requires an empty destination. Repeating training or export in the same directory replaces matching outputs.

真实数据流程从原始 CSV 和评分表开始。设置 RANK_RUN 后，在同一终端执行后续命令。请勿把数据、运行目录、模型或逐试次结果提交到 GitHub。

- **prepare.py** aligns clocks, filters EEG, computes 2-second windows and builds driver-disjoint splits. This implementation expects the 240 released trials and 36 retained drivers. The reference preprocessing retained 143 trials and 1,167 windows. Usable trials have a complete window in each 10-second third.
- **features.py / channel_map.csv** define the three regional views and input channel order. Group indices in features.py are zero-based. The CSV records the original montage and one-based input order.
- **targets.py** normalizes driving targets on training drivers only. The additional lateral features and ridge teacher support the experimental decay comparator. The adaptive model uses only three longitudinal targets.
- **train.py** trains the single-task control (STL), Rank-MTL (adaptive) and decay comparator in parallel. The default is the exploratory configuration (setting 2, seed 97), 70 epochs of AdamW, with 31 training drivers, four validation drivers and one held-out driver per fold. Epoch selection uses validation accuracy, then cross-entropy.
- **export.py** refits on all drivers at the median selected epochs. These deployment models are separate from the held-out predictions.
- **predict.py** expects a trusted local TorchScript model and a NumPy archive for one driver. No driving signals or emotion labels are required.

## Full evaluation

After preparation, use these commands for the four-setting, five-initialization experiment. Allow roughly 2 GB of free disk space. Set RANK_DEVICE=cpu to disable CUDA.

~~~bash
python train.py --grid
python evaluate.py
python export.py --grid
~~~

In summary.csv, use rows with seed equal to primary and arm equal to adaptive or STL. The primary policy averages logits over seeds and views, then selects a shared setting per fold and dimension using validation drivers. ACC is the equally weighted mean of driver accuracies in percent. The fixed configuration was chosen after exploratory comparisons. Report the validation-selected comparison separately. The full export replaces the fixed export in the same run directory.

## EEG input contract

| Key | Shape | Contents |
| --- | --- | --- |
| windows | N × 29 × 1000 | Cleaned EEG at 500 Hz, zero for masked channels |
| trial | N | Integer trial ID per window |
| selected | N | Boolean mask of windows used for classification |

Use at least two selected trials from the same driver. Covariance alignment uses all supplied windows and centering uses the selected trials together. This is offline calibration. Only load checkpoints you trust. The local example generated from real data contains participant EEG and should stay private.
