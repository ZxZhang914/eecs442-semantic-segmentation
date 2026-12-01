# Dilated Context vs. Skip Connections — 受控 2×2 消融实验

EECS 442 (FA26) 课程项目 · Chengwei Hu / Zhuoxiao Zhang / Jiatong Ding  
参考论文：Yu & Koltun, *Multi-Scale Context Aggregation by Dilated Convolutions*, ICLR 2016（`1511.07122v3.pdf`）

## 1. Proposal → 代码的对应关系

|                     | 不加 Dilated Context        | 加 Dilated Context            |
|---------------------|-----------------------------|-------------------------------|
| **不加 Skip**       | `configs/baseline.yaml`     | `configs/context.yaml`        |
| **加 Skip**         | `configs/skip.yaml`         | `configs/combined.yaml`       |

四个 cell 都用**同一个**模型类 [segab/models/segmentor.py](segab/models/segmentor.py)，唯一区别是 `model.use_context` / `model.use_skip`
两个开关（`tests/test_framework.py::test_cells_share_everything_but_the_switches` 会检查四个配置除开关外完全一致）。

```
image ─► Dilated ResNet-50 (OS 8, ImageNet) ─► proj 1×1 (2048→256) ─► [Context Module] ─► [Skip Decoder] ─► Head ─► bilinear ↑
            │ stem (1/2)  layer1 (1/4) ──────────────────────────────────────────┘ (仅 skip 用)
```

| Proposal 要求 | 实现位置 |
|---|---|
| ImageNet ResNet-50，dilated 保持分辨率（共享） | [segab/models/backbone.py](segab/models/backbone.py) — layer3 dil 2, layer4 dil 4 → OS 8 |
| baseline：最深特征 + 轻量 head + 双线性上采样 | [segab/models/segmentor.py](segab/models/segmentor.py) `PredictionHead` |
| (i) dilated context module，作用在**投影后的深层特征**，dilation 随特征分辨率自适应 | [segab/models/context.py](segab/models/context.py) — 论文 Table 1 的 basic module + Eq.(4) identity init；`auto_dilations(64)` = 论文的 `[1,1,2,4,8,16,1]` |
| (ii) skip connections 融合高分辨率 encoder 特征 | [segab/models/decoder.py](segab/models/decoder.py) — U-Net 式，接 layer1 (1/4) 和 stem (1/2) |
| 相同训练 recipe | [configs/base.yaml](configs/base.yaml) |
| SBD 增强 VOC train / VOC12 val | [tools/prepare_data.py](tools/prepare_data.py)、[segab/data/voc.py](segab/data/voc.py) |
| mIoU、per-class IoU | [segab/metrics.py](segab/metrics.py) `ConfusionMatrix`（同时保存混淆矩阵 → “易混类”分析） |
| object-size-split IoU | `SegEvaluator._update_instances`（基于 VOC `SegmentationObject` 实例，按面积占比分 small/medium/large） |
| boundary accuracy | trimap mIoU（多个带宽）+ boundary F-score |
| 计算成本：参数量、推理时间、峰值显存 | [tools/profile_cost.py](tools/profile_cost.py)（另附 GMACs） |
| (a)(b)(c) 三个问题的分析 + 定性对比 | [tools/aggregate.py](tools/aggregate.py)（主效应 / 交互项）、[tools/visualize.py](tools/visualize.py) |

## 2. 环境

```bash
conda activate torchgpu            # 本机已有：torch 2.6 + cu124, torchvision, scipy, matplotlib, pandas
pip install pytest                 # 只有测试需要
python -m pytest tests -q          # 9 个测试，无需数据
```

## 3. 数据

```bash
python tools/prepare_data.py --download     # 下载 VOC2012 (~2GB) + SBD (~1.4GB) 到 data/，并生成 train_aug
```
完成后应打印 `train_aug: 10582 images` / `val: 1449`。下载用 `wget -c`，中断后重新运行同一命令会续传。
也可手动下载到 `data/` 再运行 `python tools/prepare_data.py --download`（已存在的文件会跳过下载，直接解压）：

```bash
mkdir -p data && cd data
wget -c https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar        # 2.0 GB
wget -c https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz  # 1.4 GB
```
（VOC 备用镜像：`https://data.pjreddie.com/files/VOCtrainval_11-May-2012.tar`；旧的 `www.eecs.berkeley.edu` SBD 链接已失效。）

## 4. 运行

```bash
# 冒烟测试（无需数据，假数据 20 iter）
python tools/train.py configs/combined.yaml --fake --opts train.iters=20 train.eval_interval=10

# 单个 cell
python tools/train.py configs/baseline.yaml
python tools/evaluate.py runs/baseline --save-preds

# 全部：训练 4 个 cell → 评估 → 成本 → 汇总表格/图 → 定性图
bash scripts/run_ablation.sh
SEED=1 bash scripts/run_ablation.sh         # 第二个 seed（有时间的话，用于判断交互项是否显著）
```

- 覆盖参数：`--opts train.iters=20000 data.val_max_samples=300`
- 默认 batch 4 × 梯度累积 2（等效 batch 8），8 GB 显存可用。**四个 cell 必须用同一设置。**
- 报告用的是**最后一个 checkpoint**（`last.pt`），不用 val 挑 best，避免在 val 上“选模型”。

本机 RTX 4060 Laptop 实测（512 crop, batch 8, fp16，不含数据加载）：baseline 0.32 s/it / 4.6 GB，combined
0.55 s/it / 6.7 GB。30k iter ≈ baseline 2.7h、combined 4.6h，四个 cell 合计约 15h+。时间紧可先
`train.iters=20000`（四个 cell 同样设置）。

### 在 Great Lakes 上跑（4 个 cell 并行）

当前分工：seed 0 在本机（RTX 4060）跑，seed 1/2 在 GL 跑，跑完把 `runs/*_seed*` 拷回本机统一汇总。
项目放在 GL 的 **home 目录**（80 GB）：class scratch 曾经报 `No space left on device`。

```bash
# 本机：把代码传到 GL home（不传 data/、runs/、PDF）
# 注意 exclude 要写成 /data（只排除顶层）；写成 data 会把代码目录 segab/data/ 也排除掉
rsync -av --exclude /data --exclude /runs_debug --exclude /runs --exclude /logs --exclude '__pycache__' \
  --exclude '*.pdf' --exclude '*.log' ~/projects/442/proj/ waenx@greatlakes.arc-ts.umich.edu:442proj/
# GL 登录节点
ssh waenx@greatlakes.arc-ts.umich.edu
cd ~/442proj
bash scripts/gl_setup_env.sh                                  # 只需一次：conda env "seg" + ImageNet 权重
source ~/miniforge3/bin/activate seg && python tools/prepare_data.py --download   # 最终 2.0 GB，压缩包自动删除
NO_FINALIZE=1 bash scripts/gl_submit_all.sh 1                 # seed 1：4 个 GPU job
NO_FINALIZE=1 bash scripts/gl_submit_all.sh 2                 # seed 2：4 个 GPU job
squeue --me; tail -f logs/seg-baseline-s1-*.out
# 跑完后在本机：拉回结果（不拉 checkpoint），重新汇总
rsync -av --exclude '*.pt' 'waenx@greatlakes.arc-ts.umich.edu:442proj/runs/*_seed*' ~/projects/442/proj/runs/
python tools/aggregate.py
```
job 超时或被中断：重新运行同一条 `gl_submit_all.sh` 命令，已完成的跳过，未完成的从 `last.pt` 续跑。
**同一个 seed 的四个 cell 必须在同一种机器上跑**；计算成本（`runs/cost.json`）只在本机测一次，所有 cell 共用。
如果全部都在 GL 上跑，去掉 `NO_FINALIZE=1`，finalize job 会在 GL 上测成本并汇总。

## 5. 输出

```
runs/<cell>/   config.yaml  log.txt  train_log.jsonl  last.pt  best.pt  metrics.json  instances.csv  preds/
runs/cost.json  runs/summary.md
report/tables/ablation.tex  effects.tex
report/figures/per_class_delta.pdf  size_split.pdf  trimap.pdf  qualitative.pdf
```

`aggregate.py` 的分析方式（对应 proposal 的问题）：
- **(a)** 主效应：context = ½[(ctx−base)+(comb−skip)]，skip 同理
- **(b)** per-class ΔIoU、small/medium/large 实例 IoU、trimap/BF（边界）、baseline 最易混淆类别对在各 cell 下的变化
- **(c)** 交互项 = comb − ctx − skip + base（>0 互补，≈0 可加，<0 重叠）；有多个 seed 时与 std 对比再下结论

## Design notes：试跑得出的设计改动（report 的 Method 需要交代）

以下数据都来自 1000 iter 试跑（2026-11-29，只评估前 300 张 val 图）。注意噪声很大：baseline 只换 seed，mIoU 就从 41.0% 变成 53.8%，所以只能用来识别"明显失败"。

| 改动 | 原设置 → 现设置 | 证据 |
|---|---|---|
| Context 模块的结构 | 论文原版：plain stack、identity init、无归一化 → **残差形式** `y = x + g(x)`，g 内带 BN，最后一层 1×1 零初始化 | 原版 9.9%（baseline 41.0%），放进 combined 时训练发散到 NaN；加 BN 12.5%；学习率降到 1/10 19.9%；残差版 49.0% |
| 新层学习率倍数 | ×10 → **×1**（全部 lr 0.01，与 mmsegmentation 一致） | ×10 时 skip decoder 停滞（combined 在 500 iter 时 6.2%）；改成 ×1 后 skip 1000 iter 45.4%，combined 500 iter 35.5% |
| batch | 8 → **4 × 梯度累积 2** | batch 8 时 combined 显存峰值 6.8 GB；评估后显存超过 8 GB，WSL 会溢出到内存，训练慢约 5 倍 |

残差加零初始化保留了论文 Eq.(4) 的本意，即模块在初始化时恰好是 identity；dilation 序列仍是论文 Table 1 的 `[1,1,2,4,8,16,1]`。
论文把这个模块用在 21 通道的 class score 上，我们按 proposal 用在 256 通道的投影特征上。原版在这个设定下训练失败，这一点本身就可以作为 report 里的发现。

## 6. Deliverables（按 guideline）

| 内容 | 截止 | 备注 |
|---|---|---|
| Slides (PDF) | **Dec 6** | `presentation_devinhu_waenx_jerryumi.pdf`；Dec 7–9 现场展示 |
| Report (PDF) | **Dec 14** | CVPR 模板，≤2 页（不含参考文献），**无 abstract**；骨架在 [report/main.tex](report/main.tex)，命名 `report_devinhu_waenx_jerryumi.pdf` |

Report 必须包含 Introduction / Related Work / Method（含架构图）/ Experiments（数据、超参、指标、baseline、表格图）/
Conclusions。评分：Motivation 20% · Format & Clarity 40% · Completeness 40%（**需要消融**——即本项目的 2×2 表，
以及对不符合预期结果的解释）。

## 7. 目录

```
configs/        base.yaml（共享 recipe）+ 4 个 cell
segab/          config.py  utils.py  engine.py  metrics.py
  data/         voc.py（VOC/SBD、假数据集）transforms.py
  models/       backbone.py  context.py  decoder.py  segmentor.py
tools/          prepare_data.py  train.py  evaluate.py  profile_cost.py  aggregate.py  visualize.py
scripts/        run_ablation.sh
tests/          test_framework.py
report/         main.tex  refs.bib  （tables/ figures/ 由脚本生成）
```
