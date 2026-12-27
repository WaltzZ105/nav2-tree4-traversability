# NAV2 Tree4 r2 · SimpleVLN 视觉历史与通行性热图

在单机四卡上训练 Qwen3.5-4B 导航模型。使用 [SimpleVLN Stage 1](https://github.com/simplevln/SimpleVLN/tree/0216a1aa2d78e5f093595265d28bd90b29e0c87e) 的视觉历史采样和提示词，在 [ms-swift Megatron SFT](https://github.com/modelscope/ms-swift/tree/5ef0daa3d34d2c6a3f2ac705f0a58a67e0f13da2) 里接入 NAV2 的四步决策、512 个极坐标查询、热图头和动作头。输入含导航指令和 RGB 图像，不输入历史动作或 chunk ID。

## 给接手训练的人和 AI

目标是从 [Qwen3.5-4B 基座](https://huggingface.co/Qwen/Qwen3.5-4B) 重新训练一次。使用 **2026-12-20 原树 + 本仓库专用通行性增量**。保留视觉历史和原始专家多峰热图。排除后采的 81,712 条纠偏、调参版 batch 128、旧的空指令导航标签和旧 CFG 差值公式。不要加载其他实验的训练断点。

| 输入 | 应取版本 | 操作 |
|---|---|---|
| R2R + RxR 训练原树 | [20261220 原包](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220/tree/4f505ea9dcaff6b22b6efb592eeaec257de04f00) | 173.81 GB，含原始 RGB、历史图、导航标签、五组采样表。已有同版解包数据可复用 |
| **新增通行性标签** | [HF 固定版本](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-traversability-20261227/tree/78f18262fb61ca8d91ad0f4bae6d1acf47de4973) | 342,220 字节，公开免登录。执行 `python fetch_labels.py`，无需重新回放 |
| 快测面板 | [独立 eval128](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225) | 128 条 R2R-CE val_unseen，4 个场景，仅供验证。见第 5 节 |

1. 首次部署依次做第 1、2、3 节。已有原树的机器只需拉取新增标签，先确认原索引和缓存适配。
2. 需要按验证 SR 选 best，先按第 5 节准备模拟器和面板，跑 4 条小测试，再按第 4 节启动。默认入口不会自行安装模拟器或占用额外 GPU。
3. 只用一台机器的四张空闲卡，固定每卡 8 × 4 × 累积 10，名义全局 320，共 9,039 步。沿用原公开四卡交接版的微批划分。不要静默改 batch、换卡数、改采样顺序或因显存不足跳过样本。
4. **本版已做 CPU 及数据验证，未做四卡训练或真实闭环验收。** 通过下列三步短测再开始全量。实测数字、标签冲突、复核方法见 [VALIDATION.md](VALIDATION.md)。

### 监督与选点

每个位置只前向一次。第 1 到 9,038 步，每步 288 条保留指令、32 条置空。末步 137 条导航、15 条通行性，另 168 条为零损失补位。整轮共 2,892,312 个真实位置，其中 289,231 个空指令位置。只替换任务字符串，当前图、历史图、系统提示及占位符保持一致。模型参数共享，不增设第三个预测头。

```text
loss = 0.9 × navigation_BCE + 0.1 × traversability_BCE + action_CE
```

- 有指令时用原树热图，正项权重 10，逐样本平均 512 格。动作只监督原热值 > 0.30 的格子，先平均四位置，再按全局动作格数归一化。
- 空指令时只学局部通行性，正项权重 1。逐行平均有效格，再按全局有效空指令行数归一化。零半径和未知格被屏蔽。空指令行不产生动作梯度。全局分母跨四卡及全部累积微批，每次更新都核验抽取位置、原始行号与置空标志。
- 推理先以有指令热图最高格解出 121 个合法串中最可能的一个。原决定在零半径格、包含 S 或纯转向时直接保留。其余决策复用同一份视觉特征，用空任务指令做第二次语言主干前向。只在半径大于零、含 F 且不含 S 的候选中，比较 `logsigmoid(H_nav) + λ × logsigmoid(H_trav)`。默认 λ=1，相当于两项 sigmoid 分数相乘。并列优先原格。动作始终取自有指令分支，λ=0 时跳过第二次前向。推理无需几何标签。

## 1. 环境

目标机器是 Linux x86_64、单机 4 × A800 80 GB。目标软件栈使用 Python 3.12、PyTorch 2.9.1+cu130 和 CUDA 13。建议准备本地 NVMe、128 GB 以上内存、至少 1.5 TB 可用空间和 450 万以上可用 inode。Docker 请预留足够共享内存，例如 `--shm-size=32g`。用 `df -h`、`df -i` 和 `nvidia-smi` 检查资源。

| 用途 | 空间 |
|---|---:|
| HF 压缩包 1,263 个 | 173.81 GB |
| 压缩包及解包后文件合计预算 | 约 500 GB |
| 全量历史特征 | 804.32 GB，约 749.08 GiB |
| 权重、环境、断点、日志、临时文件 | 建议另留 100 GB 以上 |

先安装 git、编译工具、Python 3.12 venv、libzstd、ffmpeg 和 util-linux。需要可用的 CUDA 编译器、匹配的 NVIDIA 驱动与 cuDNN 开发环境。在训练服务器上执行以下命令。

```bash
git clone https://github.com/WaltzZ105/nav2-tree4-traversability.git
cd nav2-tree4-traversability
sha256sum -c SHA256SUMS
python3.12 -m venv robotwin
source robotwin/bin/activate
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
bash install.sh
```

安装脚本把两个固定提交放进 `third_party/`，安装 [依赖](requirements.txt)，再运行单元测试。Transformer Engine 可能需要本机编译。已有匹配环境时，可以复用环境和上述两个固定提交，设置 `SIMPLEVLN_ROOT` 指向 SimpleVLN 并把 ms-swift 源码根目录放入 `PYTHONPATH`。

## 2. 下载或复用数据

先在浏览器打开 [数据页](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2-simplevln-20261220)，使用自己的 HF 账号确认访问条款。在训练服务器用同一个账号登录。将以下路径换成自己的绝对路径，重新开终端后也要设置这些变量并激活环境。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NAV2_SNAPSHOT=/mnt/nvme/tree4-snapshot
export NAV2_DATA=/mnt/nvme/tree4-data
export NAV2_MODEL=/mnt/nvme/Qwen3.5-4B
export NAV2_WORK=/mnt/nvme/tree4-work
export NAV2_RUN_ROOT=/mnt/persistent/tree4-traversability/experiment-01
umask 077
export NAV2_EVAL=0
# 仅在缺少原树和模型时执行下面两行
hf auth login
bash download.sh
```

[download.sh](download.sh) 固定数据版本 `4f505ea9dcaff6b22b6efb592eeaec257de04f00`，检查完成标记和 SHA256，执行快照自己的 `unpack.py`，再下载模型。下载中断后重跑相同命令。解包时会写入本地图片路径，建议直接解到最终位置。

如果同事已经提供完整解包数据和模型，可以跳过登录和下载。请设置上面几个路径，确认有以下文件。仅有下载的分包时请在快照目录运行 `sha256sum -c SHA256SUMS` 和 `python unpack.py --out "$NAV2_DATA"`。

```text
$NAV2_DATA/
  nav2-tree4-20261220-r2/READY.json
  nav2-tree4-20261220-r2/reader_protocol.json
  nav2-tree4-20261220-r2/grid/query_ids_512.npy
  nav2-tree4-q512-b320-1220/runs/mild/batches_source8.npy
  nav2-simplevln-tree4-prep-1220/cache/tree4.jsonl
  nav2-simplevln-tree4-prep-1220/observations/rgb/
$NAV2_MODEL/
  config.json
  tokenizer.json
  preprocessor_config.json
  model.safetensors.index.json
  model-*.safetensors
```

**复用原包时仍要执行以下命令。** 如果原包只读，可把 NAV2_TRAVERSAL 指向其他可写文件。新实验的 NAV2_RUN_ROOT 必须为独立、可写的容器外私有持久目录。NAV2_WORK 放视觉索引和缓存，可指向同版原树缓存的父目录。不要指向正在被其他任务写入的目录。

```bash
export NAV2_TRAVERSAL="$NAV2_RUN_ROOT/passability-v1.npz"
mkdir -p "$NAV2_RUN_ROOT"
python fetch_labels.py
# 应打印 PASS、289231 draws、9176 patterns
```

新下载时 download.sh 已把标签放在 NAV2_DATA。可以保持 NAV2_TRAVERSAL 未设置，直接执行 `python fetch_labels.py` 核验。哈希不符时程序报错，不用全零标签替代。

## 3. 先用真实数据跑三步

下面一组命令在子 shell 中执行，退出时自动清除测试参数。会读取全量包中的真实图像与标签，只为前三步、尾批及占位行建小索引和约 1.34 GB 特征。需要四张空闲 GPU。

```bash
(
  set -euo pipefail
  export NAV2_SMOKE=1 NAV2_EVAL=0
  mkdir -p "$NAV2_RUN_ROOT/smoke"
  bash run.sh test
  bash run.sh index
  bash run.sh check
  bash run.sh cache
  bash run.sh verify
  NAV2_SMOKE_STEPS=2 bash run.sh train 2>&1 | tee -a "$NAV2_RUN_ROOT/smoke/train.log"
  NAV2_SMOKE_STEPS=3 bash run.sh resume 2>&1 | tee -a "$NAV2_RUN_ROOT/smoke/resume.log"
)
```

- `check` 用真实样本核验历史前缀、训练和推理的图像占位符及网格、最后一批的监督掩码。正常输出包含 2、5、9 张图的三行 `PASS`。
- `cache` 分四卡提取冻结视觉特征，分片写入并记录校验值。`verify` 会逐个读取特征文件并核对 SHA256。
- `train` 和 `resume` 用与正式训练相同的学习率日程。第二个进程应从 `step 2 cursor 640` 启动，结束出现 `TREE4 FINISHED 3 cursor 960`。查看 `head_and_adapter_updates` 确认双头、投影及 LoRA 都有更新。
- 小测试输出在 `$NAV2_RUN_ROOT/smoke/run-m8/`，正式输出在 `$NAV2_RUN_ROOT/full/run/`。独立实验换一个空的 NAV2_RUN_ROOT。同一实验恢复时复用原值。

## 4. 全量训练

正式方案每 400 步和末步跑固定面板。先做第 5 节，设置 `NAV2_EVAL=1`。如果模拟器暂未准备好，可显式设置 0，只训练和保存，之后逐份补测。运行以下命令前确认小测试通过、数据目录固定、四张卡可用。

```bash
(
  set -euo pipefail
  export NAV2_SMOKE=0
  export NAV2_EVAL=1
  mkdir -p "$NAV2_WORK/full" "$NAV2_RUN_ROOT/full"
  git rev-parse HEAD > "$NAV2_RUN_ROOT/full/revision.txt"
  git archive HEAD > "$NAV2_RUN_ROOT/full/code.tar"
  python -m pip list > "$NAV2_RUN_ROOT/full/packages.txt"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$NAV2_RUN_ROOT/full/hardware.csv"
  cp "$NAV2_DATA/nav2-tree4-q512-b320-1220/runs/mild/batches_source8.npy" "$NAV2_RUN_ROOT/full/"
  cp "${NAV2_TRAVERSAL:-$NAV2_DATA/passability-v1.npz}" "$NAV2_RUN_ROOT/full/"
  bash run.sh index
  bash run.sh check
  bash run.sh cache 2>&1 | tee -a "$NAV2_RUN_ROOT/full/cache.log"
  bash run.sh train 2>&1 | tee -a "$NAV2_RUN_ROOT/full/train.log"
)
```

全量索引应显示 `2892312 3960505 3405525`，依次是决策记录数、图像总数和做历史缓存的图像数。特征提取中断时重跑 `bash run.sh cache` 会跳过匹配的完整分片。首次生成时逐分片写 SHA256，后续启动检查基座指纹、索引指纹、分片大小和修改时间。怀疑存储损坏时执行 `NAV2_SMOKE=0 bash run.sh verify`，会读取全部 804 GB。

**训练配置** 固定全局 batch 320，每卡 8 × 4 卡 × 累积 10，9,039 步，最后一批 152 条有效记录和 168 个零损失占位。日志中核对 `TREE4 STEP` 的 `micro`、`dp`、`accumulation` 和 `global_batch`。显存不足直接报错，不自动降档。保存点为 400、800、…、8,800 和 9,039 步。

```text
$NAV2_RUN_ROOT/full/run/resume.pt                   最近一次可恢复断点
$NAV2_RUN_ROOT/full/run/checkpoint-400/nav2.pt     推理用双头、投影和 LoRA
$NAV2_RUN_ROOT/full/run/swift/                     ms-swift 运行参数和日志
```

恢复训练时保持数据、基座、采样表、卡数和配置一致，并重新设置第 2 节的环境变量。

```bash
set -o pipefail
NAV2_SMOKE=0 bash run.sh resume 2>&1 | tee -a "$NAV2_RUN_ROOT/full/train.log"
```

目录中另存上一版 `previous.pt`。每次恢复前备份本次日志和父断点信息。断点里保存了优化器、学习率调度器、可训练参数、采样位置和每张卡的随机状态。只从自己生成的可信 `resume.pt` 恢复。若第一次保存前退出，重新执行 `train`。推理快照不包含冻结的 Qwen 基座，也不适用于恢复训练。

## 5. 评测与选权重

### 5.1 正式训练前准备固定 128 条

在[验证数据页](https://huggingface.co/datasets/WaltzZ105/nav2-tree4-r2r-eval128-20261225)确认条款，使用自己的 HF 登录。训练数据和验证场景要分别取得访问权限。已有相同的 Habitat 0.2.4 headless 环境及面板时，复用现有路径。新装需 conda、Git、可用的 EGL 和 Linux 驱动。模拟器环境和训练环境分开。

```bash
# 新装时指定尚不存在的绝对路径。下面命令均在本仓库根目录执行
export SIM_HOME=/mnt/nvme/nav2-simulator
bash install_sim.sh "$SIM_HOME"
source "$SIM_HOME/use-sim.sh"
export NAV2_EVAL_SCENES=/mnt/nvme/nav2-eval128
export NAV2_EVAL_EPISODES="$NAV2_EVAL_SCENES/val_unseen.json.gz"
python panel_data.py "$NAV2_EVAL_SCENES"
bash run.sh evaluate "$NAV2_RUN_ROOT/smoke/run-m8/checkpoint-3/nav2.pt" --limit 4 --lam 1
export NAV2_EVAL=1
```

已有全量场景与标注的用户可改用 `python panel_data.py "$NAV2_EVAL_SCENES" --episodes /path/to/val_unseen.json.gz --scenes /path/to/scene_datasets`。目标目录应使用空的新路径。该命令校验并创建 128 条子集。评测需要的解释器变量为 NAV2_SIM_PYTHON、NAV2_SIM_PYTHONPATH 和 NAV2_SIM_LD_LIBRARY_PATH，重新开终端后再次 source 环境文件。

### 5.2 快测和最佳模型

第 4 节在线模式先写断点，四卡同步等待评测完成。每 400 步一次，加上末步 9,039，共 **23** 个候选。每条上限 300 个基本动作，执行 STOP 且距目标严格小于 3 m 算成功。单独评测建议在训练结束后执行，以免争抢显存。评测失败时保留断点，修复环境后单独补测并恢复训练。

```bash
RUN="$NAV2_RUN_ROOT/full/run"
python selection.py "$RUN" --lam 1
# 只对输出 missing 中已有 checkpoint 的步数补测，例如
# bash run.sh evaluate "$RUN/checkpoint-400/nav2.pt" --lam 1
```

选择结果在 `$RUN/selection-lambda1.json`。训练中 `complete=false` 只表示阶段性 best。按成功条数、SPL、较早步数依次选优。只接受完整 128 条、协议匹配且权重哈希一致的结果。重测同一步保留最早一份匹配记录。保存所有候选，4 条小测试和全量评测均不参与选优。

### 5.3 比较同一权重的 λ=0 和 λ=1

```bash
RUN="$NAV2_RUN_ROOT/full/run"
BEST=$(python -c 'import sys,json; d=json.load(open(sys.argv[1])); assert d["complete"]; print(d["best"]["checkpoint"])' "$RUN/selection-lambda1.json")
bash run.sh evaluate "$RUN/$BEST" --lam 0
# 同一步 λ=1 已在 128 条选优中测过，直接读取对应 summary.json
```

每份结果写入权重旁独立的 `eval-*/summary.json`，逐路线和逐决策记录在 `rollouts_*/`。查看 sr、spl、collisions_per_100F、entered、stop_given_reached、early_stop、change_per_mobile 与 mean_decision_seconds。分数按 0 到 1 表示。λ=0 衡量新训练权重的有指令分支，不能替代旧版 CFG 权重。快测参与选优，报告全量时需注明这 128 条属于 val_unseen 子集。

**全量复核** 需要另备有权使用的 R2R-CE val_unseen 完整标注和 11 个场景。上限 400 步，动作前目标距离连续超过 25 次完全不变时，按照原完整评测规则强制 STOP。这一规则使用模拟器真值，只用于复现实验评测，模型选格不读取目标距离。单列 stop_overrides 和 success_with_override，避免误认为模型主动停车。快测没有这个规则。

```bash
(
  set -euo pipefail
  export NAV2_EVAL_EPISODES=/path/to/full/val_unseen.json.gz
  export NAV2_EVAL_SCENES=/path/to/full/scene_datasets
  for lam in 0 1; do
    bash run.sh evaluate "$RUN/$BEST" --full --lam "$lam"
  done
)
```

## 6. 方法和实现位置

| 组件 | 固定设计 | 代码 |
|---|---|---|
| 视觉输入 | 水平视角 90°，640 × 480。按已执行的基本动作采样至多 8 张历史图，首帧重复一次，当前图另计。线上保留最近 200 帧 | [memory.py](training/memory.py)、[index_data.py](index_data.py) |
| 历史压缩 | 冻结视觉编码器，合并后以 FP32 做二维自适应均值池化，BF16 存储。所采历史最近 4 张各 48 个 token，其余各 12 个，当前图在线保留 300 个，总计最多 540 个。池化会损失空间细节 | [visual_tokens.py](visual_tokens.py)、[cache_features.py](cache_features.py) |
| 导航头 | 隐藏维度 2,560，两层八头 decoder，FFN 5,120，512 个极坐标查询。40 个 rank 8、alpha 16 的 LoRA，投影与双头用 FP32 | [adapter.py](training/megatron/adapter.py)、[tree4_head.py](training/tree4_head.py) |
| 导航监督 | 高斯软热图使用正项权重 10 的逐点 BCE。热值大于 0.30 的格子用 121 种合法串的逐位置边缘分布做四步软标签 CE。两项各用本次全局有效数量归一化 | [tree4_labels.py](training/tree4_labels.py)、[trainer](training/megatron/nav2_megatron_trainer.py) |
| 采样与优化 | 固定 source8 表，完整批五组配额 40/104/80/80/16，不二次洗牌。AdamW，峰值学习率 6e-5，预热 30 步，余弦衰减，权重衰减 0.01，梯度裁剪 1，前 12 层重算 | [run.sh](run.sh)、[train.py](train.py) |
| 通行性 | 固定抽取位置，三态几何热图，掩码 BCE，空指令不监督动作 | [traversal.py](training/traversal.py)、[tree4_batch.py](training/tree4_batch.py)、[tree4_head.py](training/tree4_head.py) |
| 执行 | 只重排移动候选。每格按联合对数概率选择合法四步串。F 前进 0.25 m，L/R 各转 15°，S 停止。每步采集 RGB，四步后重决策 | [eval_server.py](eval_server.py)、[eval_runner.py](eval_runner.py) |

训练预算按固定采样表计算，允许重复抽样。第一帧以外的历史观测根据树上的精确动作前缀索引。数据保留 254 张全黑中间图，读取器不会擅自换样。视觉缓存与模型绑定，换模型后请用新工作目录重建。上游各项目与数据沿用各自的使用条款。

原图和导航数据仅供符合条款的非商业学术研究。请阅读 [Matterport3D 条款](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf)及各数据页说明。不要把场景、训练数据、权重、登录凭据或原始日志提交到公开仓库。
