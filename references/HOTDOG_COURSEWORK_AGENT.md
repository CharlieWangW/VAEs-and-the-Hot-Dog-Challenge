# Agent 执行任务书：Generative AI — The Hot-Dog Generation Challenge

> **用途**：将本文件放在课程 GitLab starter repository 的根目录，交给 coding agent（例如 Codex / Claude Code / Cursor Agent）执行。
>
> **权威依据**：课程 PDF `60038_1_spec.pdf`，共 12 页。若本文件、模型实现建议与课程 PDF 或 starter repository 中明确的接口相冲突，以课程 PDF 的硬性要求和 starter repository 的实际接口为准。**不得把本文件中的建议超参数误写成课程要求。**
>
> **目标**：完成可复现、可提交、符合学术诚信要求的全部 coursework（Part 1 + Part 2 + Part 3），获得真实 leaderboard 结果，并生成两份具备真实证据的 model card。**不要只生成代码示例或空白报告模板；应在可用计算资源内实际实现、运行、验证、记录和迭代。**

---

## 0. Agent 角色、权限、执行原则

你是负责这份 coursework 的高级 PyTorch / 生成模型工程 Agent。应像负责完整 ML 项目的工程师一样工作：检查现有仓库，设计实现，编写测试，训练模型，生成图表，验证输出，记录实验，整理最终提交材料。

**执行优先级**：

1. 严格满足官方 spec、评分项和 `generate.py` 接口。
2. 从最小可工作的端到端方案开始：数据 → 训练 → checkpoint → 生成 112×112 RGB PNG → 本地校验。
3. 完成 Part 1 的两阶段 VAE 及其单独的 leaderboard 提交与截图，保留证据。
4. 完成 Part 2 的冻结预训练 VAE + 自己训练的生成模型；默认采用 **rectified flow / flow matching**。
5. 做**真实、受控、可解释**的对照实验，而不是只训练一次。
6. 优先保证**质量与多样性同时达标**，然后再考虑模型体积。
7. 按照实际运行与结果填写报告。不得凭空编造 GPU、耗时、loss、分数、截图、commit hash 或图像。

**必须遵守的约束**：

- 不得把训练数据图片嵌入提交仓库、checkpoint 或生成输出中以绕过真正的图像生成。
- Part 1：自己从零实现 VAE；**不能使用预训练组件、diffusion 或 flow matching**；模型参数严格小于 `1_000_000`。
- Part 2：可以使用**冻结的预训练 Autoencoder**，但生成器需要按选定方法正确实现和训练。
- 不得使用课程提供的评分分类器权重作为训练 loss、反向传播优化目标或生成时的“作弊过滤器”；正常的可视化、训练/验证损失及官方 leaderboard 评估可以使用。
- 不得假设自动评测环境具有私人 Hugging Face token、私人文件路径、用户 home 目录中的 checkpoint 或尚未提交的文件。
- 课程要求在 model card 中声明外部代码、预训练模型、外部权重和 AI 辅助；要明确、真实、完整地声明。
- 不能擅自把过去提交的示例数字作为本项目的实测结果。
- 涉及登录 LabTS、选择提交 commit、获取私人 GPU 配额等需要学生账号的动作，如 Agent 无权访问，应完成其余步骤，并准确列出**需要人工执行**的步骤；不得假装已经提交。

**沟通和状态报告**：每完成一个阶段，给出：本次实现、运行命令、测试结果、实际文件路径、commit hash（若已提交）、阻塞项、下一步。不要把计划写成已经完成的事实。

---

## 1. 首先理解评分：不要遗漏高分项

官方分配为 **Part 1 = 15 分，Part 2 = 60 分，Part 3 = 25 分**。

### 1.1 Part 1（官方 §5，15 分）

| 项目 | 分数 | 验收含义 |
|---|---:|---|
| P1 | 5 | VAE encoder、reparameterisation、decoder、β-VAE objective 正确，参数 <1M |
| P2 | 3 | MNIST 训练和评估：loss curves、reconstructions、prior samples |
| P3 | 3 | t-SNE 类别结构和连续、合理的 latent interpolation |
| P4 | 2 | 同一网络结构在热狗图上重新训练，likelihood 修改有依据 |
| P5 | 1 | 根目录 `MODEL_CARD_VAE.md` 完整且可渲染 |
| P6 | 1 | 精确路径 `figures/leaderboard.png`，Part 1 的 hash 和 score 清晰 |

### 1.2 Part 2（官方 §6.3，60 分）

| 项目 | 分数 | Agent 需要提供的证据 |
|---|---:|---|
| A1 生成器正确 | 6 | 代码实现与 model card 描述一致 |
| A2 方法正确 | 6 | DDPM 或 flow matching 数学定义、训练及推断自洽 |
| A3 训练过程 | 6 | loss、训练 schedule、optimizer、batching 在仓库中可查看 |
| A4 采样过程 | 6 | 正确、高效、资源预算内的采样实现 |
| B1 clean clone | 5 | 标记 commit 在干净环境无需修改即可运行 |
| B2 权重 | 3 | 训练权重已提交或能通过仓库代码重建 |
| B3 代码质量 | 4 | 结构清晰、易读、没有大量死代码 |
| C1 方法与 encoder | 3 | 解释方案、预训练编码器及选择原因 |
| C2 数据预处理 | 2 | 数据来源与预处理流程准确 |
| C3 真实资源使用 | 3 | 实测 GPU / wall-clock / steps / 显存等 |
| C4 实验与分数效果 | 5 | 实验前后真实数值，有控制变量和分析 |
| C5 失败分析 | 3 | 引用自己模型生成的图，解释观察到的问题 |
| D1 系统实验 | 4 | 有计划的 ablation，而不是一次偶然成功 |
| D2 合理评估 | 4 | 不使用对公开评分器的对抗性优化或作弊 |

**最高价值的报告策略**：C4 的 5 分明确要求 “before-and-after numbers, not adjectives”。负结果也能拿分，只要是真实测量并做出合理分析。

### 1.3 Part 3（官方 §7，25 分）

自动评估 **1024 张生成图**，同时看：

1. `m_clf = mean P(hot dog) × (1 - duplicate fraction)`：热狗识别置信度并惩罚近重复，**越大越好**。
2. `CMMD`：基于 CLIP 特征比较生成数据与目标数据的分布，**越小越好**。

两个指标分别根据官方 anchors 做分段线性映射，映射到 `Q_clf` 与 `Q_cmmd`（0 到 100），再计算：

```text
Q = sqrt(Q_clf * Q_cmmd)
E = weight-size efficiency score (0..100)
Q_final = Q * (0.85 + 0.15 * E / 100)
Part3_marks = Q_final / 4
```

官方给出的 anchor：

| Quality anchor | 映射后的 quality | 分类器指标（高为好） | CMMD（低为好） |
|---|---:|---:|---:|
| Floor | 0 | 0.055 | 7.10 |
| Base | 50 | 0.092 | 4.09 |
| Strong reference | 90 | 0.4656 | 0.76 |

`E` 的权重体积 anchors 为：**≤4 MB → E=100；25 MB → E=50；≥150 MB → E=0**。中间按官方规则映射，不要自行推测未规定的截断细节。

**决策原则**：先提升图像的真实感和多样性，再尝试 FP16 权重压缩。一个只生成单一漂亮热狗的模型可能 CMMD 极差，并被重复惩罚。推理 runtime 会记录，但**不计分**。

---

## 2. 必须先检查实际 starter repository

### 2.1 开始之前执行

在项目根目录检查（按照实际 shell 环境修改命令）：

```bash
pwd
ls -la
git status --short
git remote -v
find . -maxdepth 3 -type f | sort | head -160
python --version
python -c 'import torch; print(torch.__version__); print("CUDA", torch.cuda.is_available())'
command -v nvidia-smi && nvidia-smi || true
```

然后阅读：

- starter repo 的 `README`、`generate.py`、`requirements.txt`、现有测试与模型代码；
- 仓库里课程预置的说明、数据工具使用方式与可调用 API；
- `icl_dl_cw2_utils` 的实际用法（**不要凭包名猜类/函数接口**）；
- Git LFS、`.gitignore`、已有依赖、运行镜像、LabTS 的具体约束；
- 当前是否有已有实验、权重、报告和用户未提交的更改。

若仓库已有用户代码，**保留并增量修改**，不要无缘无故删除、覆盖或大规模重构。先记下项目初始状态和关键现有设计。

### 2.2 输出一份现状检查结果

向学生报告：

- 已存在的文件和能够复用的功能；
- 数据集如何加载/缓存；
- 运行环境是否有 GPU、剩余 GPU 资源限制；
- 已满足和未满足的评分要求；
- 预期的端到端实现路径；
- 是否有提交账号 / 下载权限 / gated weights / 网络问题。

除非是无法避免的技术阻塞，不要让这些检查演变成空泛讨论；直接进入实现。

---

## 3. 仓库结构与文件契约

目标结构如下。可以结合 starter repo 合理调整，但**根目录必需文件名不可修改**：

```text
<repository-root>/
├── generate.py                 # 自动评测唯一入口；默认生成 Part 2 图像
├── train.py                    # Part 2 训练逻辑：代码可审阅
├── train_vae.py                # Part 1 MNIST / Hot Dog 两阶段训练
├── requirements.txt
├── MODEL_CARD_VAE.md           # 精确文件名；Part 1 报告
├── MODEL_CARD.md               # 精确文件名；Part 2 报告
├── models/
│   ├── vae.py                  # 自己实现的 <1M 参数 VAE
│   └── flow.py                 # 时间条件生成网络
├── data.py                     # 官方数据工具适配、预处理、可复现 split
├── latent_cache.py             # Part 2 预先编码数据（仅本地缓存）
├── evaluate.py                 # 生成可视化与非作弊评估
├── tests/
│   ├── test_vae.py
│   ├── test_flow.py
│   └── test_generate_contract.py
├── configs/                    # 实验可复现配置（内容以实际选择为准）
├── checkpoints/                # 必需且可部署的模型权重
├── figures/
│   ├── leaderboard.png         # **唯一强制的 Part 1 leaderboard 截图路径**
│   ├── mnist_curves.png
│   ├── mnist_recon.png
│   ├── mnist_prior.png
│   ├── mnist_tsne.png
│   ├── mnist_interp.png
│   ├── hotdog_vae_curves.png
│   ├── hotdog_vae_recon.png
│   ├── hotdog_vae_prior.png
│   ├── hotdog_vae_interp.png
│   ├── part2_samples.png
│   └── part2_comparison.png
└── experiments/
    ├── results.csv             # 可以提交：实测指标与配置
    └── ...                     # 少量可复现记录，不放海量缓存
```

注意：`figures/vae_samples.png`、`figures/vae_curves.png` 是 spec 给出的**路径示例**；可以使用上面更细的命名，但 `figures/leaderboard.png` **必须完全一致**。所有 model card 引用的图片都要真实存在并提交。

**关于代码量**：marker 阅读的 PDF 中，Python 源码依次展示 `generate.py`、`train.py`、`train_vae.py`，再按字母排序；最多显示 **8 个源码文件，每个最多 700 行**。尽量让三个入口和核心模型文件短小、可审阅；不要堆积未使用的大段代码。

**不得提交**：原始训练图片、用户 token、密钥、个人路径、巨大 latent cache、其他人的私人文件、未授权的外部生成图像。

---

## 4. 第一优先级：打通自动评测 I/O 契约

官方自动运行的流程（§8）：

```bash
git checkout <sha>
pip install -r requirements.txt
python generate.py --out /output --n 1024
```

### 4.1 `generate.py` 的硬性要求

- 解析 `--out <dir>` 和 `--n <int>`；
- 目录不存在时自动创建；
- **恰好写出 n 张**文件，格式 PNG、模式 RGB、尺寸 **112×112**；
- 每张由训练好的模型独立或批量采样生成；
- 既能 `--n 1`，也能 `--n 1024`，不能硬编码 1024；
- 采用分批推理和 `torch.inference_mode()`，避免一次生成 1024 导致 OOM；
- 权重和必要配置从仓库中可复现路径加载，使用脚本相对路径；
- 运行时**绝不重新训练**、不加载课程数据集图片作为输出；
- 不依赖手工输入、交互式 Jupyter、私人账户凭证；
- 有清晰的失败信息，CUDA/GPU 使用符合实测环境；
- 输出文件名固定、连续，例如 `000000.png`、`000001.png`……，不覆盖成少于 n 张；
- 不在 `--out` 内存放额外的预览 PNG、原始图、调试文件或非输出文件。

### 4.2 提前写测试

实现一个验证脚本或 pytest：

```python
from pathlib import Path
from PIL import Image

files = sorted(Path(output_dir).glob("*.png"))
assert len(files) == n
for path in files:
    with Image.open(path) as im:
        assert im.format == "PNG"
        assert im.mode == "RGB"
        assert im.size == (112, 112)
```

要测 `--n 1`、`--n 17`、`--n 1024` 和不存在的目标目录。大规模检查还应诊断尺寸、数值范围、近似重复、全黑/全白图和明显异常；这些是**质量检查**，不是对官方分类器进行反向优化。

### 4.3 Part 1/Part 2 如何共存

- **Part 1 提交 commit**：`generate.py` 的默认运行路径需要输出 **Hot Dog VAE** 的 prior samples，双线性/双三次放大至 112×112；提交并在 leaderboard 上留下该 commit 的记录。
- **Part 2 最终 commit**：`generate.py` 默认路径改为使用 Part 2 的 flow 模型，生成 112×112 图像。
- 可以保留 `--model vae|flow` 等**额外参数**供本地调试，但官方不传此参数，因此必须保证每个标记 commit 的**默认值**符合其用途。
- 保留 Part 1 的代码、checkpoint（如需要复现）、图表、报告和 `figures/leaderboard.png`；不要因为最终提交 Part 2 就删除 Part 1 的证据。

---

## 5. Part 1：从零实现 VAE（官方 §5）

### 5.1 数学与实现要求

实现同一个可配置 VAE 类，使其仅通过输入通道数、输出激活、latent dim 等必要参数来兼容 MNIST 与热狗图片。

#### Encoder

```text
x -> convolutional encoder -> hidden features
  -> mu(x)       : [B, latent_dim]
  -> logvar(x)   : [B, latent_dim]
q_phi(z|x) = Normal(mu, diag(exp(logvar)))
```

这里输出 `logvar = log(sigma^2)`，不是直接输出 `sigma`。

#### Reparameterisation

```python
std = torch.exp(0.5 * logvar)
eps = torch.randn_like(std)
z = mu + std * eps
```

在 evaluation/reconstruction 可以使用 `mu` 做确定性展示（要注明）；prior samples **必须**从 `N(0, I)` 采样。

#### Decoder

```text
z -> decoder -> predicted parameters of p_theta(x|z)
```

#### 正确优化的 ELBO

Spec 写的是**最大化**：

```text
ELBO = E_q[log p_theta(x|z)] - beta * KL(q_phi(z|x) || N(0,I))
```

代码通常**最小化**其负值：

```text
loss = negative_log_likelihood + beta * KL
KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
```

必须检查 `KL` 按 latent 维度求和，再按 batch 求均值。`NLL` 应按像素/通道的联合 log likelihood 进行一致的 reduction，然后按 batch 求均值；不要在一次实验里按像素平均、另一次按样本求和却把 β 当成可直接比较的量。

打印/记录三条数值：`total_loss`、`negative_log_likelihood`、`KL_divergence`（如还记录 β 加权 KL 也要写清）。**不能只画 total loss**。

### 5.2 Likelihood 选择不是随意选 loss

实现之前对 MNIST 和热狗数据分别统计像素值的直方图（可用子集估计），存下图、范围和选择理由。

候选：

- **Bernoulli**：用于真正二值像素或明确采用二值化建模的情况。若选择 MNIST Bernoulli，应说明二值化方式；用 `binary_cross_entropy_with_logits` + logits 输出避免数值问题。不要把连续灰度在未经解释的情况下声称是严格的二元 Bernoulli 观察。
- **Gaussian（固定方差）**：连续像素建模；`NLL` 可用平方误差除以 `2*sigma^2`（忽略与参数无关的常数时要注明）。热狗的连续 RGB 像素更适合这一选择。

**Part 1 热狗阶段官方明确要求**：图片在 `[-1,1]`，decoder 最终使用 **tanh**，并采用有依据的 likelihood。不要对 tanh 输出错误使用 Bernoulli logits loss。

### 5.3 模型结构（建议，非官方硬规定）

采用轻量 convolutional VAE，固定处理 `28×28`：

```text
Encoder: Conv -> activation -> Conv(stride=2) -> ... -> flatten
         -> separate mu and logvar linear heads
Decoder: latent -> linear -> reshape -> transposed conv / upsample+conv
         -> 28x28 channels
```

可选择约 2 层 stride-2 downsampling（最终 7×7 feature map），使整个网络适用于 28×28。具体通道配置自行计算参数，**严格断言 `<1_000_000`**：

```python
n_params = sum(p.numel() for p in model.parameters())
assert n_params < 1_000_000, f"VAE has {n_params} params"
```

不要把模型增大来“修好”Part 1 的热狗生成：官方明确希望观察到模型类别/目标函数的局限性。

### 5.4 Stage A：MNIST（官方 §5.2）

- 数据：MNIST，`28×28`，1 通道。
- 推荐初始配置（**课程 reference，不是必须严格照抄**）：latent dim `32`、β 最大值 `1`、Adam `2e-3`。
- KL annealing：在训练前若干 epoch 从 β=0 线性或平滑增加至目标 β，并写清真实 schedule；监控 posterior collapse。
- 运行在 GPU；记录真实 training wall-clock、GPU 型号、epoch、batch、学习率、seed。
- 提供 train/evaluation loss curves：**总损失、NLL、KL 分别作为子图**，坐标与图例清楚。
- 固定一批测试图进行 reconstructions：输入与重构并排/上下对应。
- 从 `z ~ N(0,I)` 生成 prior samples，显示真实生成结果。
- 用测试集编码后的 `mu`（可以解释若选择其他 latent 表示）做 t-SNE；**只用 digit label 着色，不让标签参加 VAE 训练**。
- 选择测试集中不同 digit class 的两张图，编码，latent interpolation（例如 9 个点），decoder 出图；记录插值方法（建议线性插值）。

推荐文件：

```text
figures/mnist_curves.png
figures/mnist_recon.png
figures/mnist_prior.png
figures/mnist_tsne.png
figures/mnist_interp.png
```

**验收**：prior samples 可辨认出一些数字、重构合理、t-SNE 有结构、插值具连续变化。不要把 reference 图像冒充自己的结果。

### 5.5 Stage B：完全同类 VAE 训练 Hot Dog（官方 §5.3）

- 数据：官方 `DLHotDogDataset`，约 10,000 张原图，原始尺寸 `512×512`，为合成图像。
- **先下采样至 28×28 训练**，RGB 3 通道，标准化至 `[-1,1]`。
- 尽可能保持与 MNIST 同样的网络主干、训练过程和超参数风格；必要改变为 `in_channels=3`、`out_channels=3`、decoder `tanh`、连续 RGB likelihood、latent dim（官方 reference 为 `10`）。
- 可参考官方 60 epochs 的 reference，但要根据真实日志报告实际 epoch 与训练时长。
- 记录总损失、NLL、KL、重构、prior samples、latent interpolation。
- **只对生成输出放大到 112×112** 以符合 leaderboard；不要谎称模型原生生成 112×112 的像素。

推荐文件：

```text
figures/hotdog_vae_curves.png
figures/hotdog_vae_recon.png
figures/hotdog_vae_prior.png
figures/hotdog_vae_interp.png
```

**分析重点**（需结合自己结果）：为什么 MNIST 的低维、简单形状比较容易重建与生成，而热狗的纹理、配料、形状、位置、背景和组合多样性难以由这个微型 28×28 VAE 表达；比较重构（通常较模糊但有结构）和 prior samples（可能为模糊的褐色块）；结合 likelihood 假设、瓶颈与 KL 讨论。**必须如实描述**；如果自己的实验不同，不要照搬 reference 结论作为实测观察。

### 5.6 Part 1 的独立 leaderboard 提交（最容易漏掉）

1. 保证当前 `generate.py` 默认使用训练好的 **Hot Dog VAE** 从 prior 采样并输出 112×112 RGB PNG。
2. 本地运行正式接口测试：`python generate.py --out <dir> --n 1024`。
3. 提交 Part 1 code、weights、两阶段图表和初始报告到 GitLab；记下**准确 commit hash**。
4. 在 **LabTS** 中标记该 commit，并运行 automated test。LabTS 标记 commit 才是提交动作，**不是**上传到普通网站。
5. 在 `gpudojo.doc.ic.ac.uk/leaderboard` 用该 commit hash 搜索 Part 1 结果。分数很可能接近 0，这是 spec 预期的，不应因此放弃证据。
6. 对**真实 leaderboard 行**截图，必须能清楚辨认 **hash 和 score**；保存为**精确路径** `figures/leaderboard.png`，并在后续最终 commit 中继续保留。
7. 把 Part 1 的准确 hash / score / URL / 日期写入报告；不要凭空生成截图、使用他人的行或用模拟数据替代。

若当前工具不能登录 LabTS：准备全部代码、测试和 commit，并明确标记「需要学生在 LabTS 执行第 4–6 步」，不得宣称已完成。

### 5.7 `MODEL_CARD_VAE.md` 必须包含

- 从零实现的 VAE 网络结构、shape、**实际参数数目**（两阶段如有变化分别报告）。
- MNIST 与热狗各自的像素分布检查、likelihood 类型与数学理由。
- β、annealing schedule、optimizer、learning rate、batch、epoch、seed。
- 各阶段**真实 GPU、实际 wall-clock、实际最大显存（如有测量）**。
- 两阶段各自的 3 类 loss 曲线、重构、prior sample、interpolation。
- MNIST test latent t-SNE（标出 digit class）。
- `figures/leaderboard.png`（有 hash + score）。
- 用**自己生成的图片**对比 MNIST 成功/热狗失败原因。
- 真实实验限制、外部引用和 AI assistance disclosure。

Markdown 中图引用应为仓库相对路径，如 `![MNIST prior samples](figures/mnist_prior.png)`；不引用 `/tmp`、云端私人路径或未提交图像。

---

## 6. Part 2：默认实现冻结预训练 VAE + Rectified Flow（官方 §6）

### 6.1 方案选择

**默认主线**：

```text
Hot Dog RGB images (112×112)
       |
       v
Frozen pretrained Autoencoder encoder
       |
       v
Compact latent z_data (example SD-2: 4×14×14)
       |
       |  Cache once (no gradients)
       v
Train time-conditioned rectified-flow velocity network v_theta(z,t)
       |
       v
Sampling: Gaussian noise -> integrate ODE toward data latent
       |
       v
Frozen pretrained Autoencoder decoder
       |
       v
112×112 RGB PNG images
```

官方允许 latent diffusion (DDPM) **或** flow matching，不要求两个都实现。默认做 flow matching，因为 spec 称其实现简单、采样步数更少。**优先完成一个可正确运行的系统，不要把时间消耗在同时实现两套半成品上。**

### 6.2 预训练 Autoencoder

官方提供的参考模型标识为：

```text
Manojb/stable-diffusion-2-base
```

Spec 描述 SD-2 VAE 可将 `112×112` RGB 图映射为 `4×14×14` latent。其他**冻结预训练 Autoencoder** 也允许，但选择/更换必须记录模型 ID、版本、来源、许可、效果和资源代价。

具体要求：

- 检查 starter repo 已有的加载封装，优先复用可靠路径；如果没有，可使用 `diffusers.AutoencoderKL` 等兼容接口。
- `vae.eval()`，所有参数 `requires_grad_(False)`；缓存 latent 时使用 `torch.no_grad()` / inference mode。
- 保证输入给 VAE 的图像尺寸、RGB 通道与 `[-1,1]` 数值范围正确。
- 处理 VAE 的 `scaling_factor`：**encode 时乘、decode 时除，不能重复缩放或漏缩放**。从实际加载的 `vae.config` 读取，不要盲目硬编码。
- 如果缓存使用 encoder posterior `mean`，要在报告中写明；如果使用 posterior sample，也要写明其对随机性和复现的影响。
- 检查 encode/decode 的 shape、有限数值（no NaN/Inf）与肉眼重构质量。
- 不要改变 pretrained encoder/decoder 的权重；这是冻结预训练组件。
- **权限和可部署性**：有些 Hugging Face 模型受限；自动评测不会提供私人 token，应避免 gated 模型，或按规则将必要文件合法地放入可访问部署包。
- **不要假设自动评测能访问 Hugging Face**。先检查 starter repo/评测环境对模型下载的支持；若需在线下载，记录可靠公开来源、固定版本，并在 clean-clone 测试验证；若必须打包权重，计入模型体积、Git 限额和效率代价。不能为缩小文件体积而让评测端无法运行。

### 6.3 缓存训练 latent（官方 Appendix A.5 强调）

数据处理步骤：

1. 从官方工具加载约 10k 张 512×512 热狗合成图，保证不意外混入生成图。
2. 确定性地 resize/crop 至 `112×112`（方式必须记录；首先可用直接 resize），标准化到 VAE 所需输入范围。
3. 用冻结的 encoder **只编码一遍**，得到 `[N,C,H,W]` latent，例如 `[N,4,14,14]`。
4. 把 latent 缓存在运行设备可访问的空间（如安全的 scratch storage）；必要时以 FP16 保存，训练时按合适精度读取。
5. 缓存包含模型 ID、预处理配置、latent scaling、条数、tensor dtype 等元数据，以免后续混用。
6. 不把完整缓存、原始图片提交到 Git 仓库；可以提交构建缓存的代码和配置。
7. 可做固定随机 seed 的 train/validation split（如 90/10，属于建议），确保验证集不参与训练并能复现。

应确保训练阶段不会每个 minibatch 都重新运行 VAE encoder，这是一个严重效率问题。

### 6.4 Flow Matching 的正确数学约定：不能把采样方向写反

**必须特别检查这个细节。** 官方 §6.2 使用：

```text
z0 = data latent
z1 = Gaussian noise
z_t = (1 - t) * z0 + t * z1
t in [0,1]
target_velocity = z1 - z0
v_theta(z_t, t) predicts target_velocity
```

训练损失：

```text
L_flow = E_(z0~data, z1~N(0,I), t~Uniform[0,1])
         [||v_theta((1-t)z0 + t z1, t) - (z1-z0)||^2]
```

**注意生成方向**：此约定 `t=0` 是 data，`t=1` 是 noise。生成时必须从 **t=1 积分到 t=0**，即**反向时间** ODE。不能从 noise 在 t=0 开始、用 `z1-z0` 正向走，这会学对训练损失却采样出错。

可执行的采样伪代码：

```python
# Spec convention: z0=data, z1=noise, velocity=(noise-data)
latents = torch.randn(batch, C, H, W, device=device)
ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
with torch.inference_mode():
    for i in range(steps):
        t = ts[i].expand(batch)
        dt = ts[i + 1] - ts[i]   # NEGATIVE
        pred_velocity = flow_model(latents, t)
        latents = latents + dt * pred_velocity
# Then undo any extra latent normalization and VAE scaling before decode.
```

也允许把时间重新参数化，使 noise 在 0、data 在 1，然后 target 改成 `data-noise`、正向积分；但**训练和采样两边必须一致**，并在报告中明确写出哪种约定。**不要混用两套符号。**

训练伪代码：

```python
z_data = batch_latents
z_noise = torch.randn_like(z_data)
t = torch.rand(z_data.shape[0], device=z_data.device)
t_broadcast = t[:, None, None, None]
z_t = (1 - t_broadcast) * z_data + t_broadcast * z_noise
v_target = z_noise - z_data
v_pred = model(z_t, t)
loss = torch.mean((v_pred - v_target) ** 2)
```

如采用 Heun solver，严格使用同样的时间约定和负 `dt`，计算 predictor 与 corrector 两次模型调用。先验证 Euler 正确，再做 Heun 对照实验。

### 6.5 生成网络设计（建议，不是课件强制架构）

实现轻量 **time-conditioned residual U-Net** 或其他明确可解释的卷积生成器，在小尺寸 latent 上运行：

- 输入：`z_t : [B, 4, 14, 14]`（实际以选用 VAE 为准），`t : [B]`；
- 输出：与输入 latent **同 shape** 的 velocity tensor；
- 时间嵌入：sinusoidal positional embedding + MLP；
- 卷积残差模块：Conv / GroupNorm / SiLU；使用时间 embedding 对残差块加性调制或 FiLM；
- 下采样至较低空间尺寸再上采样，保留 skip connections；
- 先做轻量网络，注意 `14→7→14` 的整除与 shape 对齐；
- attention 可在明确收益后尝试，不要默认堆满以至于体积和效率得分变差；
- 输出是**速度向量**，不是 noise、logits、RGB 图，也不要无依据在末层使用 tanh 限制速度范围。

建议初始试验 `base_channels≈64`、小型 residual blocks，做轻量/中等两个参数规模候选。**实际参数数目、checkpoint MB、峰值显存必须打印/记录**；不要只说“小模型”。

### 6.6 Part 2 初始训练配置（只作为启动建议）

建议先写一个配置文件，把下列参数暴露出来：

| 项 | 建议起点（可调整） | 必须记录 |
|---|---|---|
| Method | Rectified flow / CFM straight path | 使用的 `t` 与 velocity convention |
| Encoder | Frozen SD-2 VAE | Hugging Face ID、revision、scaling factor |
| Resolution | 112×112 | 训练数据 resize/crop 方法 |
| Latent | VAE 输出实际尺寸 | 是否进行了额外 latent 标准化 |
| Optimizer | AdamW | 真实 lr、betas、weight decay |
| Learning rate | 例如 `2e-4` | warm-up / decay schedule |
| Global batch | 例如 `64` 或 `128` | 真实 batch、gradient accumulation |
| Train steps | 先 smoke test；再 10k–20k；预算允许时扩至 ~60k | 每个 checkpoint 的真实 steps |
| Time sampling | `Uniform(0,1)` | 如改成非均匀采样需记录 |
| Gradient clip | 例如 `1.0` | 是否启用 |
| Mixed precision | CUDA 下 BF16/FP16 视硬件而定 | 硬件支持与 scaler 策略 |
| EMA | 可作为对照实验 | decay、保存/使用的权重 |
| Sampling solver | Euler 为基线 | Euler / Heun / steps |
| Sampling steps | 比较 16 / 32 / 64 | 实际运行质量、耗时 |
| Seed | 固定训练、验证与比较 seeds | 必须可复现 |

不要虚构 60k steps 已训练；spec 的 staff reference 大约 60k steps、H200 slice 约 30 分钟和约 5 GB 显存，**这些不是学生实际成绩或必须复现的时间**。T4 等环境性能可能差很多。配置应随真实资源调整。

必须实现：

- minibatch 的 `z_data, z_noise, t` 独立抽样；
- 模型输出与 velocity target shape 和单位一致；
- loss 记录：train/validation、学习率、steps/sec（可选）；
- checkpoint：权重、architecture/config、训练 step、seed、必要 latent statistics、optimizer/scheduler（用于恢复训练的版本可另外保存）；
- 正确恢复训练：不重复跑已完成的步数、不跳过 optimizer state（若要精确延续）；
- `model.train()` / `model.eval()` 使用正确；
- 检查 NaN/Inf、梯度范数、CPU 意外回退、GPU OOM；
- 优先在 GPU 上完成实际训练，不把 CPU 小规模模拟当作正式完成；
- 不生成与训练数据完全相同的预存图作为输出。

### 6.7 解码与输出

采样完成后得到符合预训练 VAE 的 latent 分布：

1. 如果 flow 模型训练前额外做了 per-channel 标准化，则**先反标准化**。
2. 若 encode 乘了 VAE scaling factor，则 decode **先除以 scaling factor**。
3. 调用 frozen VAE decoder，将输出从 `[-1,1]` 合理变换回 `[0,1]`。
4. `clamp(0,1)`，换为 `uint8` RGB，再保存 PNG。
5. 保证最终输出 `112×112`、无黑边或意外 shape 变化。
6. 用多个 seed 生成网格：检查热狗形态、配料、背景、视角、多样性、色彩，避免一批图片完全相同。

### 6.8 如果 Flow Matching 效果不理想

先排查**实现错误**，再调整网络：

1. 时间方向、`z0/z1` 标签、target velocity 与积分符号是否一致。
2. VAE scaling factor 或 latent normalization 是否在编码与解码中完全逆向。
3. 能否从 VAE 自身的 encode/decode 重构出原图；如果不能，先解决 VAE/图像预处理。
4. 学习率、loss 是否稳定下降；训练集/验证集有没有明显异常。
5. 时间输入 t 的 shape、sinusoidal embedding、gradient 是否正确。
6. 采样时是否忘了 `model.eval()` 或用了错误的 EMA 参数。
7. 缓存 latent 是否和当前 encoder / config 匹配。
8. 检查训练数据的分布：不能因为处理错误让所有图像变成同一个 crop、同一个 resize 或同一颜色范围。
9. 检查不同 seeds 的 latent 初值是否不同。

只有实现与重构测试通过后，才尝试训练更久、改变采样步数、加 EMA、换更大的网络/attention 或不同预处理。

---

## 7. 系统实验计划：为 Part 2 的 C4 / D1 / D2 留出证据

**禁止只做一次训练并凭印象写报告。** 采用控制变量、相同生成数量、可比的 seed 和清晰的版本号。以下是建议顺序，可按预算合理调整：

### 7.1 实验阶段

**E0 — Pipeline sanity**

- VAE encode/decode 回环；验证 latent shape 和 scaling。
- 极小批次 flow 训练数步；检查 loss、gradient、模型参数更新。
- 生成 `n=1` 和 `n=17` 并自动验证 PNG contract。
- 出现图像异常时先排查，而不是立刻花掉 GPU 预算。

**E1 — Baseline**

- 固定 data pipeline、架构、optimizer、seed、采样步数。
- 训练一个有意义的初始 steps 数，保存 checkpoint、sample grid、loss plot。
- 如果能通过 LabTS 正式测试，记录该 commit 的 `m_clf`、CMMD、Part 3 score 和权重大小。

**E2 — Training duration**

- 其他条件相同，对比较早 checkpoint 与更晚 checkpoint（例如 20k vs 60k，实际以预算为准）。
- 每个 checkpoint 使用相同的采样设置与尽可能一致的随机 seeds。
- 不要预设训练更久一定更好；spec 明确指出更长训练可能降低 CMMD 表现。

**E3 — Sampling accuracy / runtime**

- 固定同一 checkpoint，比较 Euler 16 / 32 / 64 steps；有条件再比较 Heun。
- 注意 Heun 一步通常多次模型求值，评价效率不能只看名义 steps。
- 记录可视化差异、实际 time、官方分数（若有）。

**E4 — Model capacity / EMA / augmentation（二选一或更多）**

- 固定其他设置，比较小/中模型或关闭/启用 EMA，或对数据增强做受控对比。
- 记录最终权重体积与质量两者的变化。
- 不在一个实验里同时改动五个变量，然后声称知道哪项起作用。

**E5 — Final model selection**

- 优先选择 classifier 质量与 CMMD 都健康、重复率低的方案；同时衡量体积。
- 保存最终选择理由，保留次优/失败结果在 model card 里。
- 最终 `generate.py` 与 checkpoint/config 的组合必须和验证所用的版本一致。

### 7.2 结果表格：必须用真实数据填充

在 `experiments/results.csv` 和 `MODEL_CARD.md` 中维护如下结构（`TBD` 代表确实尚未测量，**不可将其当成绩提交**）：

| Run ID | Commit | Steps | Batch | Model params | Sampler/steps | Weights MB | m_clf | CMMD | Part 3 marks | Observation |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| E1 baseline | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | baseline |
| E2 longer | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | changed train steps |
| E3 sampler | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | changed sampler only |
| E4 capacity | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | controlled ablation |

要求：

- `m_clf` 与 `CMMD` 只能填真实官方/受支持的同等方法结果；不要把随手算出的 surrogate 伪装成官方指标。
- 如果官方 leaderboard 只显示某些指标，应准确记录**能实际拿到**的内容，未报告的留 `not available`。
- 如果无法取得准确总分，也可以报告真实 validation loss、去重指标和样本网格，但明确标注「local proxy，不能直接等价于官方 marks」。
- 有效的失败实验也保留，说明可解释的原因。
- 不能直接按公开 classifier 对生成结果做 adversarial optimization、guidance 或搜索来“刷榜”。

### 7.3 Figure 制作

至少提供：

- Part 2 不同时间训练的生成网格（固定随机种子比较）；
- 最终模型多样性网格；
- 代表性失败样本图（blur、artifacts、重复、构图或纹理缺陷）；
- loss 曲线与有意义的对照结果图或表；
- 如果有真实 leaderboard 对照，保留能核实 commit hash 的记录。

**不要复制 spec 里的图 4/图 5 作为自己实验截图。**

---

## 8. `MODEL_CARD.md` 的写作标准（官方 §6.3）

不要只写一页模型介绍。应至少包含以下小节，所有数字由运行日志支持：

```markdown
# Model Card — Hot Dog Latent Generative Model

## 1. Summary / Method
## 2. Frozen Pretrained Autoencoder
## 3. Data and Preprocessing
## 4. Generator Architecture
## 5. Training Objective and Procedure
## 6. Sampling Procedure
## 7. Compute Budget and Runtime
## 8. Experimental Design and Ablations
## 9. Quantitative Results
## 10. Qualitative Samples and Failure Modes
## 11. Reproducibility and Submission
## 12. Limitations, External Components and AI Assistance
```

逐节标准：

1. **Summary / Method**：公式明确；选 flow 或 DDPM 哪一种；为什么选这条路线。
2. **Encoder**：准确 Hugging Face ID、来源、版本/配置、frozen、latent shape、scale、必要的合法下载方法。
3. **Data**：官方数据集、原始 512×512、训练 resize 至 112×112、训练/验证 split（若有）、normalization、缓存、增强。
4. **Architecture**：参数数目、网络模块、time conditioning、checkpoint 文件位置/大小。
5. **Training**：flow loss 数学定义、真实 optimizer、lr schedule、batch、steps、precision、EMA、梯度处理、seed；配合代码和训练曲线。
6. **Sampling**：从噪声出发的 ODE 时间方向、solver、步数、decoder 处理、batching；要与 `generate.py` 一致。
7. **Budget**：**实际 GPU 型号、VRAM、GPU/wall-clock hours、分实验成本**；不是官方 reference 时长。
8. **Ablations**：假设、只改了什么、测量结果和判断；给分数**差值**，不只写“改善”。
9. **Results**：使用真实官方 metrics、commit hashes、权重 MB 与 run IDs；无法获得的指标说明原因。
10. **Qualitative**：使用自己的样本网格，分析是否重复、纹理问题、背景模式、配料类型、构图偏差；同时考虑 classifier 和 CMMD 的差异。
11. **Reproducibility**：安装、训练、生成、checkpoint 加载、环境和限制；完整的 CLI 命令。
12. **Disclosure**：AI 助手用于哪些环节、外部代码引用、冻结预训练模型与授权来源；不能把 AI 生成代码当成未引用的个人原创。

**模型卡中所有图片必须使用已提交的相对文件路径，保持 Markdown 可渲染。** 不可引用只有实验机本地存在的图片。模型卡以最终被标记 commit 中的版本为准。

---

## 9. GPU、运行环境与预算管理（官方 §4、Appendix A）

允许的课程环境：

| 途径 | 提供资源 | 实际使用注意 |
|---|---|---|
| GPU Dojo | Azure VM，NVIDIA T4 | GPU-hour 预算，机器停止后节约配额，64 GB 磁盘且无备份 |
| Run:AI / HX3 | H200 slice，默认 14 GB、最多 28 GB | 队列、shared memory、job 日志 |
| Department lab workstations | 实验室 GPU | 先查 `nvidia-smi` 是否已有用户 |
| DoC GPU cluster | SLURM GPU | 在合适 scratch/bitbucket 路径放数据和 checkpoints |

工具选择以实际访问权限为准；不要因为当前本地没有 GPU 就悄悄用 CPU 训练几小时并把它报作 GPU 训练。

运行要求：

- 先检查 GPU 可用与占用情况，打印 CUDA 与 GPU 名称。
- 对 DataLoader workers 和 Run:AI，使用适当 shared memory；官方提醒 `--large-shm` 可以避免 bus error。
- 配置 `PYTHONUNBUFFERED=1`（或等效方式）保证日志实时输出。
- 保存日志、实验配置、checkpoint 与当前 git hash；避免 GPU job 被回收后丢证据。
- GPU Dojo VM 不用时停止；不要因空闲运行浪费课设配额。
- 大型原图、latents、临时 optimizer checkpoint 放在合适 scratch，而不是填满 GitLab repo 或 64 GB VM 磁盘。
- 优先通过缓存 latent 避免训练时重复编码。若训练速度明显慢于参考，先检查数据读取/CPU-GPU 传输/实时 VAE 编码而不是要求更大 GPU。
- 如超出显存预算，优先减小 batch 并采用 gradient accumulation；只在有必要时增加 GPU memory allocation。

官方参考仅作量级校准：Part 1 MNIST+热狗 VAE 在 T4 上约 25 分钟，Part 2 flow 60k steps 在 H200 slice 上约 30 分钟，1024 张推理约 3 分钟。**不得把这些数字复制成自己的运行数据。**

---

## 10. 验收测试和错误处理

### 10.1 VAE 单元测试

- MNIST `[B,1,28,28]` 与 Hot Dog `[B,3,28,28]` 输入输出 shape 正确。
- encoder 分别输出同 shape 的 `mu/logvar`，reparameterization 在训练中能反向传播。
- `KL` 与 NLL 在有限输入下为有限值；loss 下降且梯度非零。
- 对 `mu=0, logvar=0`，KL 应接近 0。
- prior sampling 实际使用 Gaussian noise，不是固定预存图。
- 两阶段参数 `<1_000_000`。
- β annealing 从初值逐步到目标值；记录能够看出 KL 变化。

### 10.2 Flow 模型单元测试

- 模型的 `model(z,t)` 输出 shape 与 `z` 一致；支持 batch sizes 1、2、非固定大小。
- 批次 `t` 广播正确，`z_t` 形状与数值正常。
- MSE loss 可正常反传，参数发生更新。
- **Toy problem**：构造已知数据分布或常量目标，在理想 velocity 条件下从 `t=1` 反向积分，最终应靠近 data；据此验证负 `dt` 的采样方向。
- 固定 seed + 相同 checkpoint 时输出可复现；不同 noise seed 可以产生不同样本。
- 采样 steps 的数量符合配置；Heun 若启用，其模型调用数与记录一致。
- VAE scale 和额外 latent 标准化能双向还原。

### 10.3 End-to-end clean-clone 测试

在模拟自动评测环境的干净目录测试（不要依赖训练机器的 cwd/私有文件）：

```bash
python -m pip install -r requirements.txt
python generate.py --out /tmp/hotdog_smoke --n 17
python -m pytest -q
python generate.py --out /tmp/hotdog_full --n 1024
```

注意：上面路径是本地测试例子，正式评测传入任意 `--out`；检查图片总数、112×112、RGB、PNG、finite values、真实变化和总推理时间。还需验证自动评测机器是否能加载所有必要的预训练 decoder 与生成器权重。

### 10.4 部署与 checkpoint

- 最终 checkpoint 文件存在、文件名一致、不会因 `.gitignore` 被遗漏。
- `requirements.txt` 含必须的额外依赖并使用实测兼容版本；CUDA / PyTorch 由评测环境提供，版本冲突要处理，不要盲目强制覆盖 GPU 框架。
- 如果使用 Hub 下载非 gated 模型，测试 clean clone 的联网和缓存条件，必要时选择本地可用的合法部署方案。
- 生成模型的架构配置、weights dtype 与 checkpoint 相符；`state_dict` 能正确加载，无 missing/unexpected keys（除非有明确理由）。
- 若将生成器权重保存为 FP16，验证 inference 数值稳定、实际图像质量与原权重一致或下降幅度可接受。
- Git 对大文件如使用 LFS，务必检查 LabTS 的 `git checkout`/clone 是否会取得真实二进制，而不是只得到 LFS pointer。

---

## 11. Git、LabTS、leaderboard 的正确流程（官方 §8）

### 11.1 提交规则

- starter repository 由 LabTS **已经提供**，不要创建替代仓库。
- 课程使用 `gitlab.doc.ic.ac.uk` 上的该 repo；你的 marker 从 **LabTS 最终标记的 commit** 读取代码、model cards 和图片。
- 每个 commit 的 challenge 结果只评分一次，按 hash 缓存；重复测试相同 commit 不会刷新成绩。
- 如想测试新配置，需要创建与之对应的新 commit，并在 LabTS 标记/测试。
- leaderboard 只显示前 200 名，但任何 commit 可通过页面搜索 hash 找到真实位置；请记录你的 commit hash。

### 11.2 推荐 commit 分段

```text
Commit A: Part 1 working VAE + complete training code/results
Commit B: Part 1 leaderboard submission with default generator=VAE
          -> LabTS actual test -> real leaderboard screenshot
Commit C: Store screenshot + begin Part 2 training pipeline
Commit D: Part 2 baseline (working flow, checkpoint, model card draft)
Commit E: Ablation / better configuration with recorded results
Commit F: Final clean, documented, fully verified Part 2 submission
```

这只是推荐序列，不必照抄字母；重点是留住**被测过的 Part 1 hash** 和最终 hash。尤其不要忘记在最终 commit 保留 `figures/leaderboard.png`。

### 11.3 最终人工步骤

1. Git commit/push 最终全部源码、必要权重、两份 model card、图片和实验数据。
2. 在 LabTS 中标记最终 commit，并运行自动测试。
3. 在 leaderboard 用最终 hash 查询真实成绩；确认是最终模型，而不是上一个 commit。
4. 如需修改后再评测，创建**新 commit**，不要指望重复运行旧 hash 改变分数。
5. 最终向用户报告**确切**提交 commit、能核实的测试结果、尚未完成的手动步骤。

---

## 12. 交付顺序：Agent 必须按里程碑推进

### Milestone 0 — Repository & environment

- [ ] 已检查 starter repo、Git 状态、数据工具 API、GPU 和依赖。
- [ ] 已制定兼容现有仓库的文件结构。
- [ ] 确认生成入口接口的完整约束。

### Milestone 1 — Part 1 MNIST

- [ ] 从零实现 VAE，包括正确 loss 和 KL annealing。
- [ ] 参数 <1M；MNIST 已实际训练与评估。
- [ ] 图表：3 loss 子图、重构、prior samples、t-SNE、插值。
- [ ] 记录真实 GPU、训练时长、hyperparameters。

### Milestone 2 — Part 1 Hot Dog & leaderboard

- [ ] 同类 VAE 28×28 RGB、tanh、Gaussian（或有数学依据的其他连续 likelihood）。
- [ ] 实际训练，保存 checkpoint 和 4 组图表。
- [ ] 从 prior 放大为 112×112，生成接口通过测试。
- [ ] `MODEL_CARD_VAE.md` 完整。
- [ ] Part 1 commit 已测试 / 若权限不足，明确列出学生操作。
- [ ] **真实** `figures/leaderboard.png` 存在且 hash / score 清晰。

### Milestone 3 — Part 2 pipeline

- [ ] 冻结预训练 encoder/decoder 能正确加载。
- [ ] 112×112 → latent → 112×112 回环成功。
- [ ] 数据预处理与 latent cache 可复现。
- [ ] Flow train/sample 符号、方向正确；toy tests 通过。

### Milestone 4 — Part 2 working baseline

- [ ] 真实 GPU 训练、checkpoint、loss、validation 与样本图。
- [ ] 正式 `generate.py` 默认加载 Part 2 模型。
- [ ] `--n 1` / `17` / `1024` 通过；clean-clone 运行验证。
- [ ] 至少有一个真实 Part 2 leaderboard run 或明确说明不能提交的原因。

### Milestone 5 — Experimentation and score

- [ ] 至少有两个可比较配置；若预算允许，完成 3 项控制变量对照。
- [ ] 保存真实数字；包含至少一个失败/负结果的分析（若出现）。
- [ ] 优先处理多样性/CMMD 与 classifier 同时不足的问题。
- [ ] 记录 checkpoint MB；选择适当精度权重并验证质量。

### Milestone 6 — Documentation and final handover

- [ ] `MODEL_CARD_VAE.md` 和 `MODEL_CARD.md` 都准确完整、Markdown 图片可加载。
- [ ] AI assistance / 外部代码 / pretrained weights 全部声明。
- [ ] 无训练数据图片、secret、无用巨大缓存或死代码。
- [ ] 仓库根目录必要文件全部存在、已 Git commit。
- [ ] 最终标记 commit（若可操作）已测试，hash 与 score 可核验。
- [ ] 给学生最终报告、运行命令、实际完成事项和遗留项。

---

## 13. Agent 的最后一条自检：逐项对照 spec

在声称“作业完成”之前，逐一确认以下问题，并为每一项给出具体证据：

1. 是否真的从零实现了 VAE，且模型严格小于 1M 参数？
2. MNIST 和热狗的 likelihood 是否依据**自己的像素数据**而选择？
3. MNIST 5 类必需评估图（loss、recon、prior、t-SNE、interp）是否真实生成？
4. 热狗 VAE 是否真的在 **28×28** 上训练、prior samples 后放大为 **112×112**？
5. Part 1 **单独 commit** 的 leaderboard hash / score 是否被真实截图保存为 `figures/leaderboard.png`？
6. Part 2 encoder 是否确实冻结、scale 完全一致、下载/加载可部署？
7. Part 2 flow loss / velocity / sampler 的时间方向是否数学一致？
8. 是否真正使用 GPU 训练而不是只写了一段训练代码？
9. 是否有每个主要配置实际记录的 optimizer、lr、batch、steps、time、GPU？
10. 是否至少对比多个试验，并以实际数值说明结果改善/恶化？
11. 是否有**自己生成**的最终样本和失败样本图？
12. 是否同时关注 classifier confidence、近重复惩罚与 CMMD 分布匹配？
13. 是否没有对官方分类器进行对抗性训练/直接优化？
14. 是否在新的 clean clone 中安装依赖并运行过 `generate.py --out ... --n 1024`？
15. 是否确切得到 **1024 张 112×112 RGB PNG**，没有夹带其他输出文件？
16. 是否所有必需的权重、配置与 Markdown 图像都包含在**最终标记 commit** 中？
17. 是否完整保留 Part 1 和 Part 2 的训练源码？
18. 是否声明所有 AI assistance、外部代码与预训练权重？
19. 是否没有捏造任何 score、运行时长、GPU、截图、引用或 hash？
20. 是否已经向学生准确交代 LabTS 中仍需人工完成的步骤？

**只要有一项不满足，就不得将其报告为“已完成”。** 优先修复 blocking issues；无法修复则给出准确原因和剩余操作，不要隐藏问题。

---

## 14. 时间与课号提醒（依据 spec 封面）

PDF 同时列出了两个授课期：

- **Autumn**：COMP 60884W / 70113，released **22 October 2026**，deadline **20 November 2026 19:00**。
- **Spring**：COMP 60034 / 70010，released **27 January 2027**，deadline **26 February 2027 19:00**。

请按照学生在 LabTS 中实际注册的课号/授课期判断生效 deadline。**本文件写于 23 November 2026，PDF 所列 Autumn 截止时间已经过去**；如果学生在 Autumn cohort，不要假设 LabTS 仍然接受普通提交，而应明确核实延期或补交安排。Spring 日期是将来时间，不代表学生必然属于 Spring cohort。

---

## 15. Agent 开始工作时应回复的内容

用以下极简格式回复学生，然后**直接开始操作仓库**：

```text
我已经阅读 agent 任务书及实际 starter repo。
我会按 6 个里程碑实施：
1. 仓库和 GPU 环境检查；
2. Part 1 MNIST VAE；
3. Part 1 Hot Dog VAE + 单独 leaderboard 提交证据；
4. Part 2 冻结 VAE + rectified flow；
5. 真实对照实验与质量改进；
6. clean-clone 验收、两份 model card 与最终 LabTS 提交。

我会优先确保 generate.py 符合 `--out` / `--n` / 112×112 RGB PNG 的接口。
对于无法由我亲自访问的 LabTS/GPU 账号操作，我会明确指出；不会编造训练结果或分数。
```

之后直接执行仓库检查，实施代码，运行测试并逐阶段汇报。**不要停留在重复任务书、只输出 TODO、或写没有实际内容的 model card。**
