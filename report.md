# Omni 模型训练与微调方法调研（2025–2026）

> 调研对象：以「文本 + 图像 + 音频 + 视频输入，文本 + 语音输出」为核心的全模态（omni-modal）大模型。覆盖 14 个有公开训练细节的模型/技术报告，以及 ms-swift、LLaMA-Factory、MiniCPM-o 官方微调脚本。所有训练超参、数据量、阶段划分均取自论文正文或官方仓库；论文未报告的项写「未报告」，不做推测。

---

## 摘要：十条判断

1. **主流 omni 训练是「渐进式模态注入」，不是一次性联合训练。** 除 Qwen3-Omni 在早期文本预训练就混入多模态数据外，Baichuan-Omni-1.5、VITA-1.5、Ola、MiniCPM-o 4.5 都采用「先视觉、再音频、最后联合」的分阶段路线。分阶段不是为了省算力，而是为了隔离模态冲突。

2. **阶段一几乎都冻结 LLM，只训 adapter（或 adapter + encoder）。** Qwen2.5-Omni、Qwen3-Omni、Baichuan-Omni-1.5、Kimi-Audio、Step-Audio 2、MiniCPM-o 4.5 的第一阶段都冻结主干。Qwen3-Omni 还明确放弃「encoder + adapter 联合训练」的旧做法，理由是冻结 LLM 时 encoder 会去补偿 LLM 的能力缺口，反而损害感知能力。

3. **「不退化」的关键是文本数据占比。** Qwen3-Omni 的 2T 预训练里文本 0.57T、音频 0.77T、图像 0.82T；Baichuan-Omni-1.5 的图像阶段纯文本占 40%；GLM-4-Voice 固定 30% 文本采样；Kimi-Audio 以 1:7:1:1:1:1:2 的任务权重预训练。文本不是「顺便保留」，而是防止语言能力被多模态梯度冲掉的锚。

4. **语音生成是独立的一条训练流水线。** Qwen2.5-Omni 的 Talker 训 3 阶段（上下文续写 → DPO → 多说话人指令微调）；Qwen3-Omni 的 Talker 训 4 阶段（大规模语音 → CPT + 长上下文 → 多语 DPO → 说话人微调）。理解与生成分开训，是 2025–2026 最稳定的工程解法。

5. **单码本 vs 多码本是一条真实的分叉。** GLM-4-Voice 用 12.5 Hz 单码本、175 bps，架构改动最小；Qwen3-Omni 转向多码本 + MTP（多 token 预测）残差码本，Code2Wav 用轻量 ConvNet 取代 DiT，首包延迟理论值 234 ms。单码本简单但音质上限低，多码本音质好但训练与解码复杂。

6. **微调友好度主要由架构决定。** Phi-4-Multimodal 把 LLM 完全冻结、只挂模态专用 LoRA（视觉 370M + 音频 460M），是「加模态不掉文本能力」的最干净证据；反过来，全参微调 omni 模型最容易出现灾难性遗忘，官方脚本通常建议冻结 vision tower、只训 LoRA 或部分模块。

7. **LoRA 在 omni 上，rank 不是第一变量。** ms-swift 的 omni SFT 示例里 rank=8、alpha=32、`target_modules=all-linear`，但同时要求 `freeze_vit=true`、`freeze_aligner=true`。真正决定成败的是「冻哪些模块」和「数据是否覆盖目标模态」，而不是把 rank 从 8 调到 64。

8. **数据格式已经收敛。** 训练侧统一为 ChatML（Qwen 系）或 messages JSON（LLaMA-Factory / MiniCPM-o）；多模态占位符 `<image>`、`<video>`、`<audio>` 决定特征插入位置；音频输出需要单独的开关（ms-swift 的 `ENABLE_AUDIO_OUTPUT`）。

9. **评估口径不统一是最大坑。** WER/CER、主观音质、副语言（情绪/韵律）、端到端延迟必须分开报；把 ASR 的 WER 当作「omni 能力」、把 TTS 的 MOS 当作「理解能力」，都会得出错误结论。

10. **2026 的方向是「全双工 + 流式 + 端到端可微」。** MiniCPM-o 4.5 把全部可学习组件（编码器 → LLM → 语音 token 解码器，约 9B）做成 token 级可微连接，用 Omni-Flow 把输入输出对齐到同一时间轴；Qwen3-Omni 把音频输入输出都压到 12.5 Hz、用 MTP + ConvNet 做流式。训练方法的重心正从「堆阶段」转向「时间对齐与流式监督」。

---

## 第一章 范围与方法

### 1.1 什么算 omni

本报告采用工程定义：**同一个模型 checkpoint 同时接受文本、图像、音频、视频（含音轨）输入，并至少能输出文本与语音**。只做「图像 + 文本」的是多模态 LLM（MLLM），只做「音频 + 文本」的是音频 LLM（LALM），都不算 omni。按这个口径，GPT-4o、Gemini 属于闭源 omni；开源侧的代表是 Qwen2.5-Omni / Qwen3-Omni、MiniCPM-o、Baichuan-Omni-1.5、VITA-1.5、Step-Audio 2、GLM-4-Voice、Kimi-Audio、Moshi、LLaMA-Omni 系列、Ola、Ming-Omni、Phi-4-Multimodal。

### 1.2 选样与证据等级

本报告选了 14 个有公开训练章节的模型/报告，按证据强度分三档：

| 档位 | 含义 | 本报告中的例子 |
|---|---|---|
| A 档 | 论文给出阶段划分、数据量、学习率、冻结策略 | Qwen2.5-Omni、Qwen3-Omni、Baichuan-Omni-1.5、Step-Audio 2、Kimi-Audio、Moshi、Phi-4-Multimodal、LLaMA-Omni 1/2、GLM-4-Voice、VITA-1.5、Ola |
| B 档 | 论文给出阶段划分与部分超参，细节在附录/仓库 | MiniCPM-o 4.5、Ming-Omni |
| C 档 | 只有架构与定性描述，训练细节未公开 | 闭源模型（GPT-4o、Gemini），本报告只在对比时提及，不作为训练配方依据 |

### 1.3 口径声明

- 所有 token 数、小时数、学习率、batch size、阶段数均取自论文正文；论文写「约」的保留「约」。
- 「未报告」表示论文没有给出该数字，不代表作者没做。
- 不同论文的「阶段」编号不统一（有的把 SFT 算第 4 阶段，有的算后训练第 1 阶段），本报告按**功能**统一命名：模态对齐 → 联合预训练 → 长上下文 → 后训练（SFT/蒸馏/RL/音色）。
- 本报告不比较「谁最强」：评测集、解码配置、裁判模型都不同，跨论文排名没有可比性。

---

## 第二章 架构骨架：训练视角

### 2.1 四件套

几乎所有开源 omni 都能拆成四个可训练部件：

```
输入侧：模态编码器（vision encoder / audio encoder） → 适配器（projector / adaptor） → LLM 主干
输出侧：文本头（LLM 自带） + 语音生成头（Talker / speech decoder / audio head） → 声码器（vocoder / flow matching / DiT）
```

训练方法的所有差异，本质上是在回答四个问题：

1. **编码器冻不冻？** 冻 → 省算力、保预训练表征；不冻 → 适配下游分布，但容易漂移。
2. **适配器怎么训？** 先单独对齐（caption/ASR），再联合；Qwen3-Omni 明确反对 encoder+adapter 同时训。
3. **LLM 什么时候解冻？** 主流是阶段一冻结、阶段二全解冻；Phi-4 则全程冻结。
4. **语音头怎么训？** 独立流水线：先学「文本→语音 token」的单调映射，再用偏好优化稳定，最后做说话人微调。

### 2.2 三条架构路线

| 路线 | 代表 | 训练含义 |
|---|---|---|
| **Thinker–Talker 双流** | Qwen2.5-Omni、Qwen3-Omni | 理解（Thinker）与语音生成（Talker）解耦，Talker 吃 Thinker 的隐状态；两套训练目标、两套数据配比，可以分别调 |
| **单流交错** | Moshi、GLM-4-Voice、MiniCPM-o 4.5（Omni-Flow） | 文本 token 与语音 token 在同一序列里按时间交错，一个 next-token 目标覆盖两种模态；训练简单，但要做延迟模式/时间对齐监督 |
| **冻结 LLM + 模态 LoRA** | Phi-4-Multimodal | LLM 完全不动，每个模态挂一套 LoRA + 路由器；加模态不影响文本能力，代价是 LoRA 容量与路由设计 |

### 2.3 Token rate 决定训练成本

音频的 token rate 是 omni 训练里最容易被低估的变量。1 小时音频在不同编码器下的 token 数：

| 模型/编码器 | 帧率 | 1 小时 token 数（约） | 备注 |
|---|---|---|---|
| Whisper-large-v3（Qwen2.5-Omni） | 25 Hz（40 ms/帧） | 90,000 | 128 通道 mel，25 ms 窗、10 ms  hop |
| Qwen3-Omni AuT | 12.5 Hz | 45,000 | 20M 小时监督音频从零训，0.6B |
| GLM-4-Voice tokenizer | 12.5 Hz | 45,000 | 单码本，175 bps |
| Kimi-Audio | 12.5 Hz | 45,000 | 语义 token + 连续声学特征双轨 |
| Step-Audio 2 | 12.5 Hz | 45,000 | 编码器 25 Hz，adaptor 2× 下采样 |
| MiniCPM-o 4.5 | 10 Hz | 36,000 | Whisper Medium 50 tokens/s，MLP 5× 压缩 |
| Phi-4-Multimodal | 12.5 Hz（80 ms） | 45,000 | 750 tokens/分钟 |
| Moshi Mimi | 12.5 Hz × 8 码本 | 360,000（8 层合计） | RVQ 8 层，层级 Transformer 逐层预测 |

**结论**：把音频帧率从 25 Hz 降到 12.5 Hz，序列长度直接减半；多码本会把「每帧 token 数」乘上码本层数，但换来音质。训练侧的长音频能力，首先受限于这个乘积，而不是 GPU 显存。

### 2.4 为什么「阶段」比「架构」更值得抄

同一代架构（编码器 + 适配器 + LLM + 语音头）在不同论文里差距最大的不是结构图，而是：

- 阶段一用多少数据、冻哪些参数；
- 阶段二的数据配比（文本占多少）；
- 长上下文阶段把序列从 8k 拉到 32k/64k 的时机；
- 语音头是「先 ICL 再 DPO」还是「直接 SFT」。

这些配方在论文里通常写在 3–4 页的训练章节，但对复现的影响大于任何一层网络结构。

---

## 第三章 预训练：渐进式模态注入

### 3.1 阶段一：模态对齐（冻结 LLM）

这一阶段的目标不是「教会模型任务」，而是「把新模态投影到 LLM 已经理解的语义空间」。共同做法：

| 模型 | 冻结范围 | 可训练部分 | 数据 | 学习率 |
|---|---|---|---|---|
| Qwen2.5-Omni | LLM | 视觉/音频 encoder + adapter（先 adapter 再 encoder） | audio-text、image-text 对 | 未报告 |
| Qwen3-Omni | LLM | encoder + adapter 分开训 | audio-text、image-text 对 | 未报告 |
| Baichuan-Omni-1.5（图像 S1） | LLM + vision encoder | visual projector | LAION-5B 等 caption | 1e-3 |
| Baichuan-Omni-1.5（音频 S1） | LLM + 视觉 + audio tokenizer | audio embedding + audio head | ASR/TTS/INTLV/ITTS | 1e-4 |
| Step-Audio 2 | audio encoder + LLM | adaptor | 100B ASR tokens | 1e-4 → 2e-5 |
| Kimi-Audio | Whisper 特征提取器（前 20% token） | 其余 | 多任务预训练 | 2e-5 → 2e-6 |
| MiniCPM-o 4.5（语音预训练） | 预训练组件（Whisper + MiniCPM-V 4.5） | audio projector、LLM-to-speech projector、speech decoder | 大规模语音 | 未报告 |
| VITA-1.5（Stage 1.1） | 除 visual adapter 外全部 | visual adapter | 20% caption | 未报告 |

**Qwen3-Omni 的反例最有价值**：它明确写「我们放弃了 encoder 与 adapter 在冻结 LLM 下联合训练的做法，因为这让 encoder 去补偿冻结 LLM 的局限，导致感知能力退化」。这句话是阶段一设计的核心判据：**对齐阶段只应该学「翻译」，不应该学「补偿」**。

### 3.2 阶段二：联合预训练（解冻全部）

解冻之后，数据配比成为主变量。可查到的配方：

| 模型 | 阶段二数据量 | 配比/构成 | 序列长度 | 学习率 |
|---|---|---|---|---|
| Qwen2.5-Omni | 800B 图像/视频 + 300B 音频 + 100B 视频含音频 | 混合多模态 + 纯文本 | 8,192 | 未报告 |
| Qwen3-Omni | 约 2T：文本 0.57T、音频 0.77T、图像 0.82T、视频 0.05T、视频-音频 0.05T | 单模态 + 跨模态混合 | 8,192 | 未报告 |
| Baichuan-Omni-1.5（音频 S2） | 887k 小时语音-文本 | 音频 0.2 / 图像 0.4 / 纯文本 0.4 | 未报告 | 1e-5 |
| GLM-4-Voice | 1T tokens | 固定 30% 文本；455B 语音-文本交错、31B 纯语音、11B ASR+TTS、10T 文本（0.03 epoch） | 8,192 | 6e-5 → 6e-6 |
| Step-Audio 2（主预训练） | 800B tokens | 文本 400B；ASR 42B、TTS 120B、S2T 8B、T2S 30B、S2T 续写 5B、话语级交错 45B、S2S 对话 150B | 16,384 | 2e-5 |
| Kimi-Audio | 585B audio + 585B text tokens，1 epoch | 任务权重 1:7:1:1:1:1:2 | 未报告 | 2e-5 → 2e-6 |

**读法**：文本占比从 20%（Baichuan 音频阶段）到 50%（Step-Audio 2 主预训练 400/800B）不等，但没有任何一个成功配方把文本压到 10% 以下。Qwen3-Omni 的受控实验进一步给出三条结论：

1. 早期文本预训练就混入多模态数据，可以让语言能力不退化；
2. 加入文本能显著提升视觉与音频表现；
3. 反过来，加入视觉或音频**没有**带来可测量的语言能力提升——所以文本必须单独保量。

### 3.3 阶段三：长上下文

| 模型 | 序列长度变化 | 数据 |
|---|---|---|
| Qwen2.5-Omni | 8,192 → 32,768 | 长音频、长视频 |
| Qwen3-Omni | 8,192 → 32,768 | 提高长音频/长视频比例 |
| Baichuan-Omni-1.5 | → 64k | 长语音、长视频流；视频 1 fps、最多 32 帧、单帧最大 560×1120 |
| Kimi-Audio | 未报告（SFT 支持 30 分钟音频） | 长音频 |

长上下文阶段不是「把序列拉长再训一遍」：Qwen3-Omni 同时提高长音频/长视频在数据里的比例，否则模型只会用长序列装短样本，学不到长程依赖。

### 3.4 阶段四：退火/冷却

Step-Audio 2 在 800B 主预训练后，再用 200B 高质量文本+音频做 cooldown（24.6B、12.4B、2.4B、3.6B 等音频 token 分项）。这一步的作用与 LLM 预训练的退火一致：用高质量、低噪声数据把学习率与数据分布收窄，为后训练做准备。多数论文不单独写这一阶段，但它是「预训练最后 10% 决定后训练起点」的典型做法。

### 3.5 数据从哪里来

omni 预训练数据基本是四类拼起来的：

1. **真实配对数据**：ASR（语音-转写）、TTS（文本-语音）、图像-文本、视频-文本。
2. **交错语料**：把文本语料用 TTS 合成语音，按句子/段落与原文交错（GLM-4-Voice 的 455B 语音-文本交错；Step-Audio 2 的话语级交错续写）。作用是让模型学会「同一语义在两种模态间切换」，而不是只做翻译任务。
3. **无监督语音**：700k 小时（GLM-4-Voice）、数百万小时（MiniCPM-o 4.5）、20M 小时监督音频（Qwen3-Omni AuT）。无监督数据用来覆盖说话人、口音、环境声，但会带来标签噪声。
4. **合成对话**：LLaMA-Omni 的 InstructS2S-200K（用 Llama-3-70B 改写指令、生成口语化回复，再用 TTS 合成）；LLaMA-Omni 2 扩展到 200K 多轮对话（Poisson(λ=2) 采样轮数，1–5 轮）。

**合成数据的代价**：TTS 合成语音缺少真实副语言（情绪、停顿、口音），所以论文普遍在合成数据之外再混真实语音；Qwen2.5-Omni 的 Talker 预训练数据含标签噪声与发音错误，直接导致幻觉，才需要后面的 DPO/RL 阶段来稳。

### 3.6 配比的三条经验

1. **文本 ≥ 20%，最好 30–50%**：低于 20% 时语言能力开始掉（Baichuan 音频阶段用 40% 文本是为了「保语言」，不是「学语言」）。
2. **音频与图像不要同时从零引入**：Baichuan、VITA、Ola 都是先视觉后音频；同时引入会出现「模态冲突」——语音特征与视觉特征差异过大，梯度互相干扰。
3. **长音频比例要单独调**：Kimi-Audio 的 SFT 对 ASR 数据跑 2–4 epoch，对长音频任务单独加权；Qwen3-Omni 在 S3 才提高长音频比例。

---

## 第四章 后训练：SFT → 蒸馏 → RL → 音色

omni 的后训练必须分成两条线看：**理解线（Thinker）** 与 **生成线（Talker / speech decoder）**。两条线的数据、目标函数、阶段数都不同。

### 4.1 Thinker 的后训练

| 模型 | 阶段 | 方法 | 数据 |
|---|---|---|---|
| Qwen2.5-Omni | 1 段 | 指令微调（ChatML） | 纯文本对话、视觉对话、音频对话、混合模态对话 |
| Qwen3-Omni | 3 段 | ① 轻量 SFT ② 强到弱蒸馏（off-policy + on-policy KL） ③ GSPO | ChatML 四类对话；蒸馏教师 Qwen3-32B / Qwen3-235B-A22B；奖励 = 规则奖励（数学/代码/指令遵循）+ 模型奖励（LLM-as-judge，Qwen3 / Qwen2.5-VL） |
| Baichuan-Omni-1.5 | 4.1 / 4.2 | SFT 冻结 audio head 做理解；再只开 audio head + audio embedding 做语音生成 | 约 17M 多模态指令对 |
| MiniCPM-o 4.5 | SFT 两段 + RL | 大规模指令微调 → 高质量人工标注精调 → RL（长度奖励 + 通用奖励模型） | 多模态指令数据；RL 前 480 步不加长度奖励 |

**Qwen3-Omni 的「强到弱蒸馏」值得单独记**：先 off-policy（教师生成回复，学生学），再 on-policy（学生自己采样，学生 logits 对齐教师 logits，最小化 KL）。这是把大模型的多模态推理能力压进 30B-A3B 的关键步骤，也是 2026 年 omni 后训练里最「LLM 化」的一段。

### 4.2 Talker 的后训练：omni 独有的四阶段

语音生成头不能直接跟 Thinker 一起 SFT，否则文本监督会把语音 token 的分布带偏。主流做法是独立训：

| 阶段 | Qwen2.5-Omni（3 段） | Qwen3-Omni（4 段） | 目的 |
|---|---|---|---|
| 1 | 上下文续写（ICL）：用多模态上下文 + 语音回复做 next-token | 数亿条多模态上下文语音，建立「多模态表示 → 语音」的单调映射 | 学会「接着往下说」 |
| 2 | DPO：用 WER + 标点停顿错误率排序 good/bad 语音 | CPT：高质量数据 + 长上下文训练，缓解第一阶段噪声导致的幻觉 | 稳、准、不 hallucinate |
| 3 | 多说话人指令微调：指定音色、提升自然度与可控性 | 多语偏好对 DPO：提升多语种泛化与系统稳定性 | 音色可控 |
| 4 | — | 说话人微调：绑定特定音色，精修自然度/表现力/可控性 | 产品级音色 |

**为什么第 1 阶段是「续写」而不是「翻译」**：Qwen2.5-Omni 明确写 Talker 学的是「从语义表示到语音的单调映射」，同时用 timbre disentanglement（音色解耦）防止模型把特定声音与罕见文本模式绑定。换句话说，第 1 阶段学的是「怎么说」，不是「说什么」。

**DPO 的奖励怎么来**：Qwen2.5-Omni 用 WER 与标点停顿错误率给样本排序，构造 (x, y_w, y_l) 三元组；Qwen3-Omni 从多语语音样本构造偏好对。这比人工听感标注便宜，且直接优化「可懂度」。

### 4.3 蒸馏：把大 omni 压小

Qwen3-Omni 的 Thinker 蒸馏是 omni 里少见的完整配方：

- **Off-policy**：教师模型（Qwen3-32B / Qwen3-235B-A22B）生成回复，学生做 response distillation，先获得基础推理能力；
- **On-policy**：学生基于采样 prompt 自己生成，再最小化学生与教师 logits 的 KL；
- 蒸馏后再用 GSPO 做 RL，奖励分规则与模型两类。

这条「SFT → 蒸馏 → RL」的顺序与纯文本 LLM 的后训练已经对齐，说明 omni 的后训练正在收敛到 LLM 的成熟范式。

### 4.4 RL 与偏好优化：四种用法

| 模型 | 算法 | 用途 | 关键数字 |
|---|---|---|---|
| Qwen2.5-Omni | DPO | Talker 语音稳定性 | 奖励 = WER + 标点停顿错误率 |
| Qwen3-Omni | GSPO | 多模态综合能力（文本/图像/视频/音频） | 规则奖励 + LLM-as-judge |
| Step-Audio 2 | PPO ×2 + GRPO | ① 限制思考长度 ② 学习偏好打分 ③ 提升音频感知 | PPO 60 iter（actor 1e-6 / critic 2.5e-6，global batch 64）→ 120 iter → GRPO 400 iter |
| MiniCPM-o 4.5 | RL（自定义奖励） | 推理能力 + 抑制幻觉 + 长度控制 | 前 480 步不加长度奖励；长度奖励过猛会拖慢甚至降低准确率 |

**Step-Audio 2 的两段 PPO 很有代表性**：第一段用二值奖励限制「思考序列」长度（既不能空也不能过长），第二段换成学出来的偏好模型，最后用 GRPO 做音频感知。它解决的是 omni 特有的问题——**推理链在语音场景里不能太长**，否则实时性崩掉。

### 4.5 说话人微调（Speaker Fine-Tuning）

Qwen2.5-Omni 与 Qwen3-Omni 都把「说话人微调」作为 Talker 的最后一步：在基础模型上继续训，让 Talker 采用特定音色，同时精修自然度、表现力、可控性。这是「零样本音色克隆」之外的另一种产品化路径——不是让模型从参考音频里学音色，而是把某个音色直接训进权重。

工程上要注意：说话人微调的数据量通常很小（单说话人高质量录音），学习率要低、步数要少，否则会把前面学到的多说话人能力覆盖掉。Kimi-Audio 的 audio detokenizer 也是同样的三段式：大规模预训练 → 动态 chunk 微调（0.5–3 s）→ 单说话人高质量录音微调。

### 4.6 口语化数据构造：被低估的一步

LLaMA-Omni 的 InstructS2S-200K 给出了一套可复用的构造流程：

1. **指令改写**：加填充词（hey / so / uh / um）、把数字转成口语形式、把长指令改短；用 Llama-3-70B-Instruct 执行。
2. **回复改写**：去掉括号、有序列表等 TTS 不可合成的元素；把长回复改短；用同一个 LLM 执行。
3. **语音合成**：把改写后的指令与回复分别 TTS，形成 `<语音指令, 文本回复, 语音回复>` 三元组。

LLaMA-Omni 2 进一步把单轮扩展成多轮：每段对话轮数从 Poisson(λ=2) 采样并截断到 1–5，用 Llama-3.3-70B-Instruct 逐轮生成，再用 fish-speech-1.5 合成语音（指令侧多音色、回复侧固定音色）。

**教训**：直接把文本 SFT 数据拿去做语音 SFT，会得到「书面语朗读」而不是「对话」。口语化改写是语音交互数据的第一步，不是可选项。

---

## 第五章 微调实战：从全参到 LoRA

### 5.1 先分清四类微调目标

| 目标 | 典型需求 | 推荐策略 | 数据量级 |
|---|---|---|---|
| **能力增强** | 让模型在新领域（医疗、法律、方言）听懂/说好 | LoRA + 冻结 vision/aligner；必要时解冻 LLM | 1k–100k 条 |
| **任务适配** | ASR 转写、音频分类、语音翻译 | 冻结 LLM，只训 adapter/head；或小 rank LoRA | 1k–50k 条 |
| **新模态/新语言** | 加一种语言、加一种输入模态 | 全参或大 rank LoRA + 模态对齐阶段 | 100k–1M 条 |
| **音色/风格** | 绑定特定说话人、情绪风格 | 只训 Talker/speech decoder（冻结 Thinker） | 数百–数千条 |

### 5.2 冻结策略矩阵

| 策略 | 可训练参数 | 适用 | 风险 |
|---|---|---|---|
| **全参** | 全部 | 数据充足、追求上限 | 灾难性遗忘；显存高；小数据必过拟合 |
| **LLM + adapter 全参，冻 encoder** | LLM、projector、语音头 | 领域适配（视觉/音频分布已接近） | encoder 不匹配时上限受限 |
| **LoRA（all-linear）+ 冻 ViT/aligner** | LoRA 旁路 | 最常见、最稳 | rank 太小欠拟合；target_modules 选错等于没训 |
| **只训 adapter/head** | projector / audio head | 对齐阶段、任务适配 | 容量有限，学不了复杂任务 |
| **只训语音头** | Talker / speech decoder | 音色、风格 | 不理解新知识，只改「怎么说」 |
| **冻结 LLM + 模态 LoRA** | 每模态一套 LoRA | 多模态互不干扰（Phi-4） | 需要路由器；LoRA 容量要够（视觉 370M / 音频 460M） |

**经验法则**：先问「我要改的是理解还是表达」。改理解 → 动 encoder/adapter/LLM；改表达 → 只动语音头。两边一起全参微调，最容易把模型训崩。

### 5.3 ms-swift：Qwen 系 omni 的官方推荐路径

ms-swift 仓库里有可直接跑的 omni 示例（`examples/train/multimodal/omni/`、`examples/train/grpo/qwen2_5_omni/`、`examples/models/qwen3_omni/`）。以下命令均来自官方脚本，未做改写。

#### 5.3.1 Qwen2.5-Omni-7B LoRA SFT（4×35GB）

```bash
# 4*35GB
nproc_per_node=4

CUDA_VISIBLE_DEVICES=0,1,2,3 \
ENABLE_AUDIO_OUTPUT=1 \
NPROC_PER_NODE=$nproc_per_node \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=12 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen2.5-Omni-7B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#2000' \
              'AI-ModelScope/LaTeX_OCR:human_handwrite#2000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#2000' \
              'swift/VideoChatGPT:all#2000' \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_accumulation_steps $(expr 16 / $nproc_per_node) \
    --eval_steps 50 \
    --save_steps 50 \
    --save_total_limit 2 \
    --logging_steps 5 \
    --max_length 2048 \
    --output_dir output \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 4 \
    --deepspeed zero2
```

要点：
- `ENABLE_AUDIO_OUTPUT=1` 才会训练/启用语音输出；显存不够时设为 0（官方注释：用 zero3 时设 0）。
- `freeze_vit=true`、`freeze_aligner=true`：只训 LLM 侧 LoRA，视觉编码器与对齐层不动。
- `target_modules=all-linear`：所有线性层挂 LoRA；rank 8 / alpha 32 是官方默认的轻量配置。
- 数据是四模态混采：文本、OCR 图像、ASR 语音、视频问答，各 2000 条。

#### 5.3.2 Qwen2.5-Omni-7B GRPO（4×50GiB）

```bash
MAX_PIXELS=1003520 \
NPROC_PER_NODE=4 \
ENABLE_AUDIO_OUTPUT=1 \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
swift rlhf \
    --rlhf_type grpo \
    --model Qwen/Qwen2.5-Omni-7B \
    --reward_funcs external_r1v_acc format \
    --reward_weights 1 0.5 \
    --tuner_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --torch_dtype bfloat16 \
    --dataset lmms-lab/multimodal-open-r1-8k-verified#1000 \
    --external_plugins examples/train/grpo/plugin/plugin.py \
    --max_completion_length 2048 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --learning_rate 1e-5 \
    --num_generations 8 \
    --temperature 1. \
    --top_p 0.99 \
    --max_length 8192 \
    --deepspeed zero2
```

要点：RL 阶段学习率降到 1e-5（SFT 是 1e-4）；`num_generations=8` 是 GRPO 的组采样；奖励是「答案正确性 + 格式」两项加权。

#### 5.3.3 Qwen3-Omni-30B-A3B LoRA SFT（2×60GiB，zero3）

```bash
NPROC_PER_NODE=2 \
IMAGE_MAX_TOKEN_NUM=1024 \
VIDEO_MAX_TOKEN_NUM=128 \
FPS_MAX_FRAMES=12 \
CUDA_VISIBLE_DEVICES=0,1 \
swift sft \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#10000' \
              'AI-ModelScope/LaTeX_OCR:human_handwrite#5000' \
              'swift/VideoChatGPT:Generic#2000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#5000' \
    --tuner_type lora \
    --torch_dtype bfloat16 \
    --per_device_train_batch_size 8 \
    --attn_impl flash_attn \
    --experts_impl grouped_mm \
    --learning_rate 1e-4 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --padding_free true \
    --gradient_checkpointing true \
    --max_length 4096 \
    --deepspeed zero3
```

要点：MoE 模型要加 `--experts_impl grouped_mm`；zero3 + gradient checkpointing 才能把 30B-A3B 塞进 2×60GiB；`IMAGE_MAX_TOKEN_NUM` / `VIDEO_MAX_TOKEN_NUM` 控制视觉 token 预算。

#### 5.3.4 Megatron 全参（2×75GiB）

```bash
PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True' \
ENABLE_AUDIO_OUTPUT=0 \
NPROC_PER_NODE=2 \
MAX_PIXELS=1003520 \
VIDEO_MAX_PIXELS=50176 \
FPS_MAX_FRAMES=12 \
CUDA_VISIBLE_DEVICES=0,1 \
megatron sft \
    --model Qwen/Qwen2.5-Omni-7B \
    --tensor_model_parallel_size 2 \
    --sequence_parallel true \
    --packing true \
    --freeze_llm false \
    --freeze_vit true \
    --freeze_aligner true \
    --micro_batch_size 1 \
    --global_batch_size 4 \
    --recompute_granularity full \
    --lr 1e-5 \
    --num_train_epochs 1 \
    --max_length 4096
```

要点：全参 + TP=2 + sequence parallel + packing；学习率 1e-5（比 LoRA 的 1e-4 低一个量级）。

#### 5.3.5 任务适配：音频分类（单卡）

```bash
CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=1003520 \
swift sft \
    --model Qwen/Qwen2.5-Omni-3B \
    --tuner_type lora \
    --dataset 'tany0699/garbage265#20000' \
    --num_labels 265 \
    --task_type seq_cls \
    --use_chat_template true \
    --lora_rank 8 \
    --learning_rate 1e-4 \
    --max_length 2048
```

要点：omni 模型可以直接当音频分类器用（`task_type seq_cls` + `num_labels`）；这类任务不需要语音输出，`ENABLE_AUDIO_OUTPUT` 保持关闭即可。

### 5.4 LLaMA-Factory：MiniCPM-o 的 LoRA / 全参

MiniCPM-o 官方文档给了 LLaMA-Factory 的完整配置。LoRA：

```yaml
### model
model_name_or_path: openbmb/MiniCPM-o-2_6
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_target: q_proj,v_proj

### dataset
dataset: mllm_audio_demo   # 音频用 mllm_audio_demo；图像/视频用 mllm_demo / mllm_video_demo
template: minicpm_o
cutoff_len: 3072
max_samples: 1000
preprocessing_num_workers: 16

### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 1
learning_rate: 1.0e-5
num_train_epochs: 20.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
```

全参：

```yaml
### model
model_name_or_path: openbmb/MiniCPM-o-2_6
trust_remote_code: true
freeze_vision_tower: true
flash_attn: fa2

### method
stage: sft
do_train: true
finetuning_type: full
deepspeed: configs/deepspeed/ds_z2_config.json

### train
per_device_train_batch_size: 2
learning_rate: 1.0e-5
num_train_epochs: 20.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
```

要点：LoRA 只挂 `q_proj,v_proj`（比 ms-swift 的 all-linear 保守）；全参时 `freeze_vision_tower: true` 冻住视觉塔；音频数据用 `mllm_audio_demo`，模板必须是 `minicpm_o`。

### 5.5 MiniCPM-o 官方脚本：LoRA + 部分解冻

```bash
GPUS_PER_NODE=8
MODEL="openbmb/MiniCPM-o-2_6"
LLM_TYPE="qwen"
MODEL_MAX_Length=2048   # 多图 SFT 时改 4096

torchrun --nproc_per_node $GPUS_PER_NODE finetune.py \
    --model_name_or_path $MODEL \
    --llm_type $LLM_TYPE \
    --data_path $DATA \
    --eval_data_path $EVAL_DATA \
    --remove_unused_columns false \
    --label_names "labels" \
    --prediction_loss_only false \
    --bf16 false \
    --fp16 true \
    --do_train \
    --do_eval \
    --tune_vision true \
    --tune_llm false \
    --use_lora true \
    --lora_target_modules "llm\..*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)" \
    --model_max_length $MODEL_MAX_Length \
    --max_slice_nums 9 \
    --max_steps 10000 \
    --eval_steps 1000 \
    --output_dir output/output__lora
```

要点：
- `--tune_vision true` + `--tune_llm false`：训视觉侧、冻 LLM——与 ms-swift 的 `freeze_vit=true` 正好相反。选哪个取决于「你要改理解还是改表达」。
- `--lora_target_modules` 用正则精确到 `self_attn` 的四个投影；不是 all-linear。
- 官方注释：不想训视觉编码器时加 `--tune_vision false`。

### 5.6 数据格式：三种主流 schema

**ChatML（Qwen 系）**：

```
<|im_start|>user
<|vision_start|>Video.mp4 [Two people are talking in the video]<|vision_end|>What are the people in the video saying?<|im_end|>
<|im_start|>assistant
Both pictures are of SpongeBob SquarePants. The person in the red clothes says, "Hello, how's the weather today?"<|im_end|>
```

**LLaMA-Factory messages JSON**：

```json
[
  {
    "messages": [
      {"content": "<audio>What's that sound?", "role": "user"},
      {"content": "It is the sound of glass shattering.", "role": "assistant"}
    ],
    "audios": ["mllm_demo_data/1.mp3"]
  }
]
```

**MiniCPM-o conversations JSON**：

```json
[
  {
    "id": "0",
    "image": "path/to/image_0.jpg",
    "conversations": [
      {"role": "user", "content": "<image>\nHow many desserts are on the white plate?"},
      {"role": "assistant", "content": "There are three desserts on the white plate."}
    ]
  }
]
```

要点：
- 占位符决定特征插入位置；不写 `<image>` 时，图像默认放在对话最前面。
- 多图用 `<image_XX>`；多音频/多视频按框架约定命名。
- 音频输出训练需要目标语音 token 或参考音频，不能只给文本标签。

### 5.7 显存预算（官方脚本口径）

| 场景 | 模型 | 方法 | 官方标注显存 |
|---|---|---|---|
| LoRA SFT（四模态） | Qwen2.5-Omni-7B | LoRA all-linear + zero2 | 4×35GB |
| GRPO | Qwen2.5-Omni-7B | LoRA + zero2 | 4×50GiB |
| LoRA SFT | Qwen3-Omni-30B-A3B | LoRA + zero3 | 2×60GiB |
| Megatron 全参 | Qwen2.5-Omni-7B | TP=2 + sequence parallel | 2×75GiB |
| 音频分类 | Qwen2.5-Omni-3B | LoRA | 单卡（未标注） |

这些数字是「能跑起来」的下限，不是「跑得快」的推荐值。实际训练要把 `MAX_PIXELS`、`VIDEO_MAX_PIXELS`、`FPS_MAX_FRAMES` 一起调小，否则视觉 token 会先把显存吃满。

### 5.8 微调避坑清单

1. **不要把 `ENABLE_AUDIO_OUTPUT=1` 和 zero3 一起用**（ms-swift 官方注释明确要求 zero3 时设 0）。
2. **不要只改 rank 不改 target_modules**：`all-linear` 与 `q_proj,v_proj` 的效果差一个量级；先确认框架默认值。
3. **不要用全参微调去修音色**：音色是表达侧的事，动 Thinker 会把理解能力带偏；只训 Talker/speech decoder。
4. **不要拿文本 SFT 数据直接做语音 SFT**：先做口语化改写（填充词、去列表、缩短），否则输出是朗读腔。
5. **不要忽略 packing**：omni 样本长度差异极大（30 秒音频 vs 30 分钟音频），不 packing 会浪费一半显存；但 packing 后要检查 attention mask 是否按样本隔离。
6. **不要用单一 WER 判断微调成功**：WER 降了但音色/韵律崩了，是典型的「过度优化可懂度」；要同时看主观音质与说话人相似度。
7. **不要在小数据上训太多 epoch**：MiniCPM-o 官方 LoRA 配置是 20 epoch、1000 样本，这是 demo 规模；真实领域数据通常 1–3 epoch 足够。
8. **不要忘了冻结对齐层**：`freeze_aligner=true` 是 ms-swift omni 示例的默认；解冻 aligner 会让模态投影漂移，表现为「训练集好、验证集崩」。

---

## 第六章 十三个模型案例卡

> 每张卡只写「训练/微调相关」的事实，架构细节从简。引用编号见第十章。

### 6.1 Qwen2.5-Omni（arXiv:2503.20215）

- **架构**：Thinker（Qwen2.5）+ Talker（双轨自回归）+ 滑动窗口 DiT + BigVGAN；TMRoPE 做音视频时间对齐；视觉编码器来自 Qwen2.5-VL（675M），音频编码器来自 Qwen2-Audio/Whisper-large-v3。
- **预训练 3 阶段**：① 冻 LLM，分别训视觉/音频 encoder（先 adapter 再 encoder）；② 全解冻，800B 图像/视频 + 300B 音频 + 100B 视频含音频；③ 序列 8k → 32k。
- **后训练**：Thinker 一段指令微调（ChatML 四类对话）；Talker 三段（ICL 续写 → DPO（WER + 标点停顿）→ 多说话人指令微调）。
- **微调要点**：ms-swift 官方示例 rank 8 / alpha 32 / all-linear / freeze_vit / freeze_aligner；7B LoRA 四模态 4×35GB。
- **一句话**：开源 omni 里训练配方写得最完整的一篇，适合作为复现基线。

### 6.2 Qwen3-Omni（arXiv:2509.17765）

- **架构**：Thinker/Talker 都升级为 MoE（30B-A3B）；AuT 音频编码器（0.6B，20M 小时监督音频，12.5 Hz）；Talker 多码本 + MTP 残差码本；Code2Wav 用因果 ConvNet 取代 DiT；首包延迟理论值 234 ms；支持 119 种文本语言、19 种语音理解、10 种语音生成。
- **预训练 3 阶段**：① 冻 LLM，encoder 与 adapter **分开**训（明确放弃联合训）；② 约 2T tokens（文本 0.57T / 音频 0.77T / 图像 0.82T / 视频 0.05T / 视频-音频 0.05T）；③ 8k → 32k。
- **后训练**：Thinker 三段（轻量 SFT → 强到弱蒸馏（off-policy + on-policy KL）→ GSPO）；Talker 四段（大规模语音 → CPT + 长上下文 → 多语 DPO → 说话人微调）。
- **微调要点**：ms-swift 官方 zero3 示例 2×60GiB；`--experts_impl grouped_mm`；`IMAGE_MAX_TOKEN_NUM=1024`、`VIDEO_MAX_TOKEN_NUM=128`。
- **一句话**：2026 年 omni 训练的「LLM 化」样本——蒸馏与 RL 的完整度已经对齐纯文本 LLM。

### 6.3 MiniCPM-o 4.5（arXiv:2604.27393）

- **架构**：9B；Whisper Medium（0.3B）音频编码器，50 tokens/s → MLP 5× 压缩 → 10 tokens/s；Qwen3-8B 主干；0.3B Llama 语音 token 解码器 + 流式 flow matching；全部组件 token 级可微连接。
- **预训练**：① 语音预训练（冻结预训练组件，只训 audio projector / LLM-to-speech projector / speech decoder）；② 联合预训练（全解冻；不同模态组合分配到不同 data-parallel rank，保证每步数据比例固定）；③ SFT 两段（大规模指令 → 高质量人工标注）；④ RL（长度奖励 + 通用奖励；前 480 步不加长度奖励）。
- **数据**：数百万小时无监督语音；full-duplex 数据带时间戳；TAIL 监督（按文本 token 起止时间分 chunk，最后几个 token 的语音延到下一 chunk 做 look-ahead）。
- **微调要点**：官方 finetune 脚本 `--tune_vision true --tune_llm false`（训视觉、冻 LLM），LoRA 正则只挂 self_attn 四个投影；LLaMA-Factory 用 `template: minicpm_o`。
- **一句话**：第一个把「全双工 + 时间对齐」写进训练目标的 9B omni，边缘设备 <12GB RAM 可跑。

### 6.4 Baichuan-Omni-1.5（arXiv:2501.15368）

- **架构**：7B LLM；Baichuan-Audio-Tokenizer（语义 + 声学）；独立 audio head（3 层 depth transformer + 8 个分类头）；文本与音频 token 交替生成，用特殊 token 切换模态。
- **预训练 4 阶段**：① 图像-文本（300B 样本；S1 冻 LLM+ViT 只训 projector，lr 1e-3；S2 解冻，LLM/projector 1e-5、ViT 1e-6，纯文本占 40%）；② 图像-音频-文本（887k 小时；S1 冻 LLM/视觉/tokenizer，只训 audio embedding + head，lr 1e-4；S2 除视觉 encoder 与 tokenizer 外全训，lr 1e-5，音频/图像/文本 = 0.2/0.4/0.4）；③ omni 预训练（图像-音频-文本 + 视频-音频-文本，64k 上下文，lr 4e-6）；④ SFT（约 17M 多模态指令对；4.1 冻 audio head 做理解，4.2 只开 audio head + embedding 做语音生成）。
- **微调要点**：阶段化冻结策略非常清晰，适合做「分阶段解冻」的模板；audio head 独立开关，方便只做理解或只做生成。
- **一句话**：把「模态冲突」拆成四个阶段解决的工程范本。

### 6.5 Step-Audio 2（arXiv:2507.16632）

- **架构**：音频编码器 25 Hz（全程冻结）+ adaptor 2× 下采样 → 12.5 Hz；CosyVoice 2 tokenizer；Flow Matching + HiFi-GAN 声码器；RAG + 工具调用（web search / audio search）。
- **预训练**：1.356T tokens、21 天。① 100B ASR tokens 对齐 adaptor（encoder + LLM 冻结，12K steps，seq 8192，lr 1e-4 → 2e-5）；② 扩 6.6K 音频 token，128B 文本 + 128B 音频（TTS 80B / S2S 32B / 交错 16B），seq 16,384，LLM/adaptor/embedding/output 分别 2e-5/5e-5/5e-5/4e-5；③ 800B 主预训练（文本 400B；ASR 42B、TTS 120B、S2T 8B、T2S 30B、S2T 续写 5B、话语级交错 45B、S2S 150B），lr 2e-5；④ 200B cooldown。
- **后训练**：SFT 冷启动推理数据 → PPO 60 iter（限制思考长度）→ PPO 120 iter（偏好模型）→ GRPO 400 iter（音频感知）。
- **微调要点**：音频编码器永远冻结；adaptor 是唯一在阶段一可训的部件；RL 的学习率比 SFT 低一个量级。
- **一句话**：把「推理链长度」当成语音场景的一等公民来优化。

### 6.6 GLM-4-Voice（arXiv:2412.02612）

- **架构**：GLM-4-9B-Base；12.5 Hz 单码本 tokenizer（175 bps，Whisper-large-v3 加 VQ bottleneck）；flow matching 解码器；「streaming thoughts」模板交替输出文本与语音 token。
- **预训练**：1T tokens；固定 30% 文本；455B 语音-文本交错、31B 纯语音、11B ASR+TTS、10T 文本（0.03 epoch）；seq 8192；lr 6e-5 → 6e-6。
- **后训练**：高质量多轮口语对话 SFT；回复做口语化改写；语音输出与文本输出交替。
- **微调要点**：单码本架构改动最小，适合从纯文本 LLM 快速改造；但音质上限受单码本容量限制。
- **一句话**：最「轻」的 omni 改造路线——不改 Transformer 结构，只加 tokenizer 与解码器。

### 6.7 VITA-1.5（arXiv:2501.01957）

- **架构**：InternViT-300M 视觉编码器 + 语音编码器（CTC 训练）+ 语音解码器；三阶段训练。
- **训练 3 阶段**：① 视觉-语言（1.1 只训 visual adapter；1.2 训 encoder+adapter+LLM；1.3 视觉 SFT）；② 音频输入（2.1 用 11,000 小时语音-转写，先 CTC 训 encoder 再训 adapter；2.2 音频 SFT，约一半文本问题替换为 TTS 语音，加 speech/text 分类头）；③ 音频输出（3.1 训 codec，3,000 小时文本-语音；3.2 训 speech decoder）。
- **微调要点**：CTC 预训练 speech encoder 是它和 Qwen 系最大的不同；分类头用来区分输入模态。
- **一句话**：把「语音编码器先 CTC 对齐、再接 LLM」这条老路走到了极致。

### 6.8 Kimi-Audio（arXiv:2504.18425）

- **架构**：Qwen2.5-7B 初始化；音频 tokenizer = Whisper large-v3 连续特征 + 语义 token 双轨；audio detokenizer = flow matching + BigVGAN；共享 Transformer 层与文本头沿用 LLM 权重，audio head 随机初始化。
- **预训练**：585B audio + 585B text tokens，1 epoch；任务权重 1:7:1:1:1:1:2；lr 2e-5 → 2e-6；Whisper 特征提取器前 20% token 冻结，之后解冻。
- **后训练**：SFT 约 300K 小时；ASR 数据 2–4 epoch；指令用自然语言（不设特殊任务切换 token）；ASR 造 200 条指令、其他任务 30 条指令随机选；音频/文本指令各造一份随机选。
- **微调要点**：SFT 学习率 1e-5 → 1e-6，10% warmup；audio detokenizer 三段（1M 小时预训练 → 0.5–3 s 动态 chunk → 单说话人高质量录音）。
- **一句话**：音频 tokenizer 的「语义 + 声学双轨」是它和 GLM-4-Voice 单码本路线的核心区别。

### 6.9 Moshi（arXiv:2410.00037）

- **架构**：Helium 文本主干 + Mimi codec（12.5 Hz，RVQ 8 码本，语义蒸馏进第一层）+ Temporal/Depth 两层 Transformer；双流（用户 + Moshi）建模。
- **训练 4 阶段**：① 无监督音频预训练（单流；文本 token 30% 概率 mask；文本-音频延迟随机 -0.6~+0.6 s；1M steps；Temporal 3e-5 / Depth 2e-4；一半 batch 纯文本，双优化器状态；padding 权重降 50%）；② 模拟多流后训练（用 diarization 造两路；100k steps；3e-6 / 5e-5；10% 纯文本）；③ Fisher 真实双人对话微调（10k batches；2e-6 / 4e-6；不做纯文本）；④ 指令微调（30k steps；2e-6；用户流做增益/噪声/回声/混响增强）。
- **微调要点**：延迟模式（delay pattern）是双流训练的核心；文本与音频用两个优化器状态，防止文本能力被冲掉。
- **一句话**：全双工语音对话的训练配方教科书，延迟与双流的细节最全。

### 6.10 Phi-4-Multimodal（arXiv:2503.01743）

- **架构**：Phi-4-Mini 3.8B；SigLIP-400M 视觉编码器 + 2 层 MLP projector + 视觉 LoRA（370M）；音频编码器 + projector（460M）+ 音频 LoRA（460M，rank 320）；LLM **全程冻结**；模态专用路由器。
- **训练**：视觉四阶段（projector 对齐 → 联合视觉预训练 → 生成式 VL SFT（挂 LoRA）→ 多帧训练（冻 ViT，扩到 64k））；语音后训练约 100M 样本，audio encoder 冻结，只训 audio projector + LoRA，lr 1e-4，50k steps；视觉-语音联合训练时冻 LLM/audio encoder/audio projector，只训视觉 LoRA + ViT + projector。
- **微调要点**：这是「冻结 LLM + 模态 LoRA」路线的最强证据——纯文本能力完全不变，多模态性能接近全参微调；代价是每个模态一套 LoRA，参数量不小（视觉 370M、音频 460M）。
- **一句话**：如果你最怕「微调把文本能力搞坏」，抄 Phi-4 的 MoLoRA。

### 6.11 LLaMA-Omni / LLaMA-Omni 2（arXiv:2409.06666 / 2505.02625）

- **架构（1 代）**：Llama-3.1-8B-Instruct + Whisper 编码器 + speech adaptor + 非自回归 CTC speech decoder；文本与语音同时流式输出，首包延迟 236 ms；4 卡 3 天可训完。
- **训练（1 代）**：两阶段——① 冻 speech encoder，训 adaptor + LLM（语音指令 → 文本回复）；② 冻 encoder/adaptor/LLM，只训 speech decoder（CTC）。
- **架构（2 代）**：LLM + TTS LM + gate fusion + flow matching + vocoder；只靠 200K 多轮语音对话数据训练，不用 ASR/TTS 数据。
- **训练（2 代）**：Stage I 分开训 STT 与 TTS；Stage II 冻 encoder/adaptor/LLM，只训 gate fusion + TTS LM。
- **微调要点**：数据构造（InstructS2S-200K 的口语化改写）比模型结构更值得抄；训练成本极低（4 卡 3 天）。
- **一句话**：证明「不需要海量 ASR/TTS 数据也能做出可用的语音交互」——前提是数据改写做得够好。

### 6.12 Ola（arXiv:2502.04328）

- **架构**：Qwen2.5-7B；OryxViT（SigLIP-400M 初始化）；音频 MLP adapter；joint alignment module（local-global attention pooling）。
- **训练 3 阶段（渐进式模态对齐）**：① 文本-图像（MLP 对齐 → 大规模预训练 → SFT；解冻全部含 ViT）；② 图像+视频连续训练（冻 ViT；混 0.8M 图像数据保旧能力）；③ 视觉-音频桥接（audio MLP 先用 ASR 任务初始化；混 324k 跨模态 + 1.1M 纯文本-音频 + 400k 图像 + 200k 语音指令图像）。
- **效果**：VideoMME 从 63.8%（纯视觉）→ 64.4%（omni 训练后）→ 68.4%（加音频输入），超过用文本字幕的 67.1%。
- **微调要点**：阶段三的「audio MLP 先用 ASR 初始化」是低成本桥接音频的实用技巧。
- **一句话**：渐进式模态对齐的干净实验，附带「音频比字幕更有信息量」的量化证据。

### 6.13 Ming-Omni（arXiv:2506.09344）

- **架构**：Ling MoE + 模态专用路由器（不同模态 token 路由到不同专家）；Qwen2.5 视觉编码器 + Whisper 音频编码器；音频解码器 + Ming-Lite-Uni（图像生成，DiT）。
- **训练两阶段**：① 感知（预训练 / 指令微调 / 对齐微调，各分三个子阶段，逐步加任务）；② 生成（TTS 与图像生成并行；**冻结感知 LLM**，只训新增 connector / 多尺度可学习 query / DiT / audio decoder）。
- **稳定技巧**：预训练用 step-wise balance，指令微调用 dynamic adaptive balance（按各模态收敛速度动态调 loss 权重）。
- **微调要点**：加生成能力时冻结感知主干，是「不破坏理解」的标准做法；模态专用路由器对 MoE omni 有参考价值。
- **一句话**：MoE + 模态路由 + 冻结主干加生成头，是「理解与生成解耦」的另一种解法。

---

## 第七章 横向对比

### 7.1 训练配方总表

| 模型 | 参数 | LLM 初始化 | 音频编码器 | 音频帧率 | 语音生成头 | 预训练阶段 | 后训练阶段 |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Omni | 3B / 7B | Qwen2.5 | Whisper-large-v3 | 25 Hz | Talker 双轨 + DiT + BigVGAN | 3 | Thinker 1 + Talker 3 |
| Qwen3-Omni | 30B-A3B | Qwen3 MoE | AuT 0.6B | 12.5 Hz | Talker MoE 多码本 + MTP + ConvNet | 3 | Thinker 3 + Talker 4 |
| MiniCPM-o 4.5 | 9B | Qwen3-8B | Whisper Medium 0.3B | 10 Hz | 0.3B Llama + flow matching | 2（语音 + 联合）+ SFT + RL | SFT 2 + RL |
| Baichuan-Omni-1.5 | 7B | 未报告（7B LLM） | Baichuan-Audio-Tokenizer | 未报告 | audio head（3 层 depth transformer + 8 头） | 4 | SFT 2 子阶段 |
| Step-Audio 2 | 未报告（少于 130B） | 文本 LLM | 自研（25 Hz，冻结） | 12.5 Hz | CosyVoice 2 tokenizer + Flow Matching + HiFi-GAN | 4（对齐/扩词/主预训练/cooldown） | SFT + PPO×2 + GRPO |
| GLM-4-Voice | 9B | GLM-4-9B-Base | Whisper-large-v3 + VQ | 12.5 Hz | flow matching | 1（联合语音-文本） | SFT（streaming thoughts） |
| VITA-1.5 | 未报告 | 未报告 | CTC 语音编码器 | 未报告 | codec + speech decoder | 3 | 含在 3 阶段内 |
| Kimi-Audio | 7B | Qwen2.5-7B | Whisper-large-v3 双轨 | 12.5 Hz | flow matching + BigVGAN | 1（多任务） | SFT + detokenizer 3 段 |
| Moshi | 未报告 | Helium | Mimi（RVQ 8 层） | 12.5 Hz × 8 | Depth Transformer | 1 | 3（多流/Fisher/指令） |
| Phi-4-Multimodal | 3.8B + LoRA | Phi-4-Mini | 自研音频编码器 | 12.5 Hz（80 ms） | 无（只做理解） | 视觉 4 阶段 + 语音 2 阶段 | 含在阶段内 |
| LLaMA-Omni | 8B | Llama-3.1-8B-Instruct | Whisper | 未报告 | CTC NAR decoder | 2 | 2 |
| LLaMA-Omni 2 | 8B | Llama-3.1-8B | Whisper | 未报告 | TTS LM + flow matching + vocoder | 2 | 2 |
| Ola | 7B | Qwen2.5-7B | 自研 audio MLP | 未报告 | 无（只做理解） | 3 | 含在 3 阶段内 |
| Ming-Omni | 未报告 | Ling MoE | Whisper | 未报告 | audio decoder | 2（感知 + 生成） | 感知 3 子阶段 + 生成 |

### 7.2 微调友好度

| 模型 | 官方微调支持 | 最小可行显存（官方口径） | 冻结建议 | 备注 |
|---|---|---|---|---|
| Qwen2.5-Omni | ms-swift 完整示例（SFT/GRPO/分类/Megatron） | 4×35GB（7B LoRA） | freeze_vit + freeze_aligner | 生态最全，推荐入门 |
| Qwen3-Omni | ms-swift zero3 示例 | 2×60GiB（30B-A3B LoRA） | freeze_vit + freeze_aligner | MoE 要 grouped_mm |
| MiniCPM-o 2.6/4.5 | 官方 finetune 脚本 + LLaMA-Factory | 单机多卡（未标注） | tune_vision true / tune_llm false | 官方脚本偏视觉侧 |
| Phi-4-Multimodal | 无官方微调脚本（论文配方） | 未报告 | 冻 LLM，只训模态 LoRA | MoLoRA 思路可移植 |
| GLM-4-Voice | 仓库有推理/训练代码 | 未报告 | 单码本，改动小 | 适合轻量改造 |
| Kimi-Audio | 仓库有推理/评估 | 未报告 | Whisper 前 20% 冻结 | 音频任务适配友好 |

---

## 第八章 失败模式与避坑清单

omni 训练里最常见的失败不是「loss 不降」，而是「某一模态悄悄退化」。以下按发生频率排序。

### 8.1 模态冲突（modality conflict）

- **现象**：加音频后视觉 benchmark 掉点，或加视觉后语音 WER 变差。
- **根因**：不同模态特征分布差异大，共享 LLM 的梯度互相干扰；同时引入两种新模态时最严重。
- **解法**：渐进式注入（Baichuan、VITA、Ola 都是先视觉后音频）；阶段一冻结 LLM；用模态专用路由器（Ming-Omni）或模态专用 LoRA（Phi-4）；动态调整各模态 loss 权重（Ming-Omni 的 dynamic adaptive balance）。

### 8.2 灾难性遗忘（catastrophic forgetting）

- **现象**：微调后领域任务变好，通用文本能力明显下降。
- **根因**：全参微调 + 小数据 + 高学习率；语音/视觉梯度覆盖了文本权重。
- **解法**：冻 LLM 只训 LoRA（Phi-4）；混纯文本数据（Baichuan 图像阶段 40%、GLM 30%、Kimi 任务权重里文本占大头）；Moshi 用两个优化器状态分别管文本与音频；Qwen3-Omni 在早期预训练就混入多模态数据，让模型「从一开始就习惯」而不是「事后补偿」。

### 8.3 语音幻觉（speech hallucination）

- **现象**：生成的语音与文本回复不一致，或读出不存在的内容。
- **根因**：Talker 预训练数据有标签噪声、发音错误；单码本容量不足；长上下文时注意力漂移。
- **解法**：Qwen2.5-Omni 用 DPO（WER + 标点停顿）稳；Qwen3-Omni 用 CPT + 高质量数据 + 多语 DPO；Kimi-Audio 的 detokenizer 用高质量单说话人录音做最后微调；Step-Audio 2 用 RAG + 工具调用降低事实性幻觉。

### 8.4 终止行为异常（EOS / 重复生成）

- **现象**：模型不停说、重复同一句、或过早结束。
- **根因**：语音 token 序列没有显式终止监督；多码本/多流解码时 EOS 位置不一致。
- **解法**：Dynin-Omni 的经验是「从第二阶段起显式监督 `<EOS>` token」，显著减少重复并改善终止；Moshi 用 delay pattern 明确每个流的结束位置；训练时对 padding token 降权（Moshi 降 50%）。

### 8.5 长音频/长视频退化

- **现象**：短音频正常，超过几分钟后 WER 飙升或内容错乱。
- **根因**：训练序列长度不足；位置编码外推失败；音频 token 太多挤占上下文。
- **解法**：单独的长上下文阶段（Qwen 8k→32k、Baichuan →64k）；提高长音频/长视频在数据中的比例（Qwen3-Omni S3）；降低帧率（12.5 Hz）；分块流式处理（Qwen 的 block-wise streaming、MiniCPM-o 的 chunk-based Whisper）。

### 8.6 数据噪声与合成数据偏差

- **现象**：模型学会 TTS 的机械腔、不会处理真实口音/背景噪声。
- **根因**：合成数据占比过高；TTS 引擎音色单一；ASR 伪标签错误。
- **解法**：混真实无监督语音（GLM 700k 小时、MiniCPM-o 数百万小时）；对合成数据做口语化改写（LLaMA-Omni）；用 WER 过滤伪标签；Kimi-Audio 对语音增强数据按 1:1 混原始/增强，避免「去环境声」损害音频理解。

### 8.7 评估口径错误

- **现象**：论文 A 说 WER 更低，论文 B 说音质更好，无法比较。
- **根因**：解码温度、system prompt、任务 prompt、评测集都不同；WER 与 MOS 衡量的是不同东西。
- **解法**：分开报「理解」（ASR WER/CER、音频理解准确率）、「生成」（MOS、说话人相似度、WER 回译）、「交互」（首包延迟、打断恢复、长时漂移）。Kimi-Audio 专门开源了评测工具包，就是为了解决口径不统一。

### 8.8 工程坑

| 坑 | 现象 | 解法 |
|---|---|---|
| packing 破坏样本边界 | loss 异常低、生成乱 | 检查 attention mask 是否按样本隔离 |
| 视觉 token 爆显存 | OOM 在第一个 batch | 调小 `MAX_PIXELS` / `VIDEO_MAX_PIXELS` / `FPS_MAX_FRAMES` |
| zero3 + 音频输出 | 训练直接崩 | ms-swift 官方要求 zero3 时 `ENABLE_AUDIO_OUTPUT=0` |
| LoRA target 选错 | loss 降但能力不变 | 用 `all-linear` 或确认框架默认 target |
| 数据占位符缺失 | 图像/音频被放到句首，语义错位 | 显式写 `<image>` / `<audio>` / `<video>` |
| 多卡数据比例漂移 | 每步模态配比不一致 | 按 data-parallel rank 分配模态组合（MiniCPM-o 4.5 做法） |

---

## 第九章 2026–2027 趋势判断

1. **全双工会成为默认能力，而不是卖点。** MiniCPM-o 4.5 已经把「输入输出共享时间轴」写进训练目标（Omni-Flow + TAIL 监督）；Qwen3-Omni 用 12.5 Hz + MTP + ConvNet 把首包延迟压到 234 ms。下一步的竞争点是「打断恢复」与「长时一致性」，而不是「能不能说话」。

2. **训练会进一步「LLM 化」。** Qwen3-Omni 的 SFT → 蒸馏 → GSPO 已经和纯文本 LLM 的后训练同构；Step-Audio 2 的 PPO/GRPO、MiniCPM-o 4.5 的 RL 都在把 RL 引入 omni。未来 omni 的论文会越来越少讲「架构」，越来越多讲「数据配比 + 奖励设计」。

3. **端到端可微会取代「拼接式」流水线。** MiniCPM-o 4.5 把编码器 → LLM → 语音解码器全部做成 token 级可微；Phi-4 用 LoRA 做「冻结 LLM + 可插拔模态」。两条路线的共同点是「不再有不可训练的中间模块」（如独立的 ASR/TTS）。

4. **单码本 vs 多码本的争论会以「场景」收尾。** 单码本（GLM-4-Voice）适合低比特率、低延迟、轻量改造；多码本 + MTP（Qwen3-Omni）适合高保真、副语言丰富。不会有一方消灭另一方，而是按产品形态分叉。

5. **音频 tokenizer 会成为独立赛道。** Qwen3-Omni 花 20M 小时从零训 AuT；Kimi-Audio 用「语义 + 声学双轨」；GLM-4-Voice 用 Whisper + VQ。tokenizer 的质量直接决定 omni 的上限——「表示决定上限」这条在 any-to-any 调研里已经出现过，在 omni 上同样成立。

6. **微调会越来越「模块化」。** Phi-4 的 MoLoRA 证明「冻结 LLM + 每模态 LoRA」可行；ms-swift / LLaMA-Factory 已经把 omni 微调做成配置项。未来的微调不再是「调一个模型」，而是「选一组模块 + 配数据比例」。

7. **评测会从「单点分数」转向「能力矩阵」。** 理解、生成、交互、效率四个维度必须分开；只看 WER 或只看 MOS 都会误导。Kimi-Audio 的评测工具包、OmniEval 这类 benchmark 是起点，但还缺「长时交互」与「副语言一致性」的标准。

---

## 第十章 参考文献与数据来源

### 10.1 论文

1. Qwen2.5-Omni Technical Report. arXiv:2503.20215.
2. Qwen3-Omni Technical Report. arXiv:2509.17765.
3. MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction. arXiv:2604.27393.
4. Baichuan-Omni-1.5 Technical Report. arXiv:2501.15368.
5. Step-Audio 2 Technical Report. arXiv:2507.16632.
6. GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot. arXiv:2412.02612.
7. VITA-1.5: Towards GPT-4o Level Real-Time Vision and Speech Interaction. arXiv:2501.01957.
8. Kimi-Audio Technical Report. arXiv:2504.18425.
9. Moshi: a speech-text foundation model for real-time dialogue. arXiv:2410.00037.
10. Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs. arXiv:2503.01743.
11. LLaMA-Omni: Seamless Speech Interaction with Large Language Models. arXiv:2409.06666.
12. LLaMA-Omni 2: LLM-based Real-time Spoken Chatbot with Autoregressive Streaming Speech Synthesis. arXiv:2505.02625.
13. Ola: Pushing the Frontiers of Omni-Modal Language Model. arXiv:2502.04328.
14. Ming-Omni: A Unified Multimodal Model for Perception and Generation. arXiv:2506.09344.

### 10.2 官方仓库与微调脚本

15. modelscope/ms-swift：`examples/train/multimodal/omni/sft.sh`、`examples/train/grpo/qwen2_5_omni/grpo.sh`、`examples/models/qwen3_omni/zero3.sh`、`examples/megatron/multimodal/omni/dense.sh`、`examples/train/seq_cls/qwen2_5_omni/sft.sh`。
16. OpenBMB/MiniCPM-o：`finetune/finetune_lora.sh`、`finetune/finetune_ds.sh`、`finetune/readme.md`、`docs/swift_train_and_infer.md`、`docs/llamafactory_train_and_infer.md`。
17. hiyouga/LLaMA-Factory：MiniCPM-o 模板与 `mllm_audio_demo` 数据集。

### 10.3 数据来源与核验

- 论文原文通过 arXiv HTML 版本获取（`https://arxiv.org/html/<id>`），训练章节逐段核对。
- 微调命令通过 GitHub API 读取仓库文件原文（base64 解码），未做改写。
- 所有数字在正文中标注来源；未报告项写「未报告」。

### 10.4 本报告不覆盖的内容

- 闭源模型（GPT-4o、Gemini）的训练细节：未公开，不推测。
- 视频生成/图像生成 omni（如 Emu3.5、AR-Omni）：属于 any-to-any 的另一条线，本报告只在架构对比时提及。
- 具体 benchmark 分数排名：评测口径不可比，不做排名。

---

## 附录 A 一页速查

**如果你要……**

- **从零训一个 omni**：抄 Qwen3-Omni 的三阶段（encoder 与 adapter 分开对齐 → 2T 混合预训练 → 32k 长上下文）+ Talker 四阶段（大规模语音 → CPT → DPO → 说话人微调）。
- **把现有 LLM 改造成 omni**：抄 GLM-4-Voice（单码本 tokenizer + flow matching + 30% 文本混训）或 LLaMA-Omni（Whisper + adaptor + CTC decoder，两阶段，4 卡 3 天）。
- **微调一个 omni 做领域任务**：ms-swift LoRA（`freeze_vit=true`、`freeze_aligner=true`、`all-linear`、rank 8 / alpha 32），学习率 1e-4，1–3 epoch。
- **微调音色**：只训 Talker/speech decoder，冻结 Thinker；参考 Qwen 的 speaker fine-tuning 或 Kimi-Audio 的 detokenizer 三段式。
- **最怕文本能力退化**：抄 Phi-4 的 MoLoRA——冻 LLM，每个模态一套 LoRA + 路由器。
- **做全双工实时交互**：抄 MiniCPM-o 4.5 的 Omni-Flow + TAIL 监督；音频帧率压到 10–12.5 Hz；首包延迟目标 <300 ms。
