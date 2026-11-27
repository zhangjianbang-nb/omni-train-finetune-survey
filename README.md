# Omni 模型训练与微调方法调研（2025–2026）

一份面向工程落地的全模态（omni-modal）大模型训练方法调研：**怎么从零训一个 omni、怎么把现有 LLM 改造成 omni、怎么微调它做领域任务、怎么调音色**。

- 覆盖 **14 个有公开训练细节的模型/技术报告** + ms-swift / LLaMA-Factory / MiniCPM-o 官方微调脚本
- 所有超参、数据量、阶段划分取自**论文正文或官方仓库**；论文未报告的写「未报告」，不做推测
- 正文约 **9,200 汉字 / 3.2 万字符**，40 页 A4 PDF，15 张对比表，12 段可执行命令

## 在线阅读

| 形态 | 文件 |
|---|---|
| 网页（带侧边目录、阅读进度条） | [`index.html`](index.html) |
| PDF（A4，40 页，带页码） | [`report.pdf`](report.pdf) |
| Markdown 源文 | [`report.md`](report.md) |

> 网页为单文件、无外部依赖，`file://` 直接打开即可；也适合直接放到 GitHub Pages。

## 报告结构

| 章节 | 内容 |
|---|---|
| 摘要 | 十条判断（渐进式注入、阶段一冻结 LLM、文本配比锚、语音独立流水线、单/多码本分叉……） |
| 第一章 | 范围与方法：omni 的工程定义、14 个模型的证据分级（A/B/C 档）、口径声明 |
| 第二章 | 架构骨架：四件套（编码器/适配器/LLM/语音头）、三条架构路线、token rate 成本表 |
| 第三章 | 预训练：模态对齐 → 联合预训练 → 长上下文 → 退火；数据来源与配比的三条经验 |
| 第四章 | 后训练：Thinker SFT/蒸馏/RL、Talker 四阶段、说话人微调、口语化数据构造 |
| 第五章 | 微调实战：四类目标、冻结矩阵、ms-swift（LoRA/GRPO/zero3/Megatron/音频分类）、LLaMA-Factory、MiniCPM-o 官方脚本、三种数据 schema、显存预算、8 条避坑 |
| 第六章 | 十三个模型案例卡（Qwen2.5/3-Omni、MiniCPM-o 4.5、Baichuan-Omni-1.5、Step-Audio 2、GLM-4-Voice、VITA-1.5、Kimi-Audio、Moshi、Phi-4-Multimodal、LLaMA-Omni 1/2、Ola、Ming-Omni） |
| 第七章 | 横向对比：训练配方总表 + 微调友好度 |
| 第八章 | 失败模式与避坑：模态冲突、灾难性遗忘、语音幻觉、EOS 异常、长音视频退化、数据噪声、评估口径、工程坑 |
| 第九章 | 2026–2027 趋势判断（全双工、流式、端到端可微） |
| 第十章 | 参考文献与数据来源（17 条，含 14 篇 arXiv） |
| 附录 A | 一页速查：按「你要做什么」给配方 |

## 核心结论（摘要）

1. 主流 omni 训练是**渐进式模态注入**，不是一次性联合训练；分阶段是为了隔离模态冲突。
2. 阶段一几乎都**冻结 LLM、只训 adapter**；Qwen3-Omni 明确放弃 encoder+adapter 联合训练。
3. **文本数据占比**是「不退化」的锚：Qwen3-Omni 2T 里文本 0.57T；Baichuan 图像阶段 40% 纯文本；GLM 固定 30%。
4. 语音生成是**独立训练流水线**：Talker 3–4 阶段（大规模语音 → CPT/长上下文 → DPO → 说话人微调）。
5. **单码本 vs 多码本**是真实分叉：GLM 12.5 Hz 单码本 175 bps；Qwen3-Omni 多码本 + MTP + ConvNet Code2Wav。
6. 微调友好度主要由架构决定：Phi-4 冻结 LLM 只挂模态 LoRA（视觉 370M + 音频 460M）。
7. LoRA 在 omni 上 **rank 不是第一变量**，「冻哪些模块」和「数据覆盖目标模态」才是。
8. 数据格式已收敛为 ChatML / messages JSON + `<image>/<video>/<audio>` 占位符。
9. **评估口径不统一是最大坑**：理解、生成、交互要分开报。
10. 2026 的方向是**全双工 + 流式 + 端到端可微**（MiniCPM-o Omni-Flow、Qwen3-Omni MTP）。

## 可执行命令（节选自第五章）

```bash
# Qwen2.5-Omni-7B LoRA SFT（4×35GB，ms-swift）
CUDA_VISIBLE_DEVICES=0,1,2,3 \
ENABLE_AUDIO_OUTPUT=1 \
NPROC_PER_NODE=4 \
swift sft \
    --model Qwen/Qwen2.5-Omni-7B \
    --dataset 'AI-ModelScope/alpaca-gpt4-data-zh#2000' \
              'speech_asr/speech_asr_aishell1_trainsets:validation#2000' \
    --tuner_type lora --lora_rank 8 --lora_alpha 32 \
    --target_modules all-linear \
    --freeze_vit true --freeze_aligner true \
    --deepspeed zero2 \
    --num_train_epochs 1 --learning_rate 1e-4 \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 5
```

完整命令（GRPO、Qwen3-Omni zero3、Megatron 全参、音频分类、LLaMA-Factory YAML、MiniCPM-o 官方脚本）见报告 5.3–5.5 节。

## 数据来源

- 14 篇 arXiv 论文 HTML 版逐段核对（Qwen2.5-Omni 2503.20215、Qwen3-Omni 2509.17765、MiniCPM-o 4.5 2604.27393、Baichuan-Omni-1.5 2501.15368、Step-Audio 2 2507.16632、GLM-4-Voice 2412.02612、VITA-1.5 2501.01957、Kimi-Audio 2504.18425、Moshi 2410.00037、Phi-4-Multimodal 2503.01743、LLaMA-Omni 2409.06666 / 2505.02625、Ola 2502.04328、Ming-Omni 2506.09344）
- ms-swift、LLaMA-Factory、MiniCPM-o 官方仓库的训练脚本与文档（经 GitHub API 读取原文，未改写）

## 构建

```bash
python3 build_site.py   # report.md → index.html
node make_pdf.js        # index.html → report.pdf（A4、带页码）
```

依赖：Python `markdown`（3.5.x）、Node `puppeteer-core` + Chromium。

## 许可

文本内容 CC BY 4.0；文中引用的论文、代码与命令版权归各自作者/仓库所有。
