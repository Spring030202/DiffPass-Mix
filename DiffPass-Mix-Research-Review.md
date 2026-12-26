# DiffPass-Mix 研究评估与文献对照

2026 年 12 月 26 日 · 对应上传版 DiffPass-Mix.md，重点核读 §0.6、§0.10–0.16、§1–4。本文给出选题判断、证据边界和实验取舍。独立的 Coding Agent 指令文件可以单独使用。

## 1　研究判断

**现有证据还不足以把 Mix-R 写成通用的 SOTA 方法。值得继续的是在固定回答池上，以真实首败成本为约束，用同一批已付观测比较多个中等规模候选，并量化误选风险。** 核心突破口在于能否从只读了一部分的历史账本直接训练低风险估计器，并在不增加一次模型调用的条件下提高比较精度。

考虑一个模型上线前的具体问题。候选 A、B、C 各有一个固定提示与解码配置，每题要连续成功五次才算稳定。某题 A 第一次失败，B 连过五次，C 连过三次时预算用完。已付九次。A 和 B 已知，C 未知。历史可用于下一轮，为当前轮设计的配对块仍须按承诺完成才能进入该块的逆概率校正。有些最能区分模型的题也可能最贵。按模型对各跑一遍会重复评估同一模型，随意复用又会改变入样概率。这个例子同时解释了统计问题和工程价值。

| 原报告给出的证据 | 可支持的结论 | 论文中须补的对照 |
|---|---|---|
| §0.6 的部分 GPQA 组合有优势，原 95% Wald 在三个需抽样的设置中仅覆盖 89.78%–91.41% | 固定答卷下历史可能降低点估计误差 | 预算、风险、拒判与区间宽度一起报 |
| WSC 的 Mix 在 30% 续跑为 797.12，重启为 2653.93，ArmStrata 续跑为 761.50，单位均为 MSE × 10⁶ | 既有历史有增量价值，多种方法都能受益 | 从零计费时让重启法把两窗预算都用于目标窗 |
| F1-001 主档 Mix 第 7/13。F1-002 的 30% 已全判，20% 和 ArmJoint 重合，FlatCost 更好 | 存在预算饱和及退化为单臂的现象 | 保留全判格、分组比例、极端误差来源 |
| F1-002 探索性 Mix-R 在 10%、20% 降 MSE 9.86%、5.67%。10% 档旧区间覆盖仅 92.14% | 罕见全过有可能影响权重与残差中心 | 冻结后跨池测，拆开抽样与估计 |
| I1 共 436 题。对每格最强原法，Mix-R 为 0 胜 2 平 6 负，收缩为 0 胜 3 平 5 负。三库在主档未触发新规则。AIME 2026 额外 10% 档触发 19.14%，相对 Mix 的 MSE 增 26.76% | 旧阈值缺乏可迁移的正证据。输给最强对照不能直接归因于未触发的模块 | 对原 Mix 逐路径配对，另对预先锁定的强基线检验。按胜负挑出的最好行只作描述 |

这些数字来自项目自报，本次没有原始逐次缓存与仓库可供重算。现有对比改变了题库、模型、解码和有效预算，不能推出“小模型效果更好”或“API 会使方法变差”。若以后要研究规模效应，应用同题、同家族、同一推理协议跨规模做配对，并控制真实全判比例、全过率、分歧率。

## 2　检索和优先权审查

沿四条线查询 arXiv、ACL Anthology、PMLR、NeurIPS、VLDB、模型卡与作者仓库。关键词包括 `pass^k / first success / first failure`、`budgeted repeated evaluation / model selection / prediction-powered inference`、`variable item sizes / sum-quota sampling / subset conditioning` 和 `rank confidence sequences / sampling without replacement`。以原文目标量、代价、观测粒度和评测表为准。下列 arXiv 链接代表可查稿件，发表状态以正式论文集为准。检索不能排除未公开、术语不同或更晚发表的工作。没有检得整套设置完全相同的论文，核心零件有多项高度重合。

### 2.1　最相关的实验论文和它们实际使用的基准

| 工作及核对位置 | 实际基准或数据 | 对本项目构成的直接约束 |
|---|---|---|
| [Few Trials, Many Metrics](https://arxiv.org/pdf/2611.00474)，§3、附录 A、B | Scorio Trace 的 AIME 24/25、BrUMO 25、HMMT Feb 25。Math 的 AIME 26、CMIMC 25、HMMT Feb 26/Nov 25、SMT 25。另有 3,600 题 SuperGPQA | 低预算 Beta 混合和多次全过估计已有直接先例。可在同一真实池比较，但要分清潜在概率和这一个固定窗口 |
| [Ranking Reasoning LLMs under Test-Time Scaling](https://aclanthology.org/2026.acl-long.1544/)，ACL 2026 | AIME 24/25、BrUMO 25、HMMT 25 的预算排名，方法含 Rasch、Bradley–Terry、HodgeRank | 在预算变化时比较模型排名已有研究。需验证固定首败开销下的实际选择损失 |
| [Finite-Sample Inference for Pass@k Differences](https://arxiv.org/pdf/2612.28138)，§6.4 表 3 | AIME 2024、AMC 2023、Gaokao、OlympiadBench | 有相同试次数下两模型差值及跨 k 同时推断。翻转标签即可联系全过率。不能在自适应截断样本上直接套其区间 |
| [Cheap to Draw, Expensive to Trust](https://arxiv.org/pdf/2609.40190)，§7.1、§8、附录 G | Weaver 的 GPQA、MATH500、MMLU、MMLU-Pro。CodeRM 的 HumanEval+、MBPP+、LiveCodeBench。另有 CodeContests | 首次成功停止、复用一条路径估计多深度曲线已有先例。失败互补后即得到首败停止。独立路径与当前硬上限抽题不同 |
| [A Hierarchical Statistical Framework for Evaluating Agent Reliability](https://arxiv.org/pdf/2611.19614)，§3.4、§4 图 8–10 | [Thinkingbox](https://arxiv.org/abs/2608.19741) 五类业务场景，基座与 RLFT 比较 | 重复可靠性、配对差和误差传播已有直接先例。可作智能体任务外验候选 |
| [Speculative Evaluation of Stochastic LLMs](https://arxiv.org/pdf/2609.28560)，§3–4、表 1 | GPQA Diamond、按难度分层的 LiveCodeBench、AIME、HMMT、MATH 等，涵盖 Qwen2.5-32B、Qwen3.5-27B | 已有先导样本、层次贝叶斯收缩、整数 Neyman 分配。原目标是平均表现，重复次数分配不能直接转成固定前缀 |
| [Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth](https://arxiv.org/pdf/2612.17256)，§4.2、附录 C.3 | HumanEval 164 题，CodeLlama 7B/13B/34B 的基础和 Python 版，每题有 50 条、用 40 条 | 配对重复生成、代价感知深度与序贯检验已有研究。其任务均值和开启成本设定不等同于当前全过块 |
| [Titrate](https://arxiv.org/pdf/2612.40453)，§3.5、表 1、表 5、附录 | SWE-bench Verified/Lite、CORE-bench Hard、τ-bench Airline，重跑重点为 Terminal-Bench 2.0 与 Toolathlon | 2PL、随机效应、按预期降方差挑重跑以及随机化残差校正都是强近邻。重复总数不足 k 或只有计数时不能构造有序窗口 |
| [PULSE](https://arxiv.org/pdf/2605.10405)，§4、附录 C | MMLU-Pro，另有 BBH、GPQA、IFEval、MATH、MuSR 的组合 | 已有低秩历史预测、无放回抽取、残差校正与最佳模型识别。几款候选的低秩暖启动不能无偿使用整张排行榜 |
| [FAQ](https://arxiv.org/pdf/2601.20251)，图 2–3、附录 | 同类 Open LLM Leaderboard 题目，另做 MMLU-Pro 到 GPQA 的迁移 | 有限总体抽样、主动推断和跨题库迁移均已有先例。需要锁定可见历史 |
| [SELECT-LLM](https://arxiv.org/pdf/2510.09418)，§4、附录数据表 | 包含 MMLU-Pro 和 MuSR，原实验分别取 1,000 和 300 题 | 预先可见模型回答、付标注费的协议与按回答付费的信息集不同。适合另设单次对照 |
| [τ-bench](https://arxiv.org/abs/2406.12045)、[Efficient Benchmarking of AI Agents](https://arxiv.org/pdf/2603.23749) | 前者为零售与航空工具交互，后者包括 Terminal-Bench、GAIA、SWE-bench、TAU-bench Airline 等 | 一致性指标与历史难度选题均有先例。旧项目采用 [τ²-bench](https://github.com/sierra-research/tau2-bench)，须保留版本差异 |

### 2.2　最容易漏掉的统计学先例

1. [Ting，Adaptive Threshold Sampling，§3.1，第 13 页](https://arxiv.org/pdf/1708.04970#page=13) 是最关键的冲突。可变物品长度、按随机键排序、首次超限键为阈值，在预算至少为最大长度时的 HT 无偏性以及两倍最大长度时的方差估计已明确给出。固定潜在回答后，首败长度就是物品长度。将该结论作为引理引用，删一与删二证明仅用于检查本实现满足条件。
2. [Duffield、Lund、Thorup](https://arxiv.org/abs/cs/0509026) 和 [Cohen、Kaplan，§5](https://www.vldb.org/pvldb/vol1/1453884.pdf) 给出优先抽样、秩条件化、子集条件化等基础。[扩展稿 §5.2](https://arxiv.org/pdf/0802.3448) 有助于辨别所需的未抽样权重信息。这里全体权重事前已知，未读取的完整成本却不可见。需要论证可以观测到的条件究竟有哪些。
3. [Pathak 的固定成本序贯抽样](https://doi.org/10.1214/aos/1176343601) 与 [2025 年固定预算协方差研究](https://doi.org/10.22367/jem.2025.47.09) 提醒我们，均匀起步时样本数随机不足以推出有偏。在确定正成本、严格前缀且至少可装下任意一项时，均匀倒序删除直至剩余成本可行，剩余均值为有界停时鞅的终值。
4. [PPI](https://arxiv.org/abs/2301.09633)、[PPI++](https://arxiv.org/abs/2311.01453)、[Active Statistical Inference](https://arxiv.org/abs/2403.03208)、[Learning U-Statistics with Active Inference](https://proceedings.mlr.press/v306/wang26cl.html) 已覆盖预测增强、方差优化和主动采样的许多形式。要证明本项目新增项来自硬预算随机边界及其联合残差，需在同一账本比较 PPI 式标量校正和新损失。
5. [Waudby-Smith 与 Ramdas，NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html)、[STAVAT](https://proceedings.mlr.press/v335/vossler26a.html)、[Efficient Sequential Evaluation](https://arxiv.org/abs/2607.17409) 与 [Rank Confidence Sequences](https://arxiv.org/abs/2609.32211) 已研究无放回置信序列、分层达标和排名。项目本身已有 Safe。新设计必须报告保证覆盖时有多少次真的能给出决定。
6. [Efficient Prediction of pass@k Scaling](https://arxiv.org/abs/2510.05197)、[Bayes@N](https://arxiv.org/abs/2510.04265) 与 [What Fixed-Rollout pass@k Evaluations Can Identify](https://arxiv.org/abs/2609.09245) 说明少量尝试下的外推、概率估计和固定池识别需要分开。若每次成功概率为 q 且条件独立，则 $q^k=1-\mathrm{pass@}k(\text{失败事件})$。对固定二元序列也有逐路径互补。把指标名称改写本身没有创新性。


## 3　我建议的论文方案

**暂定英文题目**  
*Learning to Compare Model Reliability from Partially Observed Evaluation Logs under Hard Budgets*

**一句话问题**  
在同一题的不同模型可能于不同试次失败、预算末端可能只读了一部分时，能否只利用已付日志，学会怎样降低多模型稳定性差值的估计误差，同时更少选错模型？

### 从最有把握的贡献开始

1. **固定账本，积分掉无关随机性。** 对当前窗按历史锁定分组与权重。令 S 为完成块集合，b 为首个未完成块。给定固定结果和这两项，阈值 t 的密度正比于 $f_b(t)\prod_{j\in S}F_j(t)\prod_{\ell\notin S\cup\{b\}}(1-F_\ell(t))$。无需知道 b 的完整失败位置。积分替换原来的随机逆权重，给出同一设计任一固定线性对比的方差不增结论。当预算余额小于若干候选块的最小可能成本，还能把这部分边界身份合并。此处的新意有待核对项目旧积分代码和经典子集条件化推广。
2. **让不完整账本本身给训练信号。** 给每种冻结预测中心都计算同一条件化估计。用原方法无偏方差估计的条件均值，减去阈值被积分掉的条件方差，得到新估计器的可观测风险估计。把多种中心间的交叉项一起计算成小矩阵，学习能降低差值误差的组合。无需采购每道题的全量真值作为训练标签。这比继续寻找“全过数低于几道”的阈值更有论文价值。风险无偏性针对事先固定的候选，训练集上取最小值有选择偏差，另设留出集。
3. **共享候选、约束误选。** 对每题选一种互斥分组，把一个模型的已付结果用于所有相关差值。对照独立分预算的两两 Mix、所有候选共用同题、全分臂及低秩方式。区间用统一的无放回审计与同时校正。重点验证等成本下误选损失是否真下降。置信不足应允许拒判。

旧 Mix-R 的主要误区是将“可能连续成功，所以更贵”直接转化为固定倾斜。更准确的自变量是这个块为特定比较带来的残差，以及在预算边界上被观察到的机会。固定分组时，原始估计器针对一维标签的理想中心可写为 $E[aY\mid H]/E[a\mid H]$，其中 $a=1/F_j(\tau_{-j})-1$。它通常不同于直接预测 $E[Y\mid H]$。积分后的目标进一步有交叉项。这给出了需要学习的原因及有竞争力的简单对照。

**贡献强度的判断。** 如果只得到第一项，最可能的审稿质疑是传统方差缩减的一次应用。第二项若能用部分日志训练出跨题库可复用的校正器，且第三项能在相同预算下降低误选，才有比较充分的机器学习研究内容。若学习头贡献不稳，应收缩成固定预算评测方法与实证边界，避免把三项都包装成首创。分开投稿也应以科学问题、方法和证据有独立增量为前提。

## 4　真正需要跑的基准与模型

优先用 [Scorio 作者指南](https://mohsenhariri.github.io/posts/2026-08-27-scorio-reasoning-datasets.html)、[Trace 卡](https://huggingface.co/datasets/harimo/scorio-trace/blob/main/README.md)、[Lite 文件](https://huggingface.co/datasets/harimo/scorio-lite/tree/main) 确认真实逐题数据。它们提供的是重复推理记录。把同一批记录反复模拟不同抽签不增加独立题量，Meta、Lite 与全量 token 版本也不能相加。

| 役别 | 题库和原始规模 | 同一题上实际比较的候选 | 取舍 |
|---|---|---|---|
| 立即启动 | Trace 的 AIME 2025，30 题 | Qwen3-30B-A3B-Thinking-2507、gpt-oss-20b medium、Phi-4-reasoning | 7,200 条既有记录，三对共享。已见，仅开发 |
| 跨骨干确认候选 | Trace 的 BrUMO 2025、HMMT 2025 年 2 月，各 30 题 | 同上三款，含三方直接选一 | 数学小样本，保留小库置信不足的结果 |
| 大规模确认候选 | Lite 的 SuperGPQA，72 领域 × 50 题 | Qwen3.6-35B-A3B、gpt-oss-20b medium 为主。另报 low、high，四配置联合选择 | 3,600 题，约束跨领域结论。含两个骨干，不能说四个独立模型 |
| 新近数学迁移 | Lite 的 CMIMC 2025、SMT 2025、HMMT 2026 年 2 月，40、53、33 题 | 同 Lite 的两骨干与四配置 | 126 题。AIME 2026、HMMT 2025 年 11 月属于 I1，用途另列 |
| 代码跨域验证 | [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) v6 预锁 180 题与 [HumanEval](https://github.com/evalplus/evalplus) 原版 164 题 | Qwen3.8-27B、gpt-oss-20b medium、Phi-4-reasoning | 需要现成一致记录或额外算力。前者仿 SpecEval 分层，后者提供与序贯论文的接口 |
| 智能体与单次对照 | 原 τ² 零售、航空 131 题，另核 [Titrate 仓库](https://github.com/JundaHe/titrate-replication) 的逐试次 Terminal-Bench。MMLU-Pro、MuSR 作 k=1 对照 | 原系统 ID，完整记录存在时才做同协议比较 | 判断能否扩展到真实工具轨迹及传统选模。无逐次顺序的总通过数只用于概率指标 |

**数量核算。** 三组公开确认候选原始共 3,786 题。Trace 两套三候选共 14,400 条，Lite 四配置的 SuperGPQA 1,152,000 条、三套数学题 40,320 条，共 1,206,720 条已有回答。先只取 Lite 主对时合计 610,560 条。以上都是重叠、缺失审计前的库存数。代码补采若做三模型、每题 20 次，共 20,640 个原始回答位置。没有现成授权或算力时不要自动消费。不能将公开池内政策少读的比例当作已节省的真实服务费。

模型参数应同时报告总量和激活量。官方卡提供 [Phi-4-reasoning 14B 稠密](https://huggingface.co/microsoft/Phi-4-reasoning)、[gpt-oss-20b 约 21B 总量、3.6B 激活](https://huggingface.co/openai/gpt-oss-20b)、[Qwen3-30B-A3B-Thinking-2507 30.5B 总量、3.3B 激活](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507)、[Qwen3.6-35B-A3B 35B 总量、3B 激活](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)、[Qwen3.8-27B 稠密](https://huggingface.co/Qwen/Qwen3.8-27B)。选它们是为了可验证的重复数据、近代模型和结构差异。没有依据把任何一个指定为所有基准上的当前冠军。模型本身的榜单成绩与评测算法的最优性是两张表。

## 5　哪些结果会改变投资决定

- **先筛数学价值。** 同一账本上被消掉的条件方差是期望 MSE 改善的可观测信号。若在开发域中相对原始方差几乎可以忽略，应优先查中心学习或分组，降低对积分本身的宣传。
- **再筛实际价值。** 同时比较真实胜者集合外误选、选择遗憾、可作出有保证决定的比例。MSE 降低不保证三个指标同时改善。只靠永远拒判获得高安全性没有部署价值。
- **最后筛外推。** 重点看来自其他题库、其他候选和不同解码设置的冻结迁移，分开报告每个库。代码域和工具域未跑通时，标题和结论限于已有静态任务，不能声称跨智能体泛化。
- **投稿门槛建议。** 至少能给出一个超出通用抽样定理的可审查推导、一个不依赖当前真值的可训练目标、跨多种真实候选的预注册对照及负结果。若只在单个 30 题库表现好，或所有优势由全判和偶发漏读驱动，暂不主张 AI 顶会成熟度。若只有对自身变体的增益，仍需继续与外部强基线比较。

本次另附的小规模核验脚本只枚举数学算例。已通过 12 组均值、方差、权重缩放、等权与全判测试，还核查了风险矩阵交叉项、可合并预算边界与十个小总体的二元置信序列。分段积分使用有理数与 90 位精度对数。这些算例不包含真实模型性能。本文给出的所有新实验均为待执行设计。

