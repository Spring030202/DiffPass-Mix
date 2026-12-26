# Mix-R 第一次独立英文验证

> [完整复算包](../DiffPass-Mix.zip)保留多级目录、全部数值表和原始冻结文件。下文命令与包内路径以解压后的 DiffPass-Mix 为根目录。

**结论是未复现 F1 上的领先。** 4 个独立题库合计 436 题，15% 和 20% 两档共 8 个主设置。Mix-R 对各设置最强原方法为 **0 胜、2 平、6 负**。收缩消融为 **0 胜、3 平、5 负**。两个方案都维持冻结。现有结果不支持把它们替换为默认方法，也不支持 SOTA 声明。

这次有两个问题要分开。作为自动启用的完整方法，Mix-R 在新题上没有赢。对于“上一窗几乎没有成功，下一窗出现少量新成功”这个更窄的假设，主设置里没有出现同时触发且有真实全过题的路径，仍然缺少直接验证。10% 额外压力测试则暴露了过早触发的风险。

[开分前约定](INDEPENDENT_PLAN.md) · [只读算法与文件哈希](algorithm.json) · [开分前锁](prescore.json) · [题目排查](OVERLAP.md) · [逐格判定](independent_decisions.csv) · [全方法结果](independent_methods.csv) · [成对比较](independent_comparisons.csv)

## 主结果

用每道题每款模型十次全部通过的指示量计算固定回答池的全过率差 B−A。目标是低成本地估准这一差值。表内均方误差 MSE 乘以 10⁶，越小越好。主设置每格 10,000 条随机路径。表中的“已读”给出首窗和目标窗的实际读取数。“区间”是最强对照 MSE 减 Mix-R MSE 的配对同时 95% 区间。负值表示 Mix-R 较差。

| 题库 | 每窗预算 | 已读 W1 / W2 | 触发率 | Mix-R | 加收缩 | 当格最强原方法 | 区间 |
|---|---:|---:|---:|---:|---:|---|---|
| CodeContests | 15% | 420 / 420 | 0% | 10.725 | 10.725 | RollingGate 0.263 | [−11.244, −9.680] |
| CodeContests | 20% | 525 / 533 | 0% | 0 | 0 | 全判并列 | [0, 0] |
| Olympiad Physics | 15% | 708 / 708 | 0% | 381.566 | 381.566 | PairStrata 355.208 | [−46.178, −6.538] |
| Olympiad Physics | 20% | 944 / 944 | 0% | 178.568 | 178.568 | PairStrata 159.527 | [−28.567, −9.514] |
| HMMT 2025 年 11 月 | 15% | 76 / 90 | 100% | 0.0290 | 0 | SRS 等 0 | [−0.0308, −0.0272] |
| HMMT 2025 年 11 月 | 20% | 76 / 103 | 100% | 0 | 0 | 全判并列 | [0, 0] |
| AIME 2026 | 15% | 90 / 90 | 0% | 1,979.003 | 1,979.003 | SRS 800.526 | [−1,287.249, −1,069.705] |
| AIME 2026 | 20% | 120 / 120 | 0% | 381.947 | 381.947 | PairStrata 0.0753 | [−398.048, −365.695] |

**哪些是原 Mix 的收益？** 物理题 15%、20% 和 AIME 15% 三格分别比 FlatCost 低 9.43%、18.29%、50.29%。这三格未触发，结果与原 Mix 逐路径相同。三格均有更好的原方法。只与 FlatCost 比较会高估新规则的贡献。

## 为何没有复现

| 题库 | W1 全过 A / B | W2 全过 A / B | W2 真差（百分点） | 目标窗发生过全过状态变化的情况 |
|---|---:|---:|---:|---|
| CodeContests | 0 / 18 | 1 / 18 | +12.143 | 3 个题臂从未全过变为全过 |
| Olympiad Physics | 42 / 34 | 44 / 30 | −5.932 | 14 个新全过题臂 |
| HMMT 2025 年 11 月 | 0 / 0 | 0 / 0 | 0 | 没有全过题臂 |
| AIME 2026 | 3 / 2 | 4 / 3 | −3.333 | 2 个新全过题臂 |

上表给出完整判分池，算法控制器只见已经付费读取的前缀。一个题臂指一道题与一款模型的组合。触发条件为已读的完整全过题臂总数至多一个。

1. **有新成功的三库都未在主预算启用稀疏规则。** 共 60,000 条主设置路径退回原 Mix。CodeContests 中 A 侧很稀有，但 B 侧的历史成功已足以关闭开关。
2. **触发的 HMMT 没有真正例。** 另 20,000 条路径全部触发，但目标为零。15% 下已读完 W1，所以收缩方案的中心为零，和 SRS 一样精确。20% 已读完两个窗口。这里没有检验“少漏成功题”。
3. **AIME 20% 的差距可逐路径复核。** W1 120 次已能全判，W2 需要 140 次。目标窗两侧分别有 4、3 个全过结果，仅一道题的两臂最终全过状态不同。PairStrata 在 10,000 条路径中每次都读全所有成功题臂。Mix-R 有 27.33% 的路径漏读，RMSE 为 1.954 个百分点，PairStrata 为 0.027 个百分点。使用另一套排序、分层、累计扣费与估计计算，复核全部路径，MSE 仍为 0.07534。详见[复核脚本](../scripts/mix_independent_verify.py)和[检查摘要](checks.json)。
4. **紧预算下的反例。** AIME 10% 时，1,914/10,000 条路径触发。原 Mix、Mix-R、收缩消融的 MSE 分别为 5,101.87、6,467.12、6,525.16。Mix-R 平均漏读量从 4.067 降为 3.991 个题臂，但 MSE 增加 26.76%。在这批固定路径上，读取到更多成功题仍不足以保证差值估计更准。未改阈值或权重。

## 稳健性与区间

- 同一题库内把剩余试次按每 20 次一对切分，互不重叠，每对从空历史重启。四库另有 10 对窗口，按 10%、15%、20% 形成 30 格，每格 2,000 条路径。两个方案都没有一格严格低于该格所有原方法。复用同一批题的后续窗口只用于重复性检查。
- 30% 补充档的首对窗口在 CodeContests、HMMT 和 AIME 全判。物理题尚未全判，Mix-R 的 MSE 为 4.087，PairStrata 为 1.405。
- 6 个未全判主设置中，两个方案沿用校准区间，覆盖率介于 96.69% 与 100% 之间。AIME 15% 时原 Wald 仅覆盖 53.62%，校准后覆盖 99.93%，平均总宽度达 20.83 个百分点，真差绝对值只有 3.33 个百分点。校准有代价，且 CodeContests 从试次 60 开始的 10% 档覆盖仅 94.30%。这些数字不能证明新任务上的置信区间总是可靠。
- 每格共用配对路径。按开分前的 2 个方案 × 5 库 × 2 主预算 × 13 法共 260 个比较校正，保留被降级题库的校正份额。判胜要求对全部 13 法的下界均大于零。区间只衡量给定真实判分池时的随机抽样误差。不能把上万次回放当作上万道独立题。其他预算和后续窗口只作描述。

## 数据与独立性

**选择规则。** 只使用公开真实模型输出附带的逐次成败标签。按来源中的题序、每题原样本序构造两个不重叠的十次窗口。所有候选共用原始模型回答。CodeContests 使用 correct，其他来源使用 score，逐项验证为二值。两臂题号和题干一致。没有使用新付费调用、补造后缀或重新训练。没有按开分后的好坏替换题库。下表的列名遵循发布者标识，链接指向锁定的版本。

| 发布题库 | A | B | 题数 × 每臂试次 | 用途 |
|---|---|---|---:|---|
| CodeContests | [Llama 3.3 8B](https://huggingface.co/datasets/hazyresearch/CodeContests_with_Llama_3.3_8B_Instruct_SCORED_RESULTS/tree/8900e024aa88806807ce5b7fa15c6aa3dd442aad) | [Llama 3.3 70B](https://huggingface.co/datasets/hazyresearch/CodeContests_with_Llama_3.3_70B_Instruct_SCORED_RESULTS/tree/950c7bb793abed8ebd949e9fc16a5c6493de357b) | 140 × 100 | 独立 |
| Olympiad Physics | [Qwen8B GRPO](https://huggingface.co/datasets/violetxi/olympiad_physics_stage1_qwen8b_grpo/tree/7d46a4462cbc7711a89d2590a6073cefc3de1e83) | [Qwen8B OPSD](https://huggingface.co/datasets/violetxi/olympiad_physics_stage1_qwen8b_opsd/tree/30a37d79a42bc64934d56616a39d95d120c8051b) | 236 × 64 | 独立 |
| HMMT 2025 年 11 月 | [Qwen8B GRPO](https://huggingface.co/datasets/violetxi/hmmt-nov-2025_stage1_qwen8b_grpo/tree/b96ea74d0d1e6b6889e9c69b758d4d53351e2d55) | [Qwen8B OPSD](https://huggingface.co/datasets/violetxi/hmmt-nov-2025_stage1_qwen8b_opsd/tree/8fcfadd9e66c4394d49f569361726b478751b4ae) | 30 × 64 | 独立 |
| AIME 2026 | [Qwen8B GRPO](https://huggingface.co/datasets/violetxi/aime26_stage1_qwen8b_grpo/tree/55486cff3968fc3359853260d5a1e81e925e5df2) | [Qwen8B OPSD](https://huggingface.co/datasets/violetxi/aime26_stage1_qwen8b_opsd/tree/d0259e53c4dc768c723d87aad45276da2577a800) | 30 × 64 | 独立 |
| IMO-AnswerBench | [Qwen8B GRPO](https://huggingface.co/datasets/violetxi/imo-answerbench_stage1_qwen8b_grpo/tree/09c925c6c0fb0ffc07e9cc3505b2b02362106021) | [Qwen8B OPSD](https://huggingface.co/datasets/violetxi/imo-answerbench_stage1_qwen8b_opsd/tree/4884a4088820da5e3c2c98235a8d327fb18d6d29) | 400 × 64 | 仅敏感性 |
| LiveCodeBench v5 | [Qwen8B GRPO](https://huggingface.co/datasets/violetxi/lcb_v5_stage1_qwen8b_grpo/tree/14f745ff094ebc24acd816d16b617967e6d400b3) | [Qwen8B OPSD](https://huggingface.co/datasets/violetxi/lcb_v5_stage1_qwen8b_opsd/tree/c4560008898d41fd54eb90064418c1dcd4ae0862) | 880 × 6 | 试次不足 |

模型具体权重版本、实际调用顺序、外部判分质量和逐次采样的独立性均未得到第三方保证。特别是 8B 的名称照录发布方文件。没有把模型名称当作自行核实的骨干版本。这里只比较同一公开回答池上的估计方法，不能由此断言某个基础模型整体更强。

**重叠处理。** 对 836 个候选题与项目 2,068 条旧题清单以及 12,526 条参考题做规范化匹配和近似筛查。IMO-AnswerBench 第 269 题与旧 AIME 2024 I-14 仅改变变量名，整库 400 题单列。该库首对窗口 15% 档 Mix-R 与收缩均为 3.083，最优 RollingGate 为 1.321，20% 全判。LiveCodeBench v5 每题每臂只有 6 次，开分前排除。其余四库未发现与旧库实质相同的题目。[重叠复核](OVERLAP.md)列出近似项和局限。方法开发相对于题集独立，不能排除未识别的改写或模型训练污染。

**档案质量。** 独立部分的 436 题含 65,888 个公开判分位置。按完整双窗分组可用 63,520 个，末尾剩余 2,368 个不拼接。CodeContests 覆盖两份发布文件全部 140 题，不等同于官方原始测试全集。原始测试编号 75 和 84 两臂共 400 个样本字符串为空，发布方全部判失败，按开分前规则保留。因此原始判分数不等于可核实的非空模型回答数。该库还包含同题难易版本。物理题的英文题面有共享上下文和后续小问，15 题上下文中包含中文题型标记。见[质量表](quality.csv)、[准入结果](admission.json)与[源文件摘要](sources.json)。

## 冻结和复算

- 冻结自原 Mix-R 脱敏复算包，源包 SHA-256 为 `8d3a57bc70a1b0c4ae02d65fb32f2b6bff0b063925377057208c592255e931ae`。直接导入 29 个封存文件中的[主候选](../scripts/mix_rare.py)、[收缩](../scripts/mix_cost_center.py)和[13 法入口](../scripts/f1_replay.py)。运行前后校验摘要，未改算法、阈值或校准。
- [开分前锁](prescore.json)的 SHA-256 为 `602cfbdce0386444504fb62c71b26977cfc022b45555257589d3adf4738816c1`。它记录本机时间、所有预定任务、数据版本和评测脚本摘要。没有第三方时间戳。独立部分 46 格、188,000 条路径，另有 10 格敏感性分析。总计 56 格、232,000 条路径、840 行方法指标和 1,456 次配对比较。
- 在配套复算包根目录运行下列命令，默认直接使用经哈希核验的匿名二值判分。不会向模型发出请求。完整题面和模型输出未放入包中，若需追查公开文件，按包内 README 的来源核验步骤操作。

```sh
python -B scripts/mix_independent_run.py run --workers 4
python -B scripts/mix_independent_verify.py
python -B compare.py
```

**研究决定。** 保持两个版本冻结，保留负结果。F1 的优势仍限于原固定题池。若将来另做验证，应事先明确稀有非零成功的检验目标，使用与新判分隔离的资格判定。不得再把本轮的四个题库当作未来版本未见过的盲测数据。

