# DiffPass · Mix 与 Mix-R

同一组题上，两款模型连续 *k* 次都答对的比例相差多少？在只够看一部分回答时，Mix 用上一轮实际读过的历史决定哪些题要同时评两个模型，哪些题适合分开抽样。Mix-R 在历史中几乎没有全过记录时提高长成功前缀的抽样优先级。两者使用同一个轨迹预算和残差校正。

**[阅读全部实验报告](REPORT.md)** · [算法、伪代码和推导](ALGORITHM.md) · [完整复算包](DiffPass-Mix.zip) · [包校验值](SHA256SUMS)

在 CFD 第二个模型对的 10% 与 20% 预算上，Mix-R 相对当时最强的 FlatCost 将均方误差降低 9.86% 与 5.67%。在随后冻结的四个独立题库、八个主设置上，Mix-R 对最强原方法为 **0 胜、2 平、6 负**。这组结果支持继续把 Mix 作为主方法、Mix-R 作为冻结候选、收缩作为单列消融。现有证据不足以宣称 SOTA。

![开发阶段与独立验证的逐设置 RMSE 对比，单位为百分点](benchmark.png)


## 查看代码和实验

| 研究内容 | 代码与结果 |
|---|---|
| Mix | [联合后验](scripts/rf_joint.py) · [配对或分臂](scripts/rf_mix.py) · [硬预算回放与阈值校正](scripts/f1_replay.py) |
| Mix-R | [稀疏规则和倾斜](scripts/mix_rare.py) · [收缩消融](scripts/mix_cost_center.py) · [原始配对比较](reports/cost_comparisons.csv) |
| 历次试验 | [早期研究与 E1–E3](reports/HISTORY.md) · [两组 F1](reports/F1.md) · [Mix-R 开发与消融](reports/MIX_R.md) |
| 独立验证 | [I1 结果](reports/INDEPENDENT.md) · [完整方法指标](reports/independent_methods.csv) · [配对区间](reports/independent_comparisons.csv) |
| 失效分析 | [PairStrata](reports/PAIRSTRATA.md) · [物理题分解](reports/PHYSICS.md) · [条件风险](reports/risk.csv) |

## 在本地复算

[下载完整复算包](DiffPass-Mix.zip)。网页的 scripts 和 reports 目录便于审阅源码和结果。压缩包保留运行所需的原始目录结构及所有 269 个文件，包含 141 张 CSV 表、冻结脚本与二值判定。解压后在 DiffPass-Mix 目录运行。依赖安装完成后无需网络或付费模型。

```sh
unzip DiffPass-Mix.zip
cd DiffPass-Mix
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-i1.txt
python -B reproduce.py check
python -B reproduce.py all --workers 4
```

[复算说明](REPRODUCTION.md)区分逐路径重放、历史汇总和需要原文的独立核查。仓库不包含密钥、原始题面、模型回答或付费账单。
