# Mix 与 Mix-R 源码导读

[总报告](../REPORT.md) · [算法推导](../ALGORITHM.md) · [完整复算包](../DiffPass-Mix.zip)

从 [联合后验](rf_joint.py)、[配对决策](rf_mix.py) 和 [预算回放](f1_replay.py) 开始阅读。后续改动见 [稀疏判定和优先级](mix_rare.py) 与 [收缩消融](mix_cost_center.py)。

[F1 核验](recheck_f1.py) · [成本验证](mix_cost_validate.py) · [独立验证](mix_independent_run.py) · [独立复核](mix_independent_verify.py)

本目录将不同子包中的源码集中展示。实际运行请解压仓库根目录的完整复算包，保留其原始包结构、输入和冻结目录，按 [复算说明](../REPRODUCTION.md) 执行。
