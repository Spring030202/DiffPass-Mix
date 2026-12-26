# 数据来源和复算说明

> [完整复算包](DiffPass-Mix.zip)保留多级目录、全部数值表和原始冻结文件。下文命令与包内路径以解压后的 DiffPass-Mix 为根目录。

## 哪些结果能复算

| 证据 | 仓库内的输入 | 验证方式与边界 |
|---|---|---|
| F1 前各项实验 | [历史清单](reports/history_inventory.csv)中的 60 张表 | 检查哈希、行数和已有指标。未带早期全量原始回答和完整旧版环境，无法重新生成全部历史轨迹。 |
| 两组 F1 | 001（包内 `data/prefixes_1.csv`）、002（包内 `data/prefixes_2.csv`）、题号和分折（包内 `data/groups.csv`） | 仅保留题序、臂、试次和通过标记。首次失败后不补写。复算 38 个常规设置、两组消融和 002 的 10% 探索。开发选型及先导只保留归档结果。 |
| Mix-R 的成本研究 | 上述前缀、原来两法的判定账本、英文旧池（包内 `outputs/english/inputs`） | [复算脚本](scripts/mix_cost_reproduce.py)重建 14 张结果表。历史费用相关指标不参与复算。 |
| I1 独立验证 | [数据版本](reports/sources.json)、判分矩阵（包内 `outputs/mix_independent_v1/pools`）、[准入哈希](reports/admission.json) | 按原试次顺序读取，不下载原文。 [冻结注册表](reports/algorithm.json)中 29 个文件逐个校验，运行时优先导入冻结副本。 |
| PairStrata 失效分析 | I1 与 Mix-R 重建的路径 | 逐路径重建并比较 AIME、物理与条件风险分解。重复回答检查保留[原始统计](reports/response_checks.csv)，从二值判定无法复查文本重复。 |

完整性清单（包内 `evidence.json`）记录仓库快照中每份材料的 SHA-256，不含清单自身。成本研究清单（包内 `bundle.json`）校验本次整理后的复算输入。独立实验的 [开分前锁](reports/prescore.json)和冻结目录保持原字节。它们反映本地记录的时间和内容，未使用第三方时间戳。原始离线包的 SHA-256 如下。

| 来源 | SHA-256 |
|---|---|
| Mix-R | `8d3a57bc70a1b0c4ae02d65fb32f2b6bff0b063925377057208c592255e931ae` |
| I1 | `87ef79c1566c520152130e004aa930ad542e2ab2c455652e699909cf6b72cb3a` |

发布时移除了 F1 费用和令牌列，顶层两个成本研究加载器与事后风险脚本改为读取本仓库的四列前缀。更新了相应文件摘要、说明和快速测试入口，独立验证的原始冻结文件未变。正式抽样、触发规则、校准数值和随机流均沿用原设计。每次复算按数值容差核对 CSV，逐路径压缩文件的字节摘要另行记录。I1 对比时不把压缩文件摘要列当作数值结果。

## 保留中间结果

通常运行 `python -B reproduce.py all` 即可。若确实需要把路径保留下来，在一份独立副本中安装 依赖（包内 `requirements-i1.txt`），于根目录顺序执行以下命令。直接运行会写入该副本的 outputs 目录。不要在两轮之间替换数据。

```sh
export PYTHONPATH=src:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
python -B f1/verify.py
python -B scripts/recheck_f1.py
python -B scripts/mix_cost_reproduce.py
python -B scripts/mix_independent_run.py run --workers 4
python -B scripts/mix_independent_verify.py
python -B compare.py
python -B scripts/i1_aime_explain.py
python -B scripts/i1_physics_explain.py
python -B scripts/i1_mix_risk.py
python -B scripts/i1_pair_figure.py
python -B scripts/result_figure.py
```

每组 F1 先导、采集和开发筛选已结束。这里的重放不重新请求模型。稀有事件筛查、5 万次配对回放、2 万次积分和收缩使用不同种子，不能直接拿不同流中的两个点估计计算改善。

## 原数据的额外核查

I1 每个数据集的来源、模型标识与固定版本见[数据表](reports/INDEPENDENT.md)。如需复查公开原文，可在另一份副本中运行 `python -B scripts/mix_independent_fetch.py` 下载清单中的公开 Parquet，之后执行 `python -B scripts/mix_independent_questions.py` 和 `python -B scripts/i1_response_audit.py`。仅此选做步骤需要访问外部数据站点。公开档案较大，受各自发布方的使用条件约束。若需要从下载结果重新提取判分，可以在该副本中执行 `python -B scripts/mix_independent_run.py open`，会重写该副本的准入时间和判分文件。

题目排重的原始扫描程序作为开分前锁的一部分保留。重新运行它还需要早期题库以及原工程中的 external_overlap、pros_source 等依赖。仓库提供[首次排重结果](reports/OVERLAP.md)、候选匹配和哈希清单。任何只读判分重放均不要求这些额外文件。复算验证的是已有判定上的抽样方法，无法复核供应商实际模型版本或预训练语料。
