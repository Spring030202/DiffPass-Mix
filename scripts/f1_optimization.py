"""Exploratory, offline F1 task-group cross-validation after the original replay lock.

No task answers are shared between training and validation. The only fitted
object crossing a fold boundary is a name selected from a fixed menu.
"""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from adv_policy import protect
from diffpass.riskfirst import weights
import f1_replay as f1
from f1_replay import require
from rf_joint import posterior
from rf_mix import decide
from rf_rolling import pooled

ROUNDS = {
    "Mix-v1": ("SparseShrink", "MissingFallback"),
    "Mix-v2": ("PairCov", "ArmJoint", "KeepPair", "MissingPair"),
    "Mix-v3": ("FlatCost", "SmoothCost"),
}
HYPOTHESES = {
    "Mix-v1": "预测稀疏时降低逐臂差异有望减少残差方差。固定 Mix 优先级、配对和账本。每题两侧已读次数较小值除以 k 得到 r。SparseShrink 的预测为 r×原预测＋(1−r)×两侧合并预测。MissingFallback 仅当任一侧缺历史才切换到合并预测。",
    "Mix-v2": "历史不完整时两臂差异可能被夸大。固定原预测与权重，仅改变观测单元。PairCov 全配对，ArmJoint 全分臂，KeepPair 沿用至少十次双侧连续成功的原保护规则，MissingPair 对任一侧无历史的题强制配对。",
    "Mix-v3": "历史稀少可能造成首败成本估计偏差。FlatCost 将全部成本置为路径内均值。SmoothCost 以单臂已读次数除以 k 为权重，在原成本与路径内均值间线性插值。二者均重新计算配对与优先级。",
}
ABLATIONS = (
    "Mix",
    "NoHistory",
    "NoPrediction",
    "Adaptive",
    *(m for group in ROUNDS.values() for m in group),
)
FIELDS = "k rate n paths method stage history_cap cap prior_paid new_paid total_paid tokens amount_cny estimated_cny truth mse mse_x1e6 bias rmse sign_error vs_mix low high share_paired changed_pair interrupted_reads weight_ratio_p95 prediction_mse prior_only_bias prior_only_mse history_empty history_single history_fullboth census".split()
METRICS = "stage status candidate selected_rules paths n independent control_mse candidate_mse delta low high heldout_wins stable".split()
FOLD_METRICS = "stage fold role candidate selected n paths cap truth mse bias prior_paid new_paid vs_mix low high".split()
SCHEMA = {
    "ablation": FIELDS,
    "optimization_history": METRICS,
    "optimization_folds_results": FOLD_METRICS,
}
N_FOLDS = 4


def partition(ids):
    require(
        len(ids) == len(set(ids)) and len(ids) % N_FOLDS == 0, "unique whole task groups required"
    )
    order = sorted(
        range(len(ids)), key=lambda i: sha256(("f1-group-v1/" + ids[i]).encode()).digest()
    )
    fold = np.empty(len(ids), dtype=int)
    for j, i in enumerate(order):
        fold[i] = j % N_FOLDS
    return fold


def initialize(out, ids):
    out = Path(out)
    ids = list(ids)
    require(
        out.resolve() == f1.OUT.resolve() and len(ids) == 64 and f1.DROP in ids, "F1 registry only"
    )
    out.mkdir(exist_ok=True, parents=True)
    folds = partition(ids)
    spec = dict(
        method="Mix-original",
        hypotheses=HYPOTHESES,
        choices=ROUNDS,
        ablations=ABLATIONS,
        objective="W2 k10, b30. No acquisition. No independent confirmation.",
        grouping="SHA256('f1-group-v1/'+task_id) sorted then round-robin; both arms and all trials stay together. Pilot excluded.",
        selection="Each training fold uses the smallest training MSE, retaining Mix on ties. No per-task data leave the fold.",
        scoring="Four fresh 16-task evaluations, weighted average of per-draw estimates. Separate random streams per fold, phase and window.",
        testing="Three paired control-minus-candidate loss contrasts, Bonferroni 95% conditional MC intervals. Exploratory, not population inference.",
        stability="A positive simultaneous lower endpoint and a strictly smaller held-out MSE in at least three folds. This is an exploratory diagnostic, never independent evidence.",
        stop="Three isolated rounds, no further search. If primary census, skip adaptive selection and mark its effect as unidentified.",
        interval_policy="No coverage transfer to changed samplers. Preserve original interval diagnostics.",
        diagnostic="NoPrediction keeps the priority HT residual estimator with zero prediction. prior_only_mse scores the W1 prediction without any correction or W2 reads. Adaptive starts at zero and equals Pooled.",
        paths=f1.R,
        folds=N_FOLDS,
        source_sha256=f1._hash_file(Path(__file__)),
        protect_sha256=f1._hash_file(Path(__file__).with_name("adv_policy.py")),
    )
    f1._write_once(
        out / "optimization_plan.json",
        (json.dumps(spec, ensure_ascii=False, indent=2) + "\n").encode(),
    )
    df = pd.DataFrame(dict(task_id=ids, held_out_fold=folds))
    f1._write_once(out / "optimization_folds.csv", df.to_csv(index=False).encode())
    for key, cols in SCHEMA.items():
        dest = out / (key + ".csv")
        if not dest.exists():
            pd.DataFrame(columns=cols).to_csv(dest, index=False)
    state = out / "optimization_status.json"
    if not state.exists():
        state.write_text(
            json.dumps(
                {"status": "awaiting_locked_original", "independent": False, "requests": 0},
                indent=2,
            )
            + "\n"
        )


def variants(s, f, k, cap):
    """Every transformation depends exclusively on paid W1 successes and failures."""
    fit, pv = posterior(s, f, k)
    group, w, wp = decide(fit, pv, cap)
    design = (group, w, wp)
    aggregate = pooled(s, f, k)
    history = (s + f) / k
    support = history.min(2, keepdims=True)
    reliable = support > 0
    shared = np.broadcast_to(fit.cost.mean((1, 2), keepdims=True), fit.cost.shape)

    def shrink(scale):
        return replace(fit, mean=scale * fit.mean + (1 - scale) * aggregate.mean)

    yield "Mix", fit, design
    yield "SparseShrink", shrink(support), design
    yield "MissingFallback", shrink(reliable.astype(float)), design
    yield "NoPrediction", replace(fit, mean=np.zeros_like(fit.mean)), design
    for name, mask in (
        ("PairCov", np.ones_like(group)),
        ("ArmJoint", np.zeros_like(group)),
        ("KeepPair", group | protect(s, f)),
        ("MissingPair", group | ~reliable[:, :, 0]),
    ):
        yield name, fit, (mask, w, wp)
    for name, c in (
        ("FlatCost", shared),
        ("SmoothCost", history * fit.cost + (1 - history) * shared),
    ):
        modified = replace(fit, cost=c)
        yield name, modified, decide(modified, pv, cap)
    # After exactly one opening, the adaptive coefficient is zero. The pooled
    # paired estimator has a zero paired prediction and exactly this correction.
    yield (
        "Adaptive",
        aggregate,
        (np.ones_like(group), weights(aggregate, "arm"), weights(aggregate, "pair")),
    )


def diagnostic(a, group, w, wp, k):
    done = (a.successes == k) | (a.failures == 1)
    finished = np.where(group[:, :, None], done.all(2, keepdims=True), done)
    wasted = ((a.failures + a.successes) * (~finished)).sum((1, 2))
    weight = w.copy()
    weight[:, :, 0] = np.where(group, wp, weight[:, :, 0])
    weight[:, :, 1][group] = np.nan
    ratio = np.nanmax(weight, (1, 2)) / np.nanmin(weight, (1, 2))
    return dict(
        interrupted_reads=wasted.mean(),
        weight_ratio_p95=np.quantile(ratio, 0.95),
        share_paired=group.mean(),
    )


def evaluate(first, second, rate, stream=f1.STREAM, paths=f1.R, full=True):
    """No labels, costs or reference lengths enter the policy interface."""
    n, k = first.n, first.k
    require((second.n, second.k) == (n, k), "window mismatch")
    cap = f1.limit(n, k, rate)
    keys = f1.uniforms(stream, n, k, 0, paths)
    u = f1.uniforms(stream, n, k, 10, paths)
    a = f1.stage(first, cap, keys)["Mix"]
    ledger = a.successes, a.failures
    for z in ledger:
        z.setflags(write=False)
    before = a.successes + a.failures
    fields = dict(
        history_empty=((before == 0).all(2)).mean(),
        history_single=((before > 0).sum(2) == 1).mean(),
        history_fullboth=(a.successes == k).all(2).mean(),
    )
    draws = {}
    runner = {}
    predictions = {}
    diagnostics = {}
    for name, fit, unit in variants(*ledger, k, cap):
        if not full and name in ("NoPrediction", "Adaptive"):
            continue
        b = f1.priority(second, cap, u, fit, *unit)
        group = unit[0]
        if name == "Mix":
            mixed = group.copy()
            baseline = b
        if name in ("SparseShrink", "MissingFallback", "NoPrediction"):
            for key in ("successes", "failures", "threshold", "paid"):
                np.testing.assert_array_equal(getattr(b, key), getattr(baseline, key))
        if full:
            diagnostics[name] = dict(
                **diagnostic(b, *unit, k), changed_pair=(group != mixed).mean()
            )
            predictions[name] = fit.mean[:, :, 1] - fit.mean[:, :, 0]
        runner[name] = b
    if full:
        runner["NoHistory"] = f1.stage(second, cap, u)["Mix"]
        diagnostics["NoHistory"] = dict(share_paired=1.0)
        require(set(runner) == set(ABLATIONS), "missing variant")
    # Isolated scoring starts only after all current-window designs and reads.
    known, ff = second.reference()
    d = known.astype(int) @ [-1, 1]
    truth = d.mean()
    paid = min(cap, ff.sum())
    census = paid == ff.sum()
    rows = {}
    for name, b in runner.items():
        require(
            (b.paid == paid).all() and np.isfinite(b.estimate).all(), "cost or nonfinite estimate"
        )
        estimate = b.estimate
        if census:
            np.testing.assert_allclose(estimate, truth, atol=1e-12, rtol=0)
            estimate = np.full_like(estimate, truth)
        err = estimate - truth
        draws[name] = estimate
        prior = 0 if name == "NoHistory" else a.paid.mean()
        if name == "Mix":
            base = err**2
        cmp = f1.contrast(base, err**2, (len(ABLATIONS) - 1) * 9 if full else len(ABLATIONS) - 1)
        rows[name] = dict(
            k=k,
            rate=rate,
            n=n,
            paths=paths,
            method=name,
            stage=next((v for v, options in ROUNDS.items() if name in options), "reference"),
            cap=cap,
            history_cap=0 if name == "NoHistory" else cap,
            prior_paid=prior,
            new_paid=paid,
            total_paid=prior + paid,
            truth=truth,
            census=census,
            mse=(err**2).mean(),
            mse_x1e6=1e6 * (err**2).mean(),
            bias=err.mean(),
            rmse=np.sqrt((err**2).mean()),
            sign_error=np.mean(np.sign(estimate) != np.sign(truth)) if truth else None,
            vs_mix=cmp["delta"],
            low=cmp["low"],
            high=cmp["high"],
        )
        if full:
            visits = b.successes + b.failures
            tok, amount = second.costs(visits)
            estimated = second.estimated_cost(visits)
            rows[name].update(
                tokens=tok.mean(),
                amount_cny=amount.mean(),
                estimated_cny=estimated.mean(),
                **diagnostics[name],
            )
            draws[name + "_ledger"] = (b.successes + 128 * b.failures).astype("u1")
            if name in predictions:
                pred = predictions[name]
                prior_error = pred.mean(1) - truth
                rows[name].update(
                    prediction_mse=((pred - d) ** 2).mean(),
                    prior_only_bias=prior_error.mean(),
                    prior_only_mse=(prior_error**2).mean(),
                    **fields,
                )
    if full:
        draws["W1_ledger"] = (a.successes + 128 * a.failures).astype("u1")
    return rows, draws


def _subset(w, indices):
    return f1.Window(
        *(None if t is None else t[indices] for t in (w.grades, w.tokens, w.amount, w.estimated))
    )


def _choose(train, options):
    winner = "Mix"
    for name in options:
        if train[name]["mse"] < train[winner]["mse"] - 1e-15:
            winner = name
    return winner


def cross_validate(w1, w2, ids, paths=f1.R, stream=f1.STREAM):
    """The held-out fold only influences reporting, never rule selection."""
    require(len(ids) == w1.n == w2.n, "task group mismatch")
    folds = partition(ids)
    stash = {}
    per_fold = []
    original = np.zeros(paths)
    y = 0.0
    summaries = {name: np.zeros(paths) for name in ROUNDS}
    choices = {name: [] for name in ROUNDS}
    for fold in range(N_FOLDS):
        train, held = folds != fold, folds == fold
        require(not (train & held).any() and (train | held).all(), "overlap")
        tr, _ = evaluate(
            _subset(w1, train), _subset(w2, train), 30, f"{stream}_fold{fold}_train", paths, False
        )
        selected = {stage: _choose(tr, opts) for stage, opts in ROUNDS.items()}
        te, raw = evaluate(
            _subset(w1, held), _subset(w2, held), 30, f"{stream}_fold{fold}_held", paths, False
        )
        weight = held.mean()
        original += weight * raw["Mix"]
        y += weight * te["Mix"]["truth"]
        for stage, opts in ROUNDS.items():
            winner = selected[stage]
            summaries[stage] += weight * raw[winner]
            choices[stage].append(winner)
            for role, table in (("training", tr), ("heldout", te)):
                for candidate in ("Mix", *opts):
                    per_fold.append(
                        dict(
                            **{
                                x: table[candidate][x]
                                for x in FOLD_METRICS
                                if x in table[candidate] and x != "stage"
                            },
                            candidate=candidate,
                            selected=winner == candidate,
                            stage=stage,
                            fold=fold,
                            role=role,
                        )
                    )
        for name, v in raw.items():
            stash[f"fold{fold}_held_{name}"] = v
    stash["fold_mean_Mix"] = original
    rows = []
    for stage, values in summaries.items():
        stash["fold_mean_" + stage] = values
        score = f1.contrast((original - y) ** 2, (values - y) ** 2, len(ROUNDS))
        wins = sum(
            1
            for r in per_fold
            if r["stage"] == stage
            and r["role"] == "heldout"
            and r["selected"]
            and r["vs_mix"] > 1e-15
        )
        rows.append(
            dict(
                stage=stage,
                status="exploratory_group_cv",
                candidate="training_choice",
                selected_rules="|".join(choices[stage]),
                paths=paths,
                n=w1.n,
                independent=False,
                control_mse=score["control_mse"],
                candidate_mse=score["mix_mse"],
                delta=score["delta"],
                low=score["low"],
                high=score["high"],
                heldout_wins=wins,
                stable=bool(score["low"] > 0 and wins >= 3),
            )
        )
    return rows, per_fold, stash


def verify(out, ids, records):
    lock = json.loads((out / "replay_lock.json").read_text())
    data = sha256(
        json.dumps(
            [(k, records[k]) for k in sorted(records)], sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()
    require(
        lock["ids"] == list(ids) and data == lock["records_sha256"],
        "different data from original replay",
    )
    status = json.loads((out / "replay_manifest.json").read_text())
    require(
        status["status"] == "complete" and status["method"] == "Mix-original",
        "original not complete",
    )
    for filename, seal in status["files"].items():
        if isinstance(seal, dict):
            require(f1._hash_file(out / "replay" / filename) == seal["sha256"], "archive mismatch")
        else:
            require(f1._hash_file(out / filename) == seal, "original table mismatch")
    require(lock["source_sha256"] == f1._hash_file(Path(f1.__file__)), "original source changed")


def result_text(ablation, report):
    primary = ablation.query("k==10 and rate==30").set_index("method")
    original = primary.loc["Mix"]
    lines = [
        "# F1 原版误差与分组验证",
        "",
        "本页仅为探索性分析。所有正式题都已出现在原版主表中，没有独立确认样本，也没有增加推理请求。新方案不继承原区间的覆盖保证。原主表与 12 项比较单独保留。",
        "",
        f"主配置的 Mix MSE 为 {original.mse:.8g}，配对比例 {original.share_paired:.1%}。两侧都未读的题占 {original.history_empty:.1%}，仅一侧有历史的题占 {original.history_single:.1%}，两侧历史均全过的题占 {original.history_fullboth:.1%}。平均每条路径有 {original.interrupted_reads:.3f} 次读取未能完成所在观测单元。",
        "",
        "## 固定改动",
        "",
    ]
    for key, h in HYPOTHESES.items():
        lines.extend([f"**{key}**  {h}", ""])
    lines.extend(
        [
            "NoPrediction 保持原抽样与逆概率校正，只将预测置零。prior_only_mse 仅作预测诊断，不支付当窗读取费用。Adaptive 的首个校正系数仍为零，两窗内无法识别后续自适应收益。",
            "",
        ]
    )
    if original.census:
        lines.extend(
            ["原版主配置已经全判，本次所有等额策略均精确。跳过选型，保留其他预算的预定消融。", ""]
        )
    else:
        lines.extend(
            [
                "## 固定四折验证",
                "",
                "每折从 48 个训练任务中选择训练均方误差最低的规则，平局保留原版。在另 16 个任务上重新从空账本出发，按同一路径号合并四折估计。与折内重启的原版配对。每折 30% 上限按本折题数计算，和主表的 64 题整窗抽样协议分开。",
                "",
                "| 轮次 | 四折规则 | 原版 MSE | 候选 MSE | 差值同时 95% 区间 | 胜出折数 |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for x in report.itertuples():
            rules = x.selected_rules.replace("|", " / ")
            lines.append(
                f"| {x.stage} | {rules} | {x.control_mse:.7g} | {x.candidate_mse:.7g} | [{x.low:.7g}, {x.high:.7g}] | {x.heldout_wins}/4 |"
            )
        lines.extend(
            [
                "",
                "差值为原版减候选。区间仅反映冻结规则和当前回答池条件下的配对蒙特卡洛误差，三项同时校正。稳定性判据为至少三折改善且区间下界为正。",
            ]
        )
        stable = report[report.stable]
        if stable.empty:
            lines.append("本轮没有候选达到该判据，保留原版。")
        else:
            winner = stable.sort_values("candidate_mse").iloc[0]
            lines.append(f"满足该探索性判据且误差最低的是 {winner.stage}。该结果仍需独立验证。")
    lines.extend(
        [
            "",
            "全量消融见 [ablation.csv](ablation.csv)，全部训练与验证折（含失败候选）见 [optimization_folds_results.csv](optimization_folds_results.csv)。费用列为当窗回放等价成本。缺失核销时实付列留空，estimated_cny 仅为估费。",
        ]
    )
    return "\n".join(lines) + "\n"


def run(out, ids, rows):
    out = Path(out)
    ids = list(ids)
    initialize(out, ids)
    verify(out, ids, rows)
    raw = {}
    ablation = []
    with threadpool_limits(1):
        for k in f1.KSET:
            pair = [f1.window(ids, rows, start, k) for start in (0, 10)]
            for rate in f1.RATES:
                metrics, actions = evaluate(*pair, rate)
                with np.load(
                    out / "replay" / f"main_k{k}_b{rate}.npz", allow_pickle=False
                ) as original:
                    for method in (
                        "Mix",
                        "FlatCost",
                        "ArmJoint",
                        "PairCov",
                        "Adaptive",
                        "NoHistory",
                    ):
                        key = (
                            "restart_W2_opening" if method == "NoHistory" else "carry_W2_" + method
                        )
                        np.testing.assert_allclose(
                            actions[method], original[key][:, 0], rtol=0, atol=1e-12
                        )
                        np.testing.assert_array_equal(
                            actions[method + "_ledger"], original[key + "_ledger"]
                        )
                    np.testing.assert_array_equal(
                        actions["W1_ledger"], original["carry_W1_opening_ledger"]
                    )
                if k == 10 and rate == 30:
                    census = bool(metrics["Mix"]["census"])
                raw.update({f"k{k}_b{rate}_{m}": v for m, v in actions.items()})
                ablation.extend(metrics.values())
        if census:
            history = [
                dict(stage=s, status="unidentified_primary_census", independent=False)
                for s in ROUNDS
            ]
            fold_rows = []
        else:
            pair = [f1.window(ids, rows, start, 10) for start in (0, 10)]
            history, fold_rows, cv = cross_validate(*pair, ids)
            raw.update(cv)
    tables = {
        "ablation": ablation,
        "optimization_history": history,
        "optimization_folds_results": fold_rows,
    }
    frames = {k: pd.DataFrame(values, columns=SCHEMA[k]) for k, values in tables.items()}
    for name, df in frames.items():
        p = out / (name + ".csv")
        data = df.to_csv(index=False).encode()
        if p.read_bytes() == pd.DataFrame(columns=SCHEMA[name]).to_csv(index=False).encode():
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(p)
        else:
            f1._write_once(p, data)
    archive = out / "optimization_draws.npz"
    if archive.exists():
        with np.load(archive, allow_pickle=False) as ref:
            require(set(ref.files) == set(raw), "optimization archive changed")
            for key, val in raw.items():
                np.testing.assert_array_equal(val, ref[key])
    else:
        tmp = archive.with_suffix(".part.npz")
        np.savez_compressed(tmp, **raw)
        tmp.replace(archive)
    (out / "FAILURE_ANALYSIS.md").write_text(
        result_text(frames["ablation"], frames["optimization_history"])
    )
    status = dict(
        status="exact_primary" if census else "exploratory_group_cv",
        requests=0,
        independent=False,
        raw_sha256=f1._hash_file(archive),
        original_manifest_sha256=f1._hash_file(out / "replay_manifest.json"),
        tables={name: f1._hash_file(out / (name + ".csv")) for name in SCHEMA},
    )
    (out / "optimization_status.json").write_text(json.dumps(status, indent=2) + "\n")
    return frames
