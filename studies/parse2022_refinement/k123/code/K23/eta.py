"""K2、K3 或 K1 单种子开发验证进度。只估算何时能看到结果，不预测能否胜出。

python eta.py --run /path/to/output/K2
仅使用本地训练日志和已完成验证的耗时，无需 GPU 或模型。
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

STEPS = (2000, 4000, 6000, 8000, 10000)
BLOCK = 500
IDS = {f"V{i:02d}" for i in range(1, 17)}


def _json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _seconds(x, source, *, positive=False):
    value = float(x)
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{source} 的耗时无效")
    return value


def _step(x):
    value = float(x)
    if not math.isfinite(value) or not value.is_integer() or not 0 <= value <= STEPS[-1]:
        raise ValueError(f"无效训练步数 {x}")
    return int(value)


def _blocks(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = []
    for index, row in enumerate(rows, 1):
        if _step(row["step"]) != index * BLOCK:
            raise ValueError("training.csv 应每 500 步一行，步数须连续且无重复")
        times.append(_seconds(row["seconds"], "training.csv", positive=True))
    return times


def _validated(path):
    if not path.is_file():
        return False
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(IDS) or {r["case"] for r in rows} != IDS:
        raise ValueError(f"{path.name} 缺少完整的 16 例记录")
    return True


def estimate(folder):
    """Return remaining durations in seconds. None means insufficient evidence.

    ETA assumes uninterrupted future work at the most recent median block
    speed. Timings include full-volume validation and scoring. A validation
    currently in progress is charged in full because its progress is unknown.
    """
    folder = Path(folder)
    cfg_path = folder/"config.json"
    if not cfg_path.is_file():
        raise ValueError("尚无 config.json。请指定 K2、K3 或 K1 训练子目录，若仍在排队请待启动后再查看")
    cfg = _json(cfg_path)
    arm = cfg.get("arm")
    if arm not in ("K2", "K3", "K1") or cfg.get("demo") is not False or cfg.get("final", 10000) != 10000:
        raise ValueError("只接受正式 10,000 步 K2、K3 或 K1 运行，排除合成演练和其他组别")

    times = _blocks(folder/"training.csv")
    committed = len(times)*BLOCK
    status = folder/"status.json"
    progress = _json(status) if status.is_file() else {}
    if progress.get("arm", arm) != arm:
        raise ValueError("status.json 与 config.json 组别不符")
    current = _step(progress.get("step", committed))
    if current > committed + BLOCK:
        raise ValueError("状态步数与 training.csv 不一致，请在同一运行目录重试")
    current = max(current, committed)

    measured = {}
    completed = []
    for step in STEPS:
        timing = folder/f"timing_{step:05d}.json"
        if _validated(folder/f"val_{step:05d}.csv"):
            completed.append(step)
        if step in completed and timing.is_file():
            info = _json(timing)
            if _step(info.get("step", step)) != step:
                raise ValueError(f"{timing.name} 步数不符")
            measured[step] = _seconds(info["seconds"], timing.name, positive=True)
    if completed != list(STEPS[:len(completed)]) or (completed and completed[-1] > current):
        raise ValueError("验证顺序与训练进度不一致，请检查目录是否包含其他运行的文件")
    pending = [s for s in STEPS if s not in completed]
    if pending and current > pending[0]:
        raise ValueError("已越过计划验证步数，缺少较早轮次的完整病例表")
    # Step zero verifies identity. It is not timed like a trained model.
    val_seconds = median(measured.values()) if measured else None
    train_rate = median(times[-4:])/BLOCK if times else None

    def remaining(goal):
        if goal is None:
            return None
        count = sum(step <= goal for step in pending)
        if not count:
            return 0.
        n = max(0, goal-current)
        if val_seconds is None or (n and train_rate is None):
            return None
        return n*(train_rate or 0.) + count*val_seconds

    nxt = pending[0] if pending else None
    return dict(
        arm=arm, step=current, completed_block_step=committed, completed_validations=completed,
        next_validation_step=nxt, awaiting_validation=bool(nxt and current == nxt),
        n_train_blocks=len(times), rate_blocks=min(4,len(times)), train_s_per_step=train_rate,
        validation_s=val_seconds, n_validation_timings=len(measured),
        eta_next_start_s=((nxt-current)*train_rate if nxt and train_rate is not None else None),
        logged_train_s=sum(times), logged_validation_s=sum(measured.values()),
        eta_first_2000_s=remaining(STEPS[0]), eta_next_validation_s=remaining(nxt),
        eta_final_10000_s=remaining(STEPS[-1]),
    )


def _duration(seconds):
    if seconds is None:
        return "暂无可靠估计"
    hours, rest = divmod(math.ceil(seconds), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours} 小时 {minutes} 分 {secs} 秒"


def describe(data):
    done = data["completed_validations"]
    nxt = data["next_validation_step"]
    lines = [
        f"{data['arm']} 训练日志已到 +{data['step']:,} / 10,000 步，完整验证 {len(done)} / 5 轮。",
    ]
    if data["n_train_blocks"]:
        lines.append(f"最近一次完整训练块结束于 +{data['completed_block_step']:,} 步。")
    if nxt is None:
        lines.append("五轮整例验证表均已生成。请查看 report/REPORT.md 确认结果。")
        return "\n".join(lines)
    if not data["n_train_blocks"]:
        lines.append("尚无完整的 500 步训练记录，暂不外推速度或剩余时间。")
        return "\n".join(lines)
    lines.append(f"最近 {data['rate_blocks']} 个 500 步训练块的中位速度"
                 f"为每步 {data['train_s_per_step']:.3f} 秒。")
    if data["awaiting_validation"]:
        lines.append(f"已到 +{nxt:,} 步验证点。进行中的验证按整轮计入，剩余时间可能高估。")
    else:
        lines.append(f"距离 +{nxt:,} 步开始整例验证约 {_duration(data['eta_next_start_s'])}。")
    if data["n_validation_timings"]:
        lines.append(f"已记录 {data['n_validation_timings']} 轮训练后整例验证耗时，"
                     f"16 例验证和评分的中位耗时为 {_duration(data['validation_s'])}。")
        lines.append(f"距离 +{nxt:,} 步整例结果约 {_duration(data['eta_next_validation_s'])}。")
        lines.append(f"距离 +10,000 步终点及全部剩余验证约 {_duration(data['eta_final_10000_s'])}。")
    else:
        lines.append("尚无整轮训练后验证计时，暂不预测结果产出时间或含验证的总剩余时间。"
                     "零步一致性复核不参与估算。")
    lines.append("估算从最近日志步数起算，假定持续运行。未计入离线缓存、排队、中断、重做、"
                 "保存和报告等开销。硬件负载变化可能影响速度。用时无法预测得分。")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="含 config.json 的 K2、K3 或 K1 子目录")
    args = parser.parse_args()
    try:
        print(describe(estimate(args.run)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
