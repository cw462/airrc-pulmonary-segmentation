"""K1 单种子开发验证进度。只估算何时能看到结果，不预测能否胜出。

python eta.py --run /path/to/output/K1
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
        raise ValueError("尚无 config.json。请指定 K1 训练子目录，若仍在排队请待启动后再查看")
    cfg = _json(cfg_path)
    if cfg.get("arm") != "K1" or cfg.get("demo") is not False or cfg.get("final", 10000) != 10000:
        raise ValueError("只接受正式 10,000 步 K1 运行，排除合成演练和其他组别")

    times = _blocks(folder/"training.csv")
    committed = len(times)*BLOCK
    status = folder/"status.json"
    current = _step(_json(status)["step"]) if status.exists() else committed
    if current > committed + BLOCK:
        raise ValueError("状态步数与 training.csv 不一致，请在同一运行目录重试")
    current = max(current, committed)

    measured = {}
    initial = None
    completed = []
    for step in (0, *STEPS):
        timing = folder/f"timing_{step:05d}.json"
        if step and _validated(folder/f"val_{step:05d}.csv"):
            completed.append(step)
        if timing.is_file():
            info = _json(timing)
            if _step(info.get("step", step)) != step:
                raise ValueError(f"{timing.name} 步数不符")
            value = _seconds(info["seconds"], timing.name, positive=True)
            if step == 0:
                initial = value
            elif step in completed:
                measured[step] = value
    if completed != list(STEPS[:len(completed)]) or (completed and completed[-1] > current):
        raise ValueError("验证顺序与训练进度不一致，请检查目录是否包含其他运行的文件")
    pending = [s for s in STEPS if s not in completed]
    if pending and current > pending[0]:
        raise ValueError("已越过计划验证步数，缺少较早轮次的完整病例表")
    if measured:
        val_seconds = median(measured.values())
        source = "median_validations"
    elif initial is not None:
        val_seconds = initial/2.
        source = "half_initial_replay"
    else:
        val_seconds = None
        source = "unknown"

    teacher = folder/"teacher_cost.json"
    external = _json(teacher).get("seconds") if teacher.is_file() else None
    if external is not None:
        external = _seconds(external, teacher.name)
    cache_files = sorted(folder.glob("cache_timing_*.json"))
    projection = (sum(_seconds(_json(p)["seconds"], p.name) for p in cache_files)
                  if cache_files else None)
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
        step=current, completed_block_step=committed, completed_validations=completed,
        next_validation_step=nxt, awaiting_validation=bool(nxt and current == nxt),
        n_train_blocks=len(times), rate_blocks=min(4,len(times)), train_s_per_step=train_rate,
        validation_s=val_seconds, validation_basis=source,
        n_validation_timings=len(measured), initial_replay_s=initial,
        teacher_generation_s=external, train_cache_projection_s=projection,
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
        f"K1 正式训练已记录 {data['step']:,} / 10,000 步，完整验证 {len(done)} / 5 轮。",
        "耗时估计仅回答何时能看到结果，无法预测哪一轮超过 VesMamba 或达到 Dice > 88%。",
        f"教师缓存生成已用 {_duration(data['teacher_generation_s'])}，"
        f"训练标签投影已用 {_duration(data['train_cache_projection_s'])}。已有开销不重复计入剩余时间。",
    ]
    if data["train_s_per_step"] is None:
        lines.append("尚无完整的 500 步训练块，暂不外推训练速度。首块写入后再查看。")
    else:
        lines.append(f"最近 {data['rate_blocks']} 个完整训练块的中位速度"
                     f"为每步 {data['train_s_per_step']:.3f} 秒。")
    if data["validation_basis"] == "median_validations":
        lines.append(f"已完成 {data['n_validation_timings']} 轮计时，"
                     f"每轮 16 例验证和评分的中位耗时为 {_duration(data['validation_s'])}。")
    elif data["validation_basis"] == "half_initial_replay":
        lines.append(f"暂无训练后验证实测时长。暂用第零步双路重测耗时的一半"
                     f"（{_duration(data['validation_s'])}）粗估一次验证，可能偏高或偏低。")
    else:
        lines.append("尚无完整的验证耗时记录，暂不能估算含验证的剩余时间。")
    if nxt is None:
        lines.append("五轮完整验证表均已生成。请以正式报告为准。")
    else:
        if data["awaiting_validation"]:
            lines.append("当前已到验证步数。正在进行的验证暂按整轮计入，剩余时间可能高估。")
        label = "首轮" if not done else "下一轮"
        lines.append(f"距离{label} +{nxt:,} 步整例结果约 {_duration(data['eta_next_validation_s'])}。")
        lines.append(f"距离 +10,000 步终点及全部剩余验证约 {_duration(data['eta_final_10000_s'])}。")
        lines.append("估算基于最后一次日志进度，假定持续运行。不含排队、中断、重做、归档或未来额外实验。"
                     "共享硬件负载变化也会影响用时。")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="含 config.json 的 K1 子目录")
    args = parser.parse_args()
    try:
        print(describe(estimate(args.run)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
