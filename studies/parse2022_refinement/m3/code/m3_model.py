"""M3 surface classifiers and branch/surface risk heads for PARSE2022."""
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SEED = 2026
BATCH = 512
PAIRS = 64


class WallNet(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        self.table = nn.Sequential(
            nn.Linear(width, 96), nn.SiLU(), nn.Dropout(.1), nn.Linear(96, 64), nn.SiLU())
        self.volume = mode != 'tab'
        if self.volume:
            axial = 1 if mode == 'single' else 3
            # Contract the section and tangential axes to the center ray.
            self.ray = nn.Sequential(
                nn.Conv3d(4, 24, (1, 1, 5), padding=(0, 0, 2), bias=False),
                nn.BatchNorm3d(24), nn.SiLU(),
                nn.Conv3d(24, 32, (axial, 3, 3), padding=(0, 0, 1), bias=False),
                nn.BatchNorm3d(32), nn.SiLU(),
                nn.Conv3d(32, 48, (axial, 3, 3), padding=(0, 0, 1), bias=False),
                nn.BatchNorm3d(48), nn.SiLU(),
                nn.Flatten(), nn.Linear(48 * 13, 64), nn.SiLU())
            self.wall = nn.Linear(64, 13)
        self.head = nn.Sequential(
            nn.Linear(128 if self.volume else 64, 64), nn.SiLU(), nn.Dropout(.1),
            nn.Linear(64, 3 if mode == 'risk' else 1))

    def forward(self, x, patch):
        z = self.table(x)
        wall = None
        if self.volume:
            ray = self.ray(patch)
            wall = self.wall(ray)
            z = torch.cat((z, ray), dim=1)
        return self.head(z).float(), None if wall is None else wall.float()


def _inputs(data, mode):
    tab = data['tab']
    if mode == 'tab':
        return tab[:, :51], None
    patch = data['patch']
    if mode == 'single':
        patch = patch[:, :, 2:3]
    return tab, patch


def _matched(group, safe, score, fp):
    """Nearest retained true addition to each FP within the same reliable section."""
    eligible = safe & (group >= 0)
    pos = np.flatnonzero(eligible & fp)
    neg = np.flatnonzero(eligible & ~fp)
    if not len(pos) or not len(neg):
        return np.empty((0, 2), np.int64)
    # An interval of width two separates groups since the old probability is in [0,1].
    key = group.astype(np.float64) * 2 + score
    neg = neg[np.argsort(key[neg], kind='stable')]
    at = np.searchsorted(key[neg], key[pos])
    left = neg[np.maximum(at - 1, 0)]
    right = neg[np.minimum(at, len(neg) - 1)]
    partner = np.where(abs(key[left] - key[pos]) <= abs(key[right] - key[pos]), left, right)
    keep = (group[partner] == group[pos]) & (abs(score[partner] - score[pos]) <= .08)
    return np.stack((pos[keep], partner[keep]), axis=1)


def _ranges(sizes, device):
    n = torch.tensor(sizes, device=device, dtype=torch.long)
    return n, n.cumsum(0) - n


def _sample(ranges, count):
    sizes, offsets = ranges
    patient = torch.randint(len(sizes), (8, 1), device=sizes.device)
    u = torch.rand(8, count // 8, device=sizes.device)
    return (offsets[patient] + (u * sizes[patient]).long()).flatten()


def _normalize(x, mean, std):
    return ((x.float() - mean) / std).clamp(-6, 6)


def _bundle(files, mode, device):
    tables, patches, labels, pairs = [], [], [], []
    offset = 0
    for file in files:
        with np.load(file) as data:
            tab, patch = _inputs(data, mode)
            if not len(tab):
                continue
            y = data['target']
            safe = data['safe']
            y[~safe, 1] = -1
            old_q = data['tab'][:, 51] if mode == 'tab' else tab[:, 51]
            matches = _matched(data['group'], safe, old_q.astype('f'), y[:, 0] > .5)
            if len(matches):
                pairs.append(matches + offset)
            offset += len(y)
            tables.append(tab.astype('f'))
            if patch is not None:
                patches.append(patch)
            labels.append(y)
    if not tables:
        raise ValueError('No training candidates')
    # Each patient has equal mass in the normalization and probability losses.
    mean = np.mean([x.mean(0, dtype='d') for x in tables], 0)
    var = np.mean([np.mean((x - mean) ** 2, 0) for x in tables], 0)
    mean = torch.tensor(mean, device=device, dtype=torch.float32)
    std = torch.tensor(np.maximum(np.sqrt(var), .03), device=device, dtype=torch.float32)
    x = _normalize(torch.as_tensor(np.concatenate(tables), device=device), mean, std)
    y = torch.as_tensor(np.concatenate(labels), device=device, dtype=torch.float32)
    patch = torch.as_tensor(np.concatenate(patches), device=device) if patches else None
    pair = torch.as_tensor(np.concatenate(pairs), device=device) if pairs else None
    patients = _ranges(list(map(len, tables)), device)
    sections = _ranges(list(map(len, pairs)), device)
    return x, patch, y, pair, patients, sections, mean, std


def _objective(out, wall, y):
    # Only the random patient-balanced rows contribute to calibrated probabilities.
    loss = F.binary_cross_entropy_with_logits(out[:BATCH, 0], y[:, 0])
    if wall is not None:
        loc = y[:, 1].long()
        ce = F.cross_entropy(wall[:BATCH], loc, ignore_index=-1, reduction='sum')
        loss = loss + .5 * ce / (loc >= 0).sum().clamp_min(1)
    if len(out) > BATCH:
        fp, tp = out[BATCH:, 0].reshape(-1, 2).unbind(1)
        loss = loss + .25 * F.softplus(tp - fp).mean()
    if out.shape[1] == 3:
        risk = F.binary_cross_entropy_with_logits(out[:BATCH, 1:], y[:, 2:4], reduction='none')
        loss = loss + .5 * risk[:, 0].mean() + .25 * risk[:, 1].mean()
    return loss


def _device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train(files, mode, steps, path):
    """Fit one fold and publish the finished checkpoint atomically."""
    if mode not in ('tab', 'single', 'multi', 'risk') or steps < 1:
        raise ValueError((mode, steps))
    spec = dict(mode=mode, steps=int(steps), files=[f.name for f in files], seed=SEED)
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if any(saved[k] != v for k, v in spec.items()):
            raise ValueError('Checkpoint belongs to a different M3 run: %s' % path)
        print('M3 reuse', path.name, flush=True)
        return
    start = time.monotonic()
    torch.manual_seed(SEED)
    device = _device()
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    x, patch, y, pairs, patients, sections, mean, std = _bundle(files, mode, device)
    model = WallNet(mode, x.shape[1]).to(device)
    if device.type == 'cuda':
        model.to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    print('M3', path.name, mode, device, 'bf16', amp, 'patients', len(patients[0]),
          'points', len(x), 'pairs', 0 if pairs is None else len(pairs),
          'load_s', round(time.monotonic() - start, 2), flush=True)
    warmup = max(1, steps // 20)
    for step in range(1, steps + 1):
        lr = .00005 + .00095 * .5 * (1 + math.cos(math.pi * step / steps))
        opt.param_groups[0]['lr'] = lr * min(1., step / warmup)
        rows = _sample(patients, BATCH)
        labels = y[rows]
        if pairs is not None:
            matched = pairs[_sample(sections, PAIRS)].flatten()
            rows = torch.cat((rows, matched))
        p = patch.index_select(0, rows).float() if patch is not None else None
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            out, wall = model(x[rows], p)
        loss = _objective(out, wall, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if step == 1 or step % 200 == 0 or step == steps:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError('Nonfinite loss in %s at %d' % (path.name, step))
            print('M3', path.name, '%d/%d' % (step, steps), 'loss %.5f' % value,
                  'elapsed_s %.1f' % (time.monotonic() - start), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    torch.save(dict(**spec, model=model.cpu().state_dict(), mean=mean.cpu(), std=std.cpu()), tmp)
    tmp.replace(path)


@torch.inference_mode()
def predict(path, files):
    """Return one N x 3 array (FP, branch risk, surface risk) per case."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    device = _device()
    mode = state['mode']
    mean, std = state['mean'].to(device), state['std'].to(device)
    model = WallNet(mode, len(mean))
    model.load_state_dict(state['model'])
    model.to(device).eval()
    results = []
    for file in files:
        with np.load(file) as data:
            tab, patch = _inputs(data, mode)
        x = _normalize(torch.as_tensor(tab, device=device), mean, std)
        result = np.zeros((len(x), 3), dtype=np.float32)
        for i in range(0, len(x), 1024):
            sl = slice(i, i + 1024)
            p = None if patch is None else torch.as_tensor(patch[sl], device=device).float()
            logits, _ = model(x[sl], p)
            result[sl, :logits.shape[1]] = logits.sigmoid().cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite M3 prediction in %s' % file.name)
        results.append(result)
    return results
