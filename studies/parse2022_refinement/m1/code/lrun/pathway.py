"""M1 path encoder for one native graph. No GT, no dense G x G operations.

enrich(graph.build(...)) returns **additional** arrays for caching:
    path   [G,2,4] int64    proximal and distal landmark ids at 1,2,4,8 hops
    orient [G,16]  float32  root, depth, and all-neighbor directional summaries
Missing landmarks have id -1. Distances in this module are graph hop counts.
A root is a geometric proxy in each V component, not a known anatomical landmark.
Pathway()(item, device) returns hidden [G,48], trust [G] and far [G] logits.
"""
from collections import deque

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import torch
from torch import nn

from .graph import DIM, FEATURE_NAMES

EXTRA = ('path', 'orient')
HOPS = (1, 2, 4, 8)
ORIENT_DIM = 16
RAD, HU, CONTRAST = [FEATURE_NAMES.index(k) for k in
                     ('hydraulic_radius', 'mean_hu', 'wall_contrast')]


def enrich(item):
    """Orient all edges by multi-source BFS over V. Operates once per graph.

    Select the thickest node per connected component (ties by greater mass,
    then lower canonical node id). On the resulting depth DAG use the most
    continuous path up to the root, and the best sustained continuation
    downstream. Equal-depth lateral edges participate in the summary only.
    """
    x, edge, mass = (np.asarray(item[k]) for k in ('x','edge','mass'))
    g = len(x)
    if (not g or x.shape != (g,DIM) or mass.shape != (g,) or
            edge.ndim != 2 or edge.shape[0] != 2 or edge.dtype.kind not in 'iu' or
            not np.isfinite(x).all() or not np.all(np.isfinite(mass) & (mass > 0)) or
            (edge.size and (edge.min() < 0 or edge.max() >= g))):
        raise ValueError('Invalid native graph for M1')
    adj = csr_matrix((np.ones(edge.shape[1],bool), tuple(edge)), shape=(g,g))
    adj = adj.maximum(adj.T).tocsr()
    adj.sort_indices()
    _, comp = connected_components(adj, directed=False)
    ids = np.arange(g)
    order = np.lexsort((ids, -mass.astype(float), -x[:,RAD], comp))
    roots = order[np.r_[True, np.diff(comp[order]) != 0]]
    depth = np.full(g, -1, np.int64)
    depth[roots] = 0
    q = deque(roots.tolist())
    bfs = []
    while q:
        i = q.popleft()
        bfs.append(i)
        for j in adj.indices[adj.indptr[i]:adj.indptr[i+1]]:
            if depth[j] < 0:
                depth[j] = depth[i] + 1
                q.append(j)
    # Higher affinity for a continuous HU profile and slowly changing caliber.
    # HU here is normalized by 500, hydraulic radius by graph.CELL_MM.
    row, col = adj.nonzero()
    cost = 2.*np.abs(x[row,HU]-x[col,HU]) + np.abs(x[row,RAD]-x[col,RAD])
    affinity = np.exp(-cost.astype(np.float64))
    links = np.full((g,2), -1, dtype=np.int64)
    for d,sequence,step in ((0,bfs,-1), (1,reversed(bfs),1)):
        potential = np.zeros(g, dtype=np.float64)
        for i in sequence:
            best = 0.
            for k in range(adj.indptr[i],adj.indptr[i+1]):
                j = adj.indices[k]
                if depth[j] != depth[i] + step:
                    continue
                score = affinity[k] * (1. + .85*potential[j])
                if score > best:  # neighbors sorted by id break exact ties
                    links[i,d], best = j, score
            potential[i] = best
    path = [links]
    for _ in HOPS[1:]:
        prev = path[-1]
        path.append(np.where(prev >= 0, prev[prev.clip(min=0),np.arange(2)], -1))
    path = np.stack(path,axis=-1)
    # Degree and signed mean differences in HU, radius, and wall contrast.
    # Summarize all adjacent nodes, including unused bifurcations and cycles.
    out = [np.log1p(depth)/4., depth==0, links[:,1]<0,
           x[roots[comp],RAD]-x[:,RAD]]
    diff = depth[col]-depth[row]
    for sign in (-1, 0, 1):
        take = diff==sign
        i, j = row[take], col[take]
        count = np.bincount(i, minlength=g)
        out.append(np.log1p(count)/3.)
        for field in (HU,RAD,CONTRAST):
            total = np.bincount(i,weights=x[j,field]-x[i,field],minlength=g)
            out.append(total/np.maximum(count,1))
    return dict(path=np.ascontiguousarray(path),
                orient=np.ascontiguousarray(np.column_stack(out),dtype=np.float32))


def _tensor(a, device, dtype):
    if isinstance(a,np.ndarray) and not a.flags.writeable:
        a=a.copy()
    return torch.as_tensor(a,device=device,dtype=dtype).detach()


class Pathway(nn.Module):
    """Shared landmark encoding and separate gated pooling in each direction.

    The gather is performed on fixed V features *before* the learnable layers.
    This avoids graph scatter-add in the backward pass. Masked landmarks give
    no message. A constant unit in each denominator allows abstention.
    """
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(DIM+ORIENT_DIM,48),
                                   nn.LayerNorm(48),nn.SiLU())
        self.encode = nn.Sequential(nn.Linear(2*DIM,32),nn.SiLU())
        self.position = nn.Parameter(torch.zeros(1,2,len(HOPS),32))
        self.gate = nn.Linear(32,1)
        self.value = nn.Linear(32,24,bias=False)
        self.mix = nn.Sequential(nn.Linear(48+2*24,64),nn.SiLU(),nn.Linear(64,48))
        self.norm = nn.LayerNorm(48)
        self.score = nn.Linear(48,2)

    def forward(self,item,device):
        device = torch.device(device)
        # Explicit whitelist: ignore node targets and any other train-only data.
        x = _tensor(item['x'],device,torch.float32)
        idx = _tensor(item['path'],device,torch.long)
        orient = _tensor(item['orient'],device,torch.float32)
        n = len(x)
        if (x.shape != (n,DIM) or idx.shape != (n,2,len(HOPS)) or
                orient.shape != (n,ORIENT_DIM) or n == 0):
            raise ValueError('M1 path feature layout mismatch')
        with torch.autocast(device.type, enabled=False):
            local = self.local(torch.cat((x,orient),-1))
            other = x[idx.clamp_min(0)]
            token = self.encode(torch.cat((other,other-x[:,None,None,:]),-1))
            token = token + self.position
            w = self.gate(token).sigmoid() * (idx >= 0).unsqueeze(-1)
            pool = (w*self.value(token)).sum(2)/(1.+w.sum(2))
            h = self.norm(local+self.mix(torch.cat((local,pool.flatten(1)),1)))
            trust, far = self.score(h).unbind(1)
            return dict(hidden=h,trust=trust,far=far)
