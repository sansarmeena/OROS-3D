"""Less memory, same mathematics. Three places in ForPT's loss keep one number per point and per prototype (3,376); here they are recomputed when needed.
Version 5 also recomputes the blocks of the student network (item 4).

1. head            : its inner layers are recomputed in the backward pass (no randomness, no batch statistics inside)
2. row losses      : target * log_softmax is recomputed in the backward pass, 32,768 rows at a time (every row is independent)
3. sinkhorn_knopp  : the same operations in the same order, written into the same memory (runs without gradients)
4. backbone blocks : each of the 14 student blocks keeps its input only and is recomputed in the backward pass, with the same random draws (drop path).
                     ForPT has layer norm only, so nothing is counted twice. The teacher runs without gradients and is untouched.
Views, masks, matching, optimizer and all settings are untouched."""
import inspect, re, textwrap
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROWS = 32768


def _rows(target, sim, idx, temp):
    return -torch.sum(target * F.log_softmax(sim[idx] / temp, dim=-1), dim=-1)


def row_loss(target, sim, idx, temp):
    parts = [checkpoint(_rows, target[a:a + ROWS], sim, idx[a:a + ROWS], temp, use_reentrant=False, preserve_rng_state=False)
             for a in range(0, max(len(idx), 1), ROWS)]
    return torch.cat(parts)


def new_source(source):
    """ForPT's forward with the three loss expressions replaced. Fails unless exactly these three are found."""
    pat = re.compile(r"-torch\.sum\(\s*(\w+)_target_sim\s*\*\s*F\.log_softmax\(\s*(\w+)_pred_sim\[match_index\[:, 0\]\] / self\.student_temp, dim=-1\s*\),\s*dim=-1,\s*\)")
    out, n = pat.subn(r"row_loss(\1_target_sim, \2_pred_sim, match_index[:, 0], self.student_temp)", source)
    found = [m.groups() for m in pat.finditer(source)]
    assert n == 3 and found == [("mask", "mask"), ("roll_mask", "mask"), ("unmask", "unmask")], f"ForPT's loss code differs: {found}"
    return out


def block_forward(block, Point, self, point, replay=True):
    """ForPT's Block.forward, recomputed in the backward pass. Two inputs: before the first block ForPT writes the mask token
    into point.feat but not into the sparse tensor, so the two hold different features there."""
    if not torch.is_grad_enabled(): return block(self, point)
    if self.enable_attn: self.attn.get_padding_and_inverse(point)      # index lists only; stored in the point as ForPT does
    sparse = point.sparse_conv_feat
    keep = {k: v for k, v in point.items() if k not in ("feat", "sparse_conv_feat", "pooling_parent", "pooling_inverse")}

    def run(feat, conv_feat):
        p = Point(); dict.update(p, keep)
        dict.__setitem__(p, "feat", feat); dict.__setitem__(p, "sparse_conv_feat", sparse.replace_feature(conv_feat))
        return block(self, p).feat
    point.feat = checkpoint(run, point.feat, sparse.features, use_reentrant=False, preserve_rng_state=replay)
    point.sparse_conv_feat = sparse.replace_feature(point.feat)
    return point


def apply(mod, backbone=None):
    """mod = forpt.models.ssl.sonata_forpt, backbone = forpt.models.litept.litept_v1m2_pretrain"""
    head = mod.OnlineCluster.forward

    def head_forward(self, feat):
        return checkpoint(head, self, feat, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else head(self, feat)

    def sinkhorn_knopp(feat, temp, num_iter=3):
        q = torch.exp_(feat.float() / temp).t()
        n = sum(mod.all_gather(q.shape[1])); k = q.shape[0]
        many = mod.get_world_size() > 1
        s = q.sum()
        if many: mod.dist.all_reduce(s)
        q.div_(s)
        for _ in range(num_iter):
            r = q.sum(dim=1, keepdim=True)
            if many: mod.dist.all_reduce(r)
            q.div_(r).div_(k)
            q.div_(q.sum(dim=0, keepdim=True)).div_(n)
        q *= n
        return q.t()

    scope = {}
    mod.row_loss = row_loss
    exec(compile(new_source(textwrap.dedent(inspect.getsource(mod.SonataForPT.forward))), "sonata_forpt.forward (row_loss)", "exec"), mod.__dict__, scope)
    old = (head, mod.SonataForPT.__dict__["sinkhorn_knopp"], mod.SonataForPT.forward)
    new = (head_forward, staticmethod(sinkhorn_knopp), scope["forward"])
    if backbone is not None:
        released = backbone.Block.forward
        def ours(self, point): return block_forward(released, backbone.Point, self, point)
        def wrong(self, point): return block_forward(released, backbone.Point, self, point, replay=False)

    def use(which):
        """use("ForPT") = the released code, use("recompute") = ours, use("loss only") = version 4,
        use("no replay") = ours with a deliberate error (other drop-path draws when recomputing). Only the tests switch."""
        mod.OnlineCluster.forward, mod.SonataForPT.sinkhorn_knopp, mod.SonataForPT.forward = {"ForPT": old, "recompute": new, "loss only": new, "no replay": new}[which]
        if backbone is not None: backbone.Block.forward = {"ForPT": released, "recompute": ours, "loss only": released, "no replay": wrong}[which]
    use("recompute")
    return use
