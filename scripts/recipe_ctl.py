"""Additions for the recipe control. No file of the earlier runs is changed.

As a launcher : torchrun recipe_ctl_run.py --config-file ... (registers the hook, then calls the unchanged launcher)
As a tool     : python recipe_ctl.py check CKPT FORPT [8] both halves moved away from ForPT, all values finite, epoch 24 (or 8)
                python recipe_ctl.py ema CKPT OUT         copy with the EMA teacher backbone in the student's place
                python recipe_ctl.py models OUT.json PROJ_ROOT id=path ...   list for the repeated-scoring script
"""
import hashlib, json, os, sys
from pathlib import Path
import torch

FORPT_STEP, PER_EPOCH, EPOCHS = 92842, 5005, 24
TOTAL, MAX_SKIPPED = PER_EPOCH * EPOCHS, PER_EPOCH * EPOCHS // 100   # at most 1 % of the updates may be skipped by the gradient scaler


def restore_optimizer(optimizer, scaler, ckpt, named_params):
    """Load ForPT's AdamW state and gradient-scaler state. Fails if any tensor does not belong to its parameter."""
    names = [n[7:] if n.startswith("module.") else n for n, p in named_params if p.requires_grad and "teacher" not in n]
    saved, groups = ckpt["optimizer"], optimizer.param_groups
    ids = saved["param_groups"][0]["params"]
    assert len(saved["param_groups"]) == len(groups) == 1 and len(ids) == len(groups[0]["params"]) == len(names), \
        (len(ids), len(groups[0]["params"]), len(names))
    # ForPT's own order: the student tensors of its state dict, without the fixed prototype norms.
    own = [k[7:] if k.startswith("module.") else k for k in ckpt["state_dict"]]
    own = [k for k in own if k.startswith("student.") and not k.endswith("weight.original0")]
    assert own == names, "parameter order differs from ForPT's checkpoint"
    for i, p, n in zip(ids, groups[0]["params"], names):
        assert saved["state"][i]["exp_avg"].shape == p.shape, n
    keep = {k: v for k, v in groups[0].items() if k != "params"}
    for k in ("lr", "weight_decay", "betas", "eps"):
        assert saved["param_groups"][0][k] == keep[k], f"{k}: ForPT {saved['param_groups'][0][k]}, config {keep[k]}"
    optimizer.load_state_dict(saved)
    optimizer.param_groups[0].update(keep)   # flags that newer PyTorch versions add keep their configured value
    if scaler is not None:
        assert isinstance(ckpt.get("scaler"), dict) and ckpt["scaler"], "ForPT's checkpoint holds no gradient-scaler state"
        scaler.load_state_dict(ckpt["scaler"])
    return len(names), int(saved["state"][ids[0]]["step"])


class SupportWindow:
    """The 28 m window of our own runs, drawn with their code, so that both recipes see input of the same extent."""

    def __init__(self, support_m=28.0):
        self.support_m = float(support_m)

    def __call__(self, d):
        import numpy as np
        from debrispt_asymmetric_ssl import _sample_populated_support
        rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))   # follows the seeded loader worker
        n = len(d["coord"]); idx, _ = _sample_populated_support(d["origin_coord"], self.support_m, rng)
        return {k: (v[idx].copy() if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in d.items()}


def cells(coord, offset, size=0.2):
    """Occupied 0.2 m cells per view: the level at which ForPT's loss works."""
    n = torch.diff(offset, prepend=offset.new_zeros(1)); view = torch.repeat_interleave(torch.arange(len(n), device=coord.device), n)
    g = ((coord - coord.min(0).values) / size).long(); assert g.max() < 2**14
    return torch.bincount(torch.unique((((view << 14) + g[:, 0] << 14) + g[:, 1] << 14) + g[:, 2]) >> 42, minlength=len(n))


REPEATS = 5
FLOOR, NOISIEST = {"losses": 1e-4}, {"losses": 2e-4}      # for gradients: 2e-2 and 5e-2


def equal(out):
    """Relative distance to the mean of ForPT's repeats. Ours: at most four times the largest distance of a repeat, or the floor if that is larger.
    ForPT's own noise must stay small, and the deliberate error must be at least twice the limit in both parts of the network, or the check proves nothing."""
    ok, text = {"sparse convolution", "rest of the network"} <= out[0].keys(), []
    for k in out[0]:
        m = sum(o[k] for o in out[:REPEATS]) / REPEATS; r = [float((o[k] - m).norm() / m.norm()) for o in out]
        noise, ours, wrong = max(r[:REPEATS]), r[REPEATS], r[REPEATS + 1]; limit = max(4 * noise, FLOOR.get(k, 2e-2))
        ok &= ours <= limit and noise <= NOISIEST.get(k, 5e-2) and (k in ("losses", "heads") or wrong >= 2 * limit)
        text.append(f"{k} {ours:.2e} (ForPT itself {noise:.2e}, limit {limit:.2e}, deliberate error {wrong:.2e})")
    return ok, "; ".join(text)


class HeaviestSamples:
    """Keeps the 8 heaviest samples that this GPU has seen, by points or by occupied 0.2 m cells (main views count twice: two losses)."""

    def __init__(self, by, keep=8): self.by, self.keep, self.best, self.weights = by, keep, [], []

    def add(self, d):
        go, lo = [0] + d["global_offset"].tolist(), [0] + d["local_offset"].tolist(); n = (len(go) - 1) // 2; m = (len(lo) - 1) // n
        if self.by == "cells": cg, cl = (cells(d[f"{v}_coord"].cuda(), d[f"{v}_offset"].cuda()).tolist() for v in ("global", "local"))
        else: cg, cl = ([b - a for a, b in zip(o, o[1:])] for o in (go, lo))
        for i in range(n):
            g, l = (go[2 * i], go[2 * i + 2]), (lo[m * i], lo[m * i + m]); w = 2 * sum(cg[2 * i:2 * i + 2]) + sum(cl[m * i:m * i + m]); self.weights.append(w)
            if len(self.best) == self.keep and w <= self.best[-1][0]: continue
            s = {k: v[slice(*(g if k.startswith("global") else l))].clone() for k, v in d.items() if torch.is_tensor(v) and k.startswith(("global", "local")) and "offset" not in k}
            s["global_n"] = [b - a for a, b in zip(go[2 * i:2 * i + 2], go[2 * i + 1:2 * i + 3])]; s["local_n"] = [b - a for a, b in zip(lo[m * i:m * i + m], lo[m * i + 1:m * i + m + 1])]
            self.best = sorted(self.best + [(w, s)], key=lambda x: -x[0])[:self.keep]

    def batch(self, grid_size):
        S = [s for _, s in self.best]
        d = {k: torch.cat([s[k] for s in S]) for k in S[0] if not k.endswith("_n")}
        for v in ("global", "local"): d[f"{v}_offset"] = torch.cumsum(torch.tensor([n for s in S for n in s[f"{v}_n"]]), 0)
        return {**d, "grid_size": grid_size}


def register():
    import recipe_memory, forpt.models.ssl.sonata_forpt as sonata, forpt.models.litept.litept_v1m2_pretrain as litept
    use = recipe_memory.apply(sonata, litept)
    from forpt.datasets.transform import TRANSFORMS
    TRANSFORMS.register_module("SupportWindow")(SupportWindow)
    from forpt.engines.hooks.builder import HOOKS
    from forpt.engines.hooks.default import HookBase

    @HOOKS.register_module()
    class RestoreOptimizerState(HookBase):
        def before_train(self):
            t = self.trainer
            assert not t.cfg.resume
            ckpt = torch.load(t.cfg.weight, map_location="cpu", weights_only=False)
            n, step = restore_optimizer(t.optimizer, t.scaler, ckpt, list(t.model.named_parameters()))
            t.logger.info(f"[RECIPE] restored ForPT AdamW state: {n} tensors, step {step}")
            self.n, self.p = 0, t.optimizer.param_groups[0]["params"][0]
            self.teacher = next(p for k, p in t.model.named_parameters() if "teacher" in k and p.is_floating_point() and p.numel() > 1000)
            self.first = self.teacher.detach().clone()
            self.heavy = [HeaviestSamples(b) for b in ("points", "cells")] if os.environ.get("MODE") == "smoke" else []   # speed test only

        def before_step(self):
            if self.n < 300:
                for h in self.heavy: h.add(self.trainer.comm_info["input_dict"])

        def fullest(self, *x):
            x = torch.tensor([int(v) for v in x], dtype=torch.int64, device=self.p.device)
            if torch.distributed.is_initialized(): torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.MAX)
            return x.tolist()

        def one_pass(self, d):
            """Forward and backward pass in the order of ForPT's trainer: the old gradients are still held during the forward pass."""
            t = self.trainer
            with torch.amp.autocast("cuda", dtype=torch.bfloat16): r = t.model(d)
            t.optimizer.zero_grad(); t.scaler.scale(r["loss"]).backward()
            return torch.stack([v.detach().double() for v in r.values()]), [q.grad for q in t.optimizer.param_groups[0]["params"]]

        def same_as_forpt(self):
            """Speed test: the current ordinary batch from one random state: five times ForPT's released code, once ours, once ours with a deliberate error."""
            t = self.trainer; d = t.comm_info["input_dict"]; rng = torch.get_rng_state(), torch.cuda.get_rng_state(); torch.cuda.empty_cache()
            name = {id(p): k for k, p in t.model.named_parameters()}; kind = ["sparse convolution" if p.ndim == 5 else "rest of the network" if "student.backbone" in name[id(p)] else "heads" for p in t.optimizer.param_groups[0]["params"]]
            out = []
            for which in ["ForPT"] * REPEATS + ["recompute", "no replay"]:
                use(which); torch.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1]); l, g = self.one_pass(d)
                out.append({"losses": l.cpu(), **{k: torch.cat([x.detach().double().flatten().cpu() for x, q in zip(g, kind) if q == k]) for k in sorted(set(kind))}})
            use("recompute"); ok, text = equal(out); bad, = self.fullest(not ok)
            t.logger.info(f"[RECIPE] GPU check of the memory code: {text}; accepted on all GPUs {not bad}")

        def heaviest_batch(self, h):
            """Speed test: two passes on the 8 heaviest samples. No update is made."""
            t = self.trainer; w = h.weights; assert len(w) == 2400 and len(h.best) == 8
            heavy, most = self.fullest(sum(b[0] for b in h.best), max(sum(w[i:i + 8]) for i in range(0, len(w), 8)))
            t.logger.info(f"[RECIPE] now testing the heaviest batch by {h.by}, weight {heavy / max(most, 1):.3f}")   # still in the log if memory runs out
            torch.cuda.reset_peak_memory_stats()
            d = {k: v.cuda() if torch.is_tensor(v) else v for k, v in h.batch(t.comm_info["input_dict"]["grid_size"]).items()}
            fin = all([bool(torch.isfinite(l).all()) and all(bool(torch.isfinite(x).all()) for x in g) for l, g in (self.one_pass(d) for _ in range(2))])
            used, held, bad, retry = self.fullest(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), not fin, torch.cuda.memory_stats().get("num_alloc_retries", 0))
            t.logger.info(f"[RECIPE] heaviest batch by {h.by}: {heavy} against {most} in the heaviest ordinary batch, really used {used} bytes on the fullest GPU, with PyTorch's cache {held}, allocator retries {retry}, losses and gradients finite {not bad}")

        def after_step(self):
            """Every 50 steps: how many updates AdamW really made (the scaler may skip some), and the memory really used on the fullest GPU."""
            self.n += 1
            if self.n % 50 and self.n != TOTAL: return
            t = self.trainer; done = int(t.optimizer.state[self.p]["step"]) - FORPT_STEP
            used, held = self.fullest(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
            moved = not torch.equal(self.first, self.teacher)
            t.logger.info(f"[RECIPE] steps {self.n}, updates {done}, scale {t.scaler.get_scale():.0f}, peak memory {used} bytes, teacher moved {moved}, with PyTorch's cache {held}")
            if self.heavy and self.n == 300:
                self.same_as_forpt()
                for h in self.heavy: self.heaviest_batch(h)
    return RestoreOptimizerState


def _sd(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    return c, {k[7:] if k.startswith("module.") else k: v for k, v in c["state_dict"].items()}


def check(ckpt, forpt, epochs=EPOCHS):
    epochs = int(epochs); total = PER_EPOCH * epochs
    c, s = _sd(ckpt); _, f = _sd(forpt)
    assert c["epoch"] == epochs, c["epoch"]
    assert s.keys() == f.keys(), "tensor names differ from ForPT"
    assert all(torch.isfinite(v).all() for v in s.values() if v.is_floating_point()), "non-finite weights"
    rel = lambda a, b, half: float(torch.sqrt(sum(((a[k].float() - b[k].float()) ** 2).sum() for k in a if k.startswith(half))
                                              / sum((b[k].float() ** 2).sum() for k in b if k.startswith(half))))
    st, te = rel(s, f, "student.backbone."), rel(s, f, "teacher.backbone.")
    assert st > 1e-3 and te > 1e-3, f"student moved {st:.5f}, teacher moved {te:.5f}: training or EMA did not act"
    o = c["optimizer"]["state"]; up = {int(v["step"]) - FORPT_STEP for v in o.values()}
    assert len(o) == 179 and len(up) == 1 and total - total // 100 <= min(up) <= total, f"AdamW updates {sorted(up)}, planned {total}"
    assert all(torch.isfinite(v[k]).all() for v in o.values() for k in ("exp_avg", "exp_avg_sq")), "non-finite optimizer state"
    print(f"[RECIPE] AdamW updates: {min(up)} of {total}")
    print(f"[RECIPE] checkpoint OK: epoch {epochs}; relative change from ForPT: student {st:.4f}, EMA teacher {te:.4f}")


def ema(ckpt, out):
    c, s = _sd(ckpt)
    new = {k: (s["teacher." + k[8:]] if k.startswith("student.backbone.") else v) for k, v in s.items()}
    assert sum(k.startswith("student.backbone.") for k in new) > 100
    torch.save({"epoch": c["epoch"], "state_dict": new, "note": "student.backbone holds the EMA teacher backbone"}, out)
    print(f"[RECIPE] EMA copy written: {out}")


def _hash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22): h.update(b)
    return h.hexdigest()


def origin(out, name, job, start, result=""):
    """Where a score comes from: training job, frozen files, start weight and fine-tuned model."""
    d = dict(name=name, train_job=job, recipe_digest=_hash(Path(__file__).with_name("recipe_sha256.txt")), start=start, start_sha256=_hash(start), result_sha256=_hash(result) if result else "")
    Path(out).write_text(json.dumps(d, indent=1)); print("[RECIPE] origin:", d)


def updates(ckpt, total):
    """Number of AdamW updates in a checkpoint of an earlier run (started from zero), for the statement 'same number of updates'."""
    c, _ = _sd(ckpt); print(f"[RECIPE] {Path(ckpt).parent.parent.name}: AdamW updates {sorted({int(v['step']) for v in c['optimizer']['state'].values()})} of {total}")


def models(out, root, *items):
    rows = []
    for it in items:
        i, p = it.split("=", 1); fam, ft, s = i.split("_")
        rows.append(dict(id=i, family=fam, ft=ft, seed=int(s[1:]), ckpt=os.path.relpath(p, root).replace(os.sep, "/"), sha256=_hash(p)))
    Path(out).write_text(json.dumps(rows, indent=1)); print("[RECIPE] models:", [r["id"] for r in rows])


if __name__ == "__main__":
    {"check": check, "ema": ema, "updates": updates, "origin": origin, "models": models}[sys.argv[1]](*sys.argv[2:])
