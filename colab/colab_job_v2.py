"""Self-contained Colab job for the tiniest brain (IITM TDS GA8 Q10).
Run on Colab GPU:  colab run --gpu A100 --timeout 0 colab_job.py
It downloads EMNIST balanced + byclass, trains a big teacher, then runs a queue of
<=260-byte QAT architectures with logit KD + feature distillation, printing exact
exam-style size/accuracy and the best model.json as base64 between markers.
"""

import base64, gzip, json, math, os, subprocess, sys, time, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALL = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHARS = "0378GHJPRS"
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print(
    "DEVICE",
    torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    flush=True,
)

BASE_BAL = "https://huggingface.co/datasets/Royc30ne/emnist-balanced/resolve/main/emnist-balanced-"
BASE_BC = "https://huggingface.co/datasets/Royc30ne/emnist-byclass/resolve/main/emnist-byclass-"


def dl(url, path):
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    print("downloading", path, flush=True)
    subprocess.run(
        ["curl", "-sL", "--retry", "3", "-o", path + ".part", url], check=True
    )
    os.replace(path + ".part", path)


def load_idx(prefix, split, chars, data_dir=DATA_DIR):
    raw = []
    for kind, off in (("images-idx3", 16), ("labels-idx1", 8)):
        p = os.path.join(data_dir, f"{prefix}-{split}-{kind}-ubyte.gz")
        raw.append(np.frombuffer(gzip.open(p).read(), np.uint8, offset=off))
    x = torch.tensor(raw[0].reshape(-1, 1, 28, 28).transpose(0, 1, 3, 2).copy()).float()
    x = (F.avg_pool2d(x, 2) / 17).round().clamp(0, 15) / 15
    labels = raw[1]
    if prefix == "emnist-balanced":
        keep = np.isin(labels, [ALL.index(c) for c in chars])
        y = torch.tensor([chars.index(ALL[v]) for v in labels[keep]]).long()
        return x[keep].contiguous(), y
    else:
        mp = {}
        for line in open(
            os.path.join(data_dir, "emnist-byclass-mapping.txt"),
            encoding="utf-8",
            errors="ignore",
        ):
            pr = line.split()
            if len(pr) == 2:
                mp[int(pr[0])] = chr(int(pr[1]))
        cmap = {i: chars.index(ch) for i, ch in mp.items() if ch in chars}
        keep = [i for i in range(len(labels)) if int(labels[i]) in cmap]
        y = torch.tensor([cmap[int(labels[i])] for i in keep]).long()
        return x[keep].contiguous(), y


def prepare_data():
    for n in [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "test-images-idx3-ubyte.gz",
        "test-labels-idx1-ubyte.gz",
    ]:
        dl(BASE_BAL + n, os.path.join(DATA_DIR, "emnist-balanced-" + n))
    for n in [
        "mapping.txt",
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
    ]:
        dl(BASE_BC + n, os.path.join(DATA_DIR, "emnist-byclass-" + n))
    xb, yb = load_idx("emnist-balanced", "train", CHARS)
    xt, yt = load_idx("emnist-balanced", "test", CHARS)
    xc, yc = load_idx("emnist-byclass", "train", CHARS)
    cls_idx = [torch.nonzero(yc == c, as_tuple=False).flatten() for c in range(10)]
    return xb, yb, xc, yc, cls_idx, xt, yt


def nudge2(x, amax=0.3, smax=0.16, tmax=0.2):
    n = len(x)
    a = (torch.rand(n) - 0.5) * amax
    s = 1 + (torch.rand(n) - 0.5) * smax
    t = (torch.rand(n, 2) - 0.5) * tmax
    m = torch.stack(
        [
            torch.stack([s * a.cos(), -s * a.sin(), t[:, 0]], 1),
            torch.stack([s * a.sin(), s * a.cos(), t[:, 1]], 1),
        ],
        1,
    )
    return F.grid_sample(
        x, F.affine_grid(m, x.shape, align_corners=False), align_corners=False
    )


class QP(nn.Module):
    def __init__(self, shape, bits, init):
        super().__init__()
        self.bits = bits
        self.shape = tuple(shape)
        self.w = nn.Parameter(init.clone())

    def q(self):
        w = self.w
        bits = self.bits
        if bits == 1:
            alpha = w.abs().mean().detach()
            if alpha == 0:
                alpha = torch.tensor(1.0, device=w.device)
            sg = torch.where(w >= 0, 1.0, -1.0)
            return alpha * sg + (w - w.detach())
        top = 2 ** (bits - 1) - 1
        if bits >= 5:
            alpha = w.abs().max().detach() / top
        else:
            cmap = {2: 1.53, 3: 0.81, 4: 0.444}
            alpha = w.abs().mean().detach() * cmap[bits]
        if alpha == 0:
            alpha = torch.tensor(1.0, device=w.device)
        u = w / alpha
        r = u.round().clamp(-top, top)
        mask = ((u >= -top - 0.5) & (u <= top + 0.5)).float()
        return alpha * r + (w - w.detach()) * mask

    def export_data(self):
        w = self.w.detach().float()
        bits = self.bits
        if bits == 1:
            alpha = float(w.abs().mean().item()) or 1.0
            return torch.where(w >= 0, 1, -1).int(), alpha
        top = 2 ** (bits - 1) - 1
        if bits >= 5:
            mx = float(w.abs().max().item())
            alpha = mx / top if mx > 0 else 1.0
        else:
            cmap = {2: 1.53, 3: 0.81, 4: 0.444}
            alpha = float(w.abs().mean().item()) * cmap[bits]
            if alpha == 0:
                alpha = 1.0
        return (w / alpha).round().clamp(-top, top).int(), alpha


class Net(nn.Module):
    def __init__(self, spec, float_mode=False):
        super().__init__()
        self.spec = copy.deepcopy(spec)
        self.float_mode = float_mode
        self.qs = nn.ModuleDict()
        for l in self.spec:
            op = l["op"]
            if op == "conv":
                g = l.get("groups", 1)
                shape = (l["out"], l["in"] // g, l["k"], l["k"])
                fan = l["in"] * l["k"] * l["k"] // g
                self._add(l, "weight", shape, fan, "bits", float_mode)
                self._add_bias(l, "bias", (l["out"],), "bbits", float_mode)
            elif op == "dense":
                self._add(l, "weight", (l["out"], l["in"]), l["in"], "bits", float_mode)
                self._add_bias(l, "bias", (l["out"],), "bbits", float_mode)

    def _add(self, l, key, shape, fan, bitkey, float_mode):
        nm = l[key]
        if nm in self.qs:
            return
        bits = 8 if float_mode else l.get(bitkey, 8)
        init = torch.randn(shape) * (2.0 / fan) ** 0.5
        self.qs[nm] = QP(shape, bits, init)

    def _add_bias(self, l, key, shape, bitkey, float_mode):
        nm = l.get(key)
        if nm is None or nm in self.qs:
            return
        bits = 8 if float_mode else l.get(bitkey, 8)
        self.qs[nm] = QP(shape, bits, torch.zeros(shape))

    def get(self, nm):
        p = self.qs[nm]
        return p.w if self.float_mode else p.q()

    def forward(self, x):
        for l in self.spec:
            op = l["op"]
            if op == "conv":
                w = self.get(l["weight"])
                b = self.get(l["bias"]) if l.get("bias") is not None else None
                x = F.conv2d(
                    x, w, b, l.get("stride", 1), l.get("pad", 0), 1, l.get("groups", 1)
                )
            elif op == "dense":
                w = self.get(l["weight"])
                b = self.get(l["bias"]) if l.get("bias") is not None else None
                x = F.linear(x.flatten(1), w, b)
            elif op in ("maxpool", "avgpool"):
                k = x.shape[2:] if l["size"] == "all" else l["size"]
                x = (F.max_pool2d if op == "maxpool" else F.avg_pool2d)(x, k)
            else:
                x = {"relu": torch.relu, "abs": torch.abs, "tanh": torch.tanh}[op](x)
        return x.flatten(1)

    def forward_feats(self, x, idxs):
        feats = []
        for li, l in enumerate(self.spec):
            op = l["op"]
            if op == "conv":
                w = self.get(l["weight"])
                b = self.get(l["bias"]) if l.get("bias") is not None else None
                x = F.conv2d(
                    x, w, b, l.get("stride", 1), l.get("pad", 0), 1, l.get("groups", 1)
                )
            elif op == "dense":
                w = self.get(l["weight"])
                b = self.get(l["bias"]) if l.get("bias") is not None else None
                x = F.linear(x.flatten(1), w, b)
            elif op in ("maxpool", "avgpool"):
                k = x.shape[2:] if l["size"] == "all" else l["size"]
                x = (F.max_pool2d if op == "maxpool" else F.avg_pool2d)(x, k)
            else:
                x = {"relu": torch.relu, "abs": torch.abs, "tanh": torch.tanh}[op](x)
            if li in idxs:
                feats.append(x)
        return x.flatten(1), feats

    def export(self):
        if self.float_mode:
            return None
        model = {"tensors": {}, "layers": []}
        names = {}
        for l in self.spec:
            d = {"op": l["op"]}
            if l["op"] == "conv":
                d.update({"out": l["out"], "kernel": l["k"]})
                for k in ("stride", "pad", "groups"):
                    if l.get(k) is not None:
                        d[k] = l[k]
            if l["op"] in ("dense", "scale"):
                d["out"] = l["out"]
            if l["op"] in ("maxpool", "avgpool"):
                d["size"] = l["size"]
            for key in ("weight", "bias"):
                if l["op"] in ("conv", "dense") and l.get(key) is not None:
                    nm = l[key]
                    if nm not in names:
                        p = self.qs[nm]
                        vals, sc = p.export_data()
                        tn = f"t{len(names)}"
                        names[nm] = tn
                        model["tensors"][tn] = {
                            "shape": list(p.shape),
                            "bits": p.bits,
                            "scale": float(sc),
                            "data": vals.flatten().tolist(),
                        }
                    d[key] = names[nm]
            model["layers"].append(d)
        return model


def spec_size(spec):
    seen = {}
    for l in spec:
        if l["op"] == "conv":
            g = l.get("groups", 1)
            seen.setdefault(
                l["weight"],
                ((l["out"], l["in"] // g, l["k"], l["k"]), l.get("bits", 8)),
            )
            if l.get("bias") is not None:
                seen.setdefault(l["bias"], ((l["out"],), l.get("bbits", 8)))
        elif l["op"] == "dense":
            seen.setdefault(l["weight"], ((l["out"], l["in"]), l.get("bits", 8)))
            if l.get("bias") is not None:
                seen.setdefault(l["bias"], ((l["out"],), l.get("bbits", 8)))
    total = 0
    for shape, bits in seen.values():
        n = 1
        for s in shape:
            n *= s
        total += math.ceil(n * bits / 8) + 4
    return total


def ds_spec(C1, C2, bits=1, bbits=4, pool="max", k1=3, k2=3, act="relu", bias=True, bias_bits=None):
    # bias_bits: list of 5 values (b0,b1,b2,b3,bd); None=no bias, int=bits
    if bias_bits is None:
        bias_bits = [bbits if bias else None] * 5
    def add_bias(d, idx):
        if bias_bits[idx] is not None:
            d["bias"] = "b" + d["weight"]
            d["bbits"] = bias_bits[idx]
        return d
    L = [
        add_bias({"op": "conv", "in": 1, "out": C1, "k": k1, "pad": k1 // 2, "weight": "w0", "bits": bits}, 0),
        {"op": act}, {"op": "maxpool", "size": 2},
        add_bias({"op": "conv", "in": C1, "out": C1, "k": k2, "pad": k2 // 2, "groups": C1, "weight": "w1", "bits": bits}, 1),
        {"op": act},
        add_bias({"op": "conv", "in": C1, "out": C2, "k": 1, "weight": "w2", "bits": bits}, 2),
        {"op": act},
        add_bias({"op": "conv", "in": C2, "out": C2, "k": k2, "pad": k2 // 2, "groups": C2, "weight": "w3", "bits": bits}, 3),
        {"op": act},
        {"op": pool + "pool", "size": "all"},
        add_bias({"op": "dense", "in": C2, "out": 10, "weight": "wd", "bits": bits}, 4),
    ]
    return L


def ds_spec_act(C1, C2, bits=1, bbits=4, pool="max", k1=3, k2=3, act="relu", bias=True, bias_bits=None):
    return ds_spec(C1, C2, bits=bits, bbits=bbits, pool=pool, k1=k1, k2=k2, act=act, bias=bias, bias_bits=bias_bits)


def mk_spec_mixed(C1, C2, wbits, bbits, act="tanh", bits_override=None):
    wb = [8, 8, 8, 8, 8] if bits_override == 8 else list(wbits)
    bb = [8, 8, 8, 8, 8] if bits_override == 8 else list(bbits)
    cfg = [("w0", 1, C1, 3, 1), ("w1", C1, C1, 3, C1), ("w2", C1, C2, 1, 1), ("w3", C2, C2, 3, C2)]
    L = []
    for i, (nm, inp, out, k, g) in enumerate(cfg):
        d = {"op": "conv", "in": inp, "out": out, "k": k, "pad": k // 2, "weight": nm, "bits": wb[i]}
        if g != 1:
            d["groups"] = g
        if bb[i] is not None:
            d["bias"] = "b" + nm
            d["bbits"] = bb[i]
        L += [d, {"op": act}]
        if i == 0:
            L.append({"op": "maxpool", "size": 2})
    L.append({"op": "maxpool", "size": "all"})
    d = {"op": "dense", "in": C2, "out": 10, "weight": "wd", "bits": wb[4]}
    if bb[4] is not None:
        d["bias"] = "bwd"
        d["bbits"] = bb[4]
    L.append(d)
    return L


def shared_spec(
    C, iters=3, bits=1, bbits=4, midpool=False, pool="max", dshare=True, pshare=True
):
    L = [
        {
            "op": "conv",
            "in": 1,
            "out": C,
            "k": 3,
            "pad": 1,
            "weight": "w0",
            "bits": bits,
            "bias": "b0",
            "bbits": bbits,
        },
        {"op": "relu"},
        {"op": "maxpool", "size": 2},
    ]
    for i in range(iters):
        if midpool and i == iters // 2:
            L.append({"op": "maxpool", "size": 2})
        dw = "wdw" if dshare else f"wdw{i}"
        dwn = "bdw" if dshare else f"bdw{i}"
        pw = "wpw" if pshare else f"wpw{i}"
        pwn = "bpw" if pshare else f"bpw{i}"
        L += [
            {
                "op": "conv",
                "in": C,
                "out": C,
                "k": 3,
                "pad": 1,
                "groups": C,
                "weight": dw,
                "bits": bits,
                "bias": dwn,
                "bbits": bbits,
            },
            {"op": "relu"},
            {
                "op": "conv",
                "in": C,
                "out": C,
                "k": 1,
                "weight": pw,
                "bits": bits,
                "bias": pwn,
                "bbits": bbits,
            },
            {"op": "relu"},
        ]
    L += [
        {"op": pool + "pool", "size": "all"},
        {
            "op": "dense",
            "in": C,
            "out": 10,
            "weight": "wd",
            "bits": bits,
            "bias": "bd",
            "bbits": bbits,
        },
    ]
    return L


def model_size(model):
    return sum(
        math.ceil(len(t["data"]) * t["bits"] / 8) + 4 for t in model["tensors"].values()
    )


def eval_exact(model, xt, yt, draws=5):
    with torch.no_grad():
        T = {
            k: torch.tensor(t["data"], dtype=torch.float32).reshape(t["shape"])
            * t["scale"]
            for k, t in model["tensors"].items()
        }
        T = {k: v.to(DEV) for k, v in T.items()}

        def run(x):
            for l in model["layers"]:
                w, b = T.get(l.get("weight")), T.get(l.get("bias"))
                op = l["op"]
                if op == "conv":
                    x = F.conv2d(
                        x,
                        w,
                        b,
                        l.get("stride", 1),
                        l.get("pad", 0),
                        1,
                        l.get("groups", 1),
                    )
                elif op == "dense":
                    x = F.linear(x.flatten(1), w, b)
                elif op in ("maxpool", "avgpool"):
                    k = x.shape[2:] if l["size"] == "all" else l["size"]
                    x = (F.max_pool2d if op == "maxpool" else F.avg_pool2d)(x, k)
                else:
                    x = {"relu": torch.relu, "abs": torch.abs, "tanh": torch.tanh}[op](
                        x
                    )
            return x.flatten(1)

        guess = torch.cat(
            [run(nudge2(xt).to(DEV)).argmax(1).cpu() for _ in range(draws)]
        )
    y_rep = yt.repeat(draws)
    acc = (guess == y_rep).float().mean().item()
    per = {
        i: round(float((guess[y_rep == i] == i).float().mean().item()), 3)
        for i in range(10)
    }
    return acc, per


def count_ops(model):
    x = torch.zeros(1, 1, 14, 14, device=DEV)
    T = {
        k: torch.tensor(t["data"], dtype=torch.float32).reshape(t["shape"]).to(DEV)
        * t["scale"]
        for k, t in model["tensors"].items()
    }
    total = 0
    for l in model["layers"]:
        op = l["op"]
        if op == "conv":
            w, b = T[l["weight"]], T.get(l.get("bias"))
            out = F.conv2d(
                x, w, b, l.get("stride", 1), l.get("pad", 0), 1, l.get("groups", 1)
            )
            total += out.numel() * w.shape[1] * w.shape[2] * w.shape[3]
            x = out
        elif op == "dense":
            w, b = T[l["weight"]], T.get(l.get("bias"))
            out = F.linear(x.flatten(1), w, b)
            total += out.numel() * w.shape[1]
            x = out
        elif op in ("maxpool", "avgpool"):
            k = x.shape[2:] if l["size"] == "all" else l["size"]
            x = (F.max_pool2d if op == "maxpool" else F.avg_pool2d)(x, k)
        else:
            x = {"relu": torch.relu, "abs": torch.abs, "tanh": torch.tanh}[op](x)
    return total


def sample_batch(xb, yb, xc, cls_idx, batch, dataset="bc"):
    if dataset == "bal":
        i = torch.randint(len(xb), (batch,))
        return xb[i], yb[i]
    cs = torch.randint(10, (batch,))
    i = torch.empty(batch, dtype=torch.long)
    for c in range(10):
        m = cs == c
        n = int(m.sum())
        if n:
            arr = cls_idx[c]
            i[m] = arr[torch.randint(len(arr), (n,))]
    return xc[i], yt_dummy[i] if False else yc_global[i]


def run_train(
    spec,
    xt,
    yt,
    steps=12000,
    dataset="bc",
    lr=1.5e-3,
    kd=0.5,
    temp=1.5,
    fkd=0.25,
    teacher=None,
    fteacher=None,
    init_state=None,
    float_mode=False,
    seed=0,
    tag="s",
    log_every=2000,
):
    global xb_g, yb_g, xc_g, yc_global, cls_idx_g
    torch.manual_seed(seed)
    net = Net(spec, float_mode=float_mode).to(DEV)
    if init_state is not None:
        net.load_state_dict(init_state, strict=False)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.01)
    use_feat = fteacher is not None and fkd > 0
    feat_idxs = {
        i for i, l in enumerate(spec) if l["op"] in ("relu", "maxpool", "avgpool")
    }
    t0 = time.time()
    best = (-1, None)
    for step in range(1, steps + 1):
        cs = torch.randint(10, (128,))
        idx = torch.empty(128, dtype=torch.long)
        for c in range(10):
            m = cs == c
            n = int(m.sum())
            if n:
                arr = cls_idx_g[c]
                idx[m] = arr[torch.randint(len(arr), (n,))]
        xbatch = nudge2(xc_g[idx]).to(DEV)
        ybatch = yc_global[idx].to(DEV)
        if use_feat:
            out, sf = net.forward_feats(xbatch, feat_idxs)
        else:
            out = net(xbatch)
        ce = F.cross_entropy(out, ybatch, label_smoothing=0.05)
        loss = ce
        if teacher is not None and kd > 0:
            with torch.no_grad():
                tl = teacher(xbatch)
            logp = F.log_softmax(out / temp, 1)
            kd_loss = (
                F.kl_div(
                    logp,
                    F.log_softmax(tl / temp, 1),
                    reduction="batchmean",
                    log_target=True,
                )
                * temp
                * temp
            )
        else:
            kd_loss = 0.0
        if use_feat:
            with torch.no_grad():
                tf = fteacher.forward_feats(xbatch, feat_idxs)[1]
            fl = 0.0
            for sf_, tf_ in zip(sf, tf):
                fl = fl + ((sf_ - tf_) ** 2).mean() / (tf_.pow(2).mean() + 1e-4)
            fl = fl / len(sf)
            loss = (1 - kd - fkd) * ce + kd * kd_loss + fkd * fl
        elif teacher is not None and kd > 0:
            loss = (1 - kd) * ce + kd * kd_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                accs = [
                    (
                        (net(nudge2(xt).to(DEV)).argmax(1).cpu() == yt)
                        .float()
                        .mean()
                        .item()
                    )
                    for _ in range(2)
                ]
            msg = f"[{tag}] {step}/{steps} loss {loss.item():.3f} acc~ {sum(accs) / 2:.4f} ({time.time() - t0:.0f}s)"
            if not float_mode:
                model = net.export()
                acc, per = eval_exact(model, xt, yt, draws=3)
                msg += f" | EXACT size {model_size(model)} acc {acc:.4f} ops {count_ops(model)} layers {len(model['layers'])}"
                if acc > best[0]:
                    best = (acc, copy.deepcopy(model))
            print(msg, flush=True)
            net.train()
    net.eval()
    return net, best


if __name__ == "__main__":
    xb_g, yb_g, xc_g, yc_global, cls_idx_g, xt, yt = prepare_data()
    print("data", xc_g.shape, "test", xt.shape, flush=True)
    for n in ["test-images-idx3-ubyte.gz", "test-labels-idx1-ubyte.gz"]:
        dl(BASE_BC + n, os.path.join(DATA_DIR, "emnist-byclass-" + n))
    xct, yct = load_idx("emnist-byclass", "test", CHARS)
    bc_sel = []
    for c in range(10):
        ci = torch.nonzero(yct == c, as_tuple=False).flatten()
        if len(ci) > 400:
            ci = ci[torch.randperm(len(ci))[:400]]
        bc_sel.append(ci)
    bc_idx = torch.cat(bc_sel)
    xbc, ybc = xct[bc_idx].contiguous(), yct[bc_idx].contiguous()
    print("bc_test_bal", xbc.shape, flush=True)

    tspec = [
        {"op": "conv", "in": 1, "out": 32, "k": 3, "pad": 1, "weight": "c1w", "bias": "c1b", "bits": 8, "bbits": 8},
        {"op": "relu"}, {"op": "maxpool", "size": 2},
        {"op": "conv", "in": 32, "out": 64, "k": 3, "pad": 1, "weight": "c2w", "bias": "c2b", "bits": 8, "bbits": 8},
        {"op": "relu"},
        {"op": "conv", "in": 64, "out": 64, "k": 3, "pad": 1, "weight": "c3w", "bias": "c3b", "bits": 8, "bbits": 8},
        {"op": "relu"}, {"op": "maxpool", "size": "all"},
        {"op": "dense", "in": 64, "out": 10, "weight": "dw", "bias": "db", "bits": 8, "bbits": 8},
    ]
    teacher, _ = run_train(tspec, xt, yt, steps=10000, teacher=None, kd=0, fkd=0, float_mode=True, lr=2e-3, tag="TEACHER", log_every=5000)
    teacher.eval()
    with torch.no_grad():
        ta = sum((teacher(nudge2(xt).to(DEV)).argmax(1).cpu() == yt).float().mean().item() for _ in range(5)) / 5
    print("TEACHER ACC", round(ta, 4), flush=True)

    # (name, C1, C2, wbits, bbits, qat_steps, lr, seed)
    jobs = [
        ("M1_C17_26_33534", 17, 26, (3, 3, 5, 3, 4), (4, 4, 4, 4, 4), 14000, 3e-4, 0),
        ("M2_C20_26_33434bb3", 20, 26, (3, 3, 4, 3, 4), (3, 3, 3, 3, 3), 14000, 3e-4, 0),
        ("M3_C19_27_33434bb3", 19, 27, (3, 3, 4, 3, 4), (3, 3, 3, 3, 3), 14000, 3e-4, 0),
        ("M4_C18_26_43434", 18, 26, (4, 3, 4, 3, 4), (4, 4, 4, 4, 4), 14000, 3e-4, 0),
        ("M5_C17_26_33435", 17, 26, (3, 3, 4, 3, 5), (4, 4, 4, 4, 4), 14000, 3e-4, 0),
        ("R1_C16_24_b4_s2", 16, 24, (4, 4, 4, 4, 4), (4, 4, 4, 4, 4), 14000, 3e-4, 2),
        ("R2_C16_24_b4_s3_long", 16, 24, (4, 4, 4, 4, 4), (4, 4, 4, 4, 4), 24000, 2.5e-4, 3),
    ]
    fcache = {}
    results = []
    best700 = (-1, None, None)
    for name, C1, C2, wbits, bbits, ssteps, qlr, seed in jobs:
        sp = mk_spec_mixed(C1, C2, wbits, bbits, act="tanh")
        sz = spec_size(sp)
        fkey = (C1, C2, seed)
        if fkey not in fcache:
            spf = mk_spec_mixed(C1, C2, wbits, bbits, act="tanh", bits_override=8)
            fnet, _ = run_train(spf, xt, yt, steps=14000, seed=seed, teacher=teacher, kd=0.4, temp=1.5, fkd=0, float_mode=True, lr=2e-3, tag=f"F_C{C1}_{C2}_s{seed}", log_every=7000)
            fnet.eval()
            with torch.no_grad():
                fa = sum((fnet(nudge2(xt).to(DEV)).argmax(1).cpu() == yt).float().mean().item() for _ in range(5)) / 5
            print(f"FLOAT C{C1}_{C2} s{seed} acc {fa:.4f}", flush=True)
            fcache[fkey] = {k: v.cpu() for k, v in fnet.state_dict().items()}
        fstate = fcache[fkey]
        print(f"===== QAT {name} size={sz} lr={qlr} steps={ssteps} seed={seed} =====", flush=True)
        snet, best = run_train(sp, xt, yt, steps=ssteps, seed=seed, teacher=teacher, kd=0.4, temp=1.5, fkd=0,
                               init_state=fstate, lr=qlr, tag=name, log_every=2000)
        if best[1] is None:
            continue
        model = best[1]
        acc, per = eval_exact(model, xt, yt, draws=5)
        accbc, perbc = eval_exact(model, xbc, ybc, draws=3)
        szm = model_size(model)
        rec = dict(name=name, size=szm, acc5=acc, acc_bc=accbc, per=per, ops=count_ops(model), layers=len(model["layers"]))
        results.append(rec)
        print("RESULT", json.dumps(rec), flush=True)
        if szm <= 700 and acc > best700[0]:
            best700 = (acc, model, name)
    print("SUMMARY", json.dumps(results), flush=True)
    if best700[1] is not None:
        acc, model, name = best700
        js = json.dumps(model, separators=(",", ":"))
        print(f"BEST_LE700 name={name} size={model_size(model)} acc5={acc:.4f}", flush=True)
        print("BEGIN_MODEL_B64_BEST_LE700")
        print(base64.b64encode(js.encode()).decode())
        print("END_MODEL_B64_BEST_LE700", flush=True)
