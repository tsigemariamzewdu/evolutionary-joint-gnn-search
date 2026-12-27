"""Our own implementation of GASSIP (Xie et al., KDD 2024), written from the paper because no public code was found.

Stated in the paper and followed: five operations, two layers, sigmoid masks on edges and operation weights, a learnable
threshold, K = 2 sampled architectures, beta = 0.001, lambda1 = lambda2 = 1, 250 supernet epochs, 10 warm-up epochs, Adam.
Not stated, so chosen here: widths, learning rates, dropout, weight decay, mask initial values, GAT heads, retraining length.
The pilot hides every test label.
"""
import argparse, json, time
import torch, torch.nn.functional as F
import pilot_sparsifiers as pilot

OPS = ("gcn", "gat", "sage", "arma", "linear"); K, BETA, L1, L2, EPOCHS, WARM = 2, 1e-3, 1.0, 1.0, 250, 10


def gather(n, col, m): return torch.zeros((n,) + m.shape[1:]).index_add(0, col, m)


class Op(torch.nn.Module):
    def __init__(self, kind, a, b, last):
        super().__init__(); self.kind = kind; self.heads = 1 if last or kind != "gat" else 8; self.b = b // self.heads
        n = {"gcn": 1, "gat": 1, "sage": 2, "arma": 2, "linear": 1}[kind]
        self.w = torch.nn.ParameterList(torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.empty(a, b))) for _ in range(n))
        self.s = torch.nn.ParameterList(torch.nn.Parameter(.01 * torch.randn(a, b)) for _ in range(n))
        self.bias = torch.nn.Parameter(torch.zeros(b))
        if kind == "gat": self.att = torch.nn.Parameter(torch.nn.init.xavier_uniform_(torch.empty(2, self.heads, self.b)))
    def weight(self, i, hard): return self.w[i] * ((self.s[i] > 0).float() if hard else torch.sigmoid(self.s[i]))
    def forward(self, x, ei, m, hard):
        n = len(x); r, c = ei; h = x @ self.weight(0, hard)
        if self.kind == "linear": return h + self.bias
        if self.kind == "sage": return h + gather(n, c, m[:, None] * (x @ self.weight(1, hard))[r]) / gather(n, c, m).clamp(min=1e-6)[:, None] + self.bias
        if self.kind == "arma":
            d = gather(n, c, m).clamp(min=1e-6).pow(-.5); return gather(n, c, (d[r] * m * d[c])[:, None] * h[r]) + x @ self.weight(1, hard) + self.bias
        if self.kind == "gcn":
            d = (gather(n, c, m) + 1).pow(-.5); return gather(n, c, (d[r] * m * d[c])[:, None] * h[r]) + (d * d)[:, None] * h + self.bias
        h = h.view(n, self.heads, self.b); loop = torch.arange(n); R, C = torch.cat([r, loop]), torch.cat([c, loop]); M = torch.cat([m, torch.ones(n)])[:, None]
        e = F.leaky_relu((h * self.att[0]).sum(-1)[R] + (h * self.att[1]).sum(-1)[C], .2)
        top = torch.full((n, self.heads), -1e9).scatter_reduce(0, C[:, None].expand_as(e), e.detach(), "amax"); a = torch.exp(e - top[C]) * M
        return gather(n, C, (a / gather(n, C, a).clamp(min=1e-12)[C])[..., None] * h[R]).reshape(n, -1) + self.bias


class Net(torch.nn.Module):
    def __init__(self, f, width, classes, drop, picked=None):
        super().__init__(); self.drop = drop; kinds = [OPS, OPS] if picked is None else [(k,) for k in picked]
        self.layers = torch.nn.ModuleList(torch.nn.ModuleList(Op(k, a, b, i) for k in ks) for i, (ks, a, b) in enumerate(zip(kinds, (f, width), (width, classes))))
    def forward(self, x, ei, m, mix, hard=False):
        for i, ops in enumerate(self.layers):
            x = F.dropout(x, self.drop, self.training); x = sum(p * op(x, ei, m, hard) for p, op in zip(mix[i], ops) if not (isinstance(p, float) and p == 0))
            if i == 0: x = z = F.relu(x)
        return x, z


def search(name, seed, width, rate, mask_rate, drop, decay, epochs=EPOCHS):
    torch.manual_seed(seed); x, und, y, train, val, _, classes = pilot.load(name); und = und if und.shape[0] == 2 else und.T
    ei = torch.cat([und, und.flip(0)], 1); E = und.shape[1]; r, c = ei; n = len(x); net = Net(x.shape[1], width, classes, drop)
    alpha = torch.nn.Parameter(1e-3 * torch.randn(2, len(OPS))); S = torch.nn.Parameter(1 + .01 * torch.randn(E)); g = torch.nn.Parameter(torch.tensor(.5))
    ow = torch.optim.Adam(net.parameters(), rate, weight_decay=decay); oa = torch.optim.Adam([alpha], mask_rate); og = torch.optim.Adam([S, g], mask_rate)
    deg = gather(n, c, torch.ones(2 * E)).clamp(min=1); idx = torch.where(train)[0]; gs = torch.zeros(K, E)
    for t in range(epochs):
        mask = torch.sigmoid(S - g); m = mask.repeat(2); net.train()
        out, _ = net(x, ei, m.detach(), F.softmax(alpha, 1).detach()); ow.zero_grad(); F.cross_entropy(out[train], y[train]).backward(); ow.step()
        if t < WARM: continue
        with torch.no_grad():
            net.eval(); out, z = net(x, ei, m, F.softmax(alpha, 1)); label = torch.where(train, y, out.argmax(1))
            off = gather(n, c, (label[r] != label[c]).float()) / deg; node_view = F.cosine_similarity(z[und[0]], z[und[1]]) + L1 * .5 * (off[und[0]] + off[und[1]])
            hard_edge = (gs.std(0) + L2 * node_view).repeat(2); theta = F.softmax((gather(n, c, hard_edge) / deg)[idx], 0)
        net.train(); gg = []
        for k in range(K):
            pick = torch.multinomial(F.softmax(alpha.detach(), 1), 1)[:, 0]; mix = [[1. if j == p else 0. for j in range(len(OPS))] for p in pick.tolist()]
            mask = torch.sigmoid(S - g); out, _ = net(x, ei, mask.repeat(2), mix); q = mask.clamp(1e-6, 1 - 1e-6)
            loss = (theta * F.cross_entropy(out[idx], y[idx], reduction="none")).sum() - BETA * (q * q.log() + (1 - q) * (1 - q).log()).mean()
            a, b = torch.autograd.grad(loss, [S, g]); gs[k] = a; gg.append(b)
        S.grad = gs.mean(0) / (gs.std(0) + 1e-8); g.grad = torch.stack(gg).mean(); og.step()
        out, _ = net(x, ei, torch.sigmoid(S - g).detach().repeat(2), F.softmax(alpha, 1)); oa.zero_grad(); oa_loss = F.cross_entropy(out[val], y[val]); alpha.grad = torch.autograd.grad(oa_loss, alpha)[0]; oa.step()
    keep = torch.sigmoid(S - g) >= g; best = alpha.argmax(1).tolist()
    return und, S.detach(), keep.detach(), [OPS[i] for i in best], [net.layers[i][j].state_dict() for i, j in enumerate(best)], F.softmax(alpha, 1).detach()


def retrain(name, seed, und, keep, ops, masks, width, rate, drop, decay, epochs=300, patience=100):
    torch.manual_seed(seed); x, _, y, train, val, hold, classes = pilot.load(name); e = und[:, keep]; ei = torch.cat([e, e.flip(0)], 1); one = torch.ones(ei.shape[1])
    net = Net(x.shape[1], width, classes, drop, ops); mix = [[1.], [1.]]
    for layer, state in zip(net.layers, masks):
        for i, s in enumerate(layer[0].s): s.data = state[f"s.{i}"].clone(); s.requires_grad_(False)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], rate, weight_decay=decay); best = (1e9,); wait = 0
    for t in range(epochs):
        net.train(); out, _ = net(x, ei, one, mix, True); opt.zero_grad(); F.cross_entropy(out[train], y[train]).backward(); opt.step(); net.eval()
        with torch.no_grad(): out, _ = net(x, ei, one, mix, True); loss = float(F.cross_entropy(out[val], y[val])); ok = out.argmax(1) == y
        if loss < best[0]: best = (loss, 100 * float(ok[val].float().mean()), 100 * float(ok[hold].float().mean())); wait = 0
        else: wait += 1
        if wait == patience: break
    kept = sum(float((s > 0).float().mean()) for l in net.layers for s in l[0].s) / sum(len(l[0].s) for l in net.layers)
    return {"validation": best[1], "holdout": best[2], "weights_kept": kept}


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--dataset", default="Cora"); p.add_argument("--seed", type=int, default=9901); p.add_argument("--width", type=int, default=64)
    p.add_argument("--rate", type=float, default=.01); p.add_argument("--mask-rate", type=float, default=.01); p.add_argument("--dropout", type=float, default=.6); p.add_argument("--decay", type=float, default=5e-4); a = p.parse_args()
    torch.set_num_threads(2); t = time.time(); und, S, keep, ops, masks, prob = search(a.dataset, a.seed, a.width, a.rate, a.mask_rate, a.dropout, a.decay); took = time.time() - t
    E = und.shape[1]; top = torch.zeros(E, dtype=torch.bool); top[S.topk(round(.7 * E)).indices] = True; row = {**vars(a), "ops": ops, "native_edges": float(keep.float().mean()), "search_seconds": round(took, 1)}
    if keep.any(): row["native"] = retrain(a.dataset, a.seed, und, keep, ops, masks, a.width, a.rate, a.dropout, a.decay)
    row["at_70"] = retrain(a.dataset, a.seed, und, top, ops, masks, a.width, a.rate, a.dropout, a.decay); row["seconds"] = round(time.time() - t, 1); print(json.dumps(row), flush=True)
