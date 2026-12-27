"""scripts/run_ugs_sparse_port.py on the Apple GPU: same options, same steps, single precision, edges added in blocks."""

import torch

import run_ugs_sparse_port as port

DEVICE, BLOCK = "mps", 100_000


def push(value, x, source, target, n):
    out = torch.zeros(n, x.shape[1], device=x.device)
    for i in range(0, len(source), BLOCK):
        out.index_add_(0, target[i:i + BLOCK], x[source[i:i + BLOCK]] * value[i:i + BLOCK, None])
    return out


class Propagate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, x, e):
        ctx.save_for_backward(value, x)
        ctx.e = e
        return push(value, x, e.row, e.col, e.n)

    @staticmethod
    def backward(ctx, g):
        value, x = ctx.saved_tensors
        e = ctx.e
        gv = torch.cat([(x[e.row[i:i + BLOCK]] * g[e.col[i:i + BLOCK]]).sum(1) for i in range(0, len(e.row), BLOCK)]) if ctx.needs_input_grad[0] else None
        return gv, push(value, g, e.col, e.row, e.n) if ctx.needs_input_grad[1] else None, None


class Edges(port.Edges):
    def cuda(self):
        self.row, self.col = self.row.to(DEVICE), self.col.to(DEVICE)
        return self


class EdgeListGCN(port.EdgeListGCN):
    def forward(self, x, adj, val_test=False):
        value = self.adj_mask1_train * self.adj_mask2_fixed
        scale = torch.ones(adj.n, device=value.device).index_add(0, adj.row, value).pow(-0.5)
        scale = torch.where(torch.isinf(scale), torch.zeros_like(scale), scale)
        value = value * scale[adj.row] * scale[adj.col]
        for ln in range(self.layer_num):
            x = self.net_layer[ln](Propagate.apply(value, x, adj) + (scale * scale)[:, None] * x)
            if ln < self.layer_num - 1:
                x = self.relu(x)
                x = x if val_test else self.dropout(x)
        return x


def noise_for(adj, exact):
    def add_trainable_mask_noise(model, c):
        for i, mask in enumerate((model.adj_mask1_train, model.net_layer[0].weight_mask_train, model.net_layer[1].weight_mask_train)):
            mask.requires_grad = False
            draw = torch.rand((adj.n, adj.n))[adj.row.cpu(), adj.col.cpu()] if exact and i == 0 else torch.rand(mask.shape)
            mask.add_((2 * draw - 1).to(mask.device) * c * mask)
            mask.requires_grad = True
    return add_trainable_mask_noise


def compatibility():
    original()
    torch.Tensor.cuda = lambda self, *a, **k: self.to(DEVICE)
    torch.nn.Module.cuda = lambda self, *a, **k: self.to(DEVICE)


original = port.wrapper.install_compatibility
port.wrapper.install_compatibility = compatibility
port.Edges, port.Propagate, port.EdgeListGCN, port.noise_for = Edges, Propagate, EdgeListGCN, noise_for

if __name__ == "__main__":
    port.main()
