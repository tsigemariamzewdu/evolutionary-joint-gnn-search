"""Same GASSIP model with its own, random, or its lowest-ranked 70% of edges. Validation data only."""
import sys, torch
import gassip_port as G, pilot_sparsifiers as P
torch.set_num_threads(2); cfg = tuple(map(float, sys.argv[1:6])); w, rate, mr, drop, decay = int(cfg[0]), *cfg[1:]
und, S, keep, ops, masks, prob = G.search("Cora", 9901, w, rate, mr, drop, decay); E = und.shape[1]; n = round(.7 * E)
_, _, y, train, *_ = P.load("Cora"); near = train[und[0]] | train[und[1]]
top = torch.zeros(E, dtype=torch.bool); top[S.topk(n).indices] = True; rnd = torch.zeros(E, dtype=torch.bool); torch.manual_seed(1); rnd[torch.randperm(E)[:n]] = True
low = torch.zeros(E, dtype=torch.bool); low[(-S).topk(n).indices] = True
print(ops, "native keep", float(keep.float().mean()), "edges", E, "touching a training node", int(near.sum()))
print("share of training-node edges kept: top", float(top[near].float().mean()), "random", float(rnd[near].float().mean()))
for name, k in (("searched 70%", top), ("random 70%", rnd), ("lowest 70%", low)): print(name, {a: round(b, 1) for a, b in G.retrain("Cora", 9901, und, k, ops, masks, w, rate, drop, decay).items()})
