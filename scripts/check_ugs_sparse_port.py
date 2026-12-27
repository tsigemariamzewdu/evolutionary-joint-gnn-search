# one forward and backward pass, official dense model against the edge-list model, double precision, random masks
import sys,os; sys.path.insert(0,"scripts"); import numpy as np, torch
import run_ugs_sparse_port as port; port.wrapper.install_compatibility()
S=os.path.expanduser("~/assignments/external/ugs-official/NodeClassification"); sys.path.insert(0,S); os.chdir(S)
import net, pruning, utils, warnings; warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float64)
A,X,y,tr,va,te=utils.load_data("cora"); A,X=A.double(),X.double(); r,c=map(lambda t:t.numpy(),torch.nonzero(A,as_tuple=True)); E=port.Edges(r,c,len(X))
out=[]
for M,adj in ((net.net_gcn,A),(port.EdgeListGCN,E)):
    pruning.setup_seed(7); m=M([1433,512,7],adj); pruning.add_mask(m); m=m.double(); g=torch.Generator().manual_seed(1); w=torch.rand(len(r),generator=g)+.3; f=(torch.rand(len(r),generator=g)>.3).double()
    with torch.no_grad():
        if adj is A:
            m.adj_mask1_train[r,c]=w; m.adj_mask2_fixed[r,c]=f
        else: m.adj_mask1_train.copy_(w); m.adj_mask2_fixed.copy_(f)
    pruning.setup_seed(9); o=m(X,adj); torch.nn.functional.cross_entropy(o[tr],y[tr]).backward(); G=m.adj_mask1_train.grad; out.append((o.detach(),G[r,c] if adj is A else G,m.net_layer[0].weight_mask_train.grad,m.net_layer[1].weight_orig_weight.grad))
print("largest relative difference: output, edge-mask gradient, weight gradients:",[float((a-b).abs().max()/a.abs().max()) for a,b in zip(*out)])
