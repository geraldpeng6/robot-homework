"""rl_sar TorchScript weights -> npz: python networks/convert.py model.pt out.npz   (needs torch 2.7; newer versions we tried have no torch.jit.load)"""
import torch, sys, numpy as np
m = torch.jit.load(sys.argv[1], map_location="cpu"); m.eval()
for n, x in m.named_modules():
    if x.original_name not in ("Linear", "ELU"): print("--", n or "root", x.original_name); print(x.code[:900] if hasattr(x, "code") else "")
    else: print(n, x.original_name)
s = {k: v.numpy() for k, v in m.state_dict().items()}; print({k: v.shape for k, v in s.items()}); torch.manual_seed(0)
n = 270 if any(k.startswith("estimator") for k in s) else 45; x = torch.randn(20, n); y = torch.cat([m(a[None]) for a in x]).detach().numpy()
np.savez(sys.argv[2], _x=x.numpy(), _y=y, **s)   # _x, _y: 20 random inputs and torch's outputs, used by `python networks/wang.py` to check the NumPy version
