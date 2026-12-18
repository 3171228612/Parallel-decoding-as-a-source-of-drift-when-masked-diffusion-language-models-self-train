# verify block-decoding order in rsi_min2.sample with a dummy net (CPU, seconds)
import torch, rsi_min2 as R
class Dummy(torch.nn.Module):
    def forward(self, x):
        self.trace.append((x != R.MASK).clone())
        return torch.zeros(x.shape[0], x.shape[1], R.V)
net = Dummy(); net.trace = []
g = torch.Generator().manual_seed(0)
try:
    R.sample(net, "mdlm", 3, 4, "rand", "cpu", g, B=16)
except AssertionError:
    print("ASSERT FAILED; steps traced", len(net.trace))
for s, rev in enumerate(net.trace[:6] + net.trace[-2:]):
    print(s, "revealed positions (seq 0):", rev[0].nonzero().flatten().tolist())
