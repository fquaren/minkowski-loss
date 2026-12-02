import torch
n, h, w = 16, 100.0, 2
def run(K, lam):
    Y = torch.zeros(K, n)
    for k in range(K):
        Y[k, k:k + w] = h                          # core at one of K positions (K = 16: unknown; K = 4: partly known)
    ys = torch.sort(Y[0]).values
    best = None
    for seed in range(3):
        torch.manual_seed(seed)
        f = (Y.mean(0) + 0.5 * torch.randn(n)).clamp_min(0).requires_grad_(True)
        opt = torch.optim.Adam([f], lr=1.0)
        for _ in range(8000):
            opt.zero_grad()
            loss = ((f[None] - Y) ** 2).mean() + lam * (torch.sort(f).values - ys).abs().mean()
            loss.backward(); opt.step()
        if best is None or loss.item() < best[0]:
            best = (loss.item(), f.detach().clone(), ((f[None] - Y) ** 2).mean().item())
    _, p, mse = best
    return p.max().item(), mse, (p >= 50).sum().item()
for K in (16, 4):
    m0 = None
    for lam in (0, 3, 10, 30, 100):
        pk, mse, nex = run(K, lam)
        m0 = m0 or mse
        print(f"K={K:2d} lam={lam:4d}: peak {pk:6.1f}  MSE {mse:7.1f} ({100*(mse/m0-1):+5.1f}%)  pixels>=50 {nex}")
