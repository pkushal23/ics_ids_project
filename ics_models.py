"""Shared detector architectures and helpers for notebooks 02, 03 and 04.

This is the only copy of the architectures. Notebook 02 trains the targets with
`make_and_train`, so the state dicts in models/*.pt always match these classes.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ARCHS = ['LSTM-ED', 'CNN1D-AE', 'Transformer-AE']


class LSTMED(nn.Module):
    """LSTM encoder-decoder. The window is squeezed into one latent vector."""
    def __init__(self, D, hidden=64):
        super().__init__()
        self.enc = nn.LSTM(D, hidden, batch_first=True)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, D)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        z = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)   # latent repeated over T steps
        dec_out, _ = self.dec(z)
        return self.out(dec_out)


class CNNAE(nn.Module):
    """1D convolutional autoencoder. Compresses channels, then expands them back."""
    def __init__(self, D):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(D, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 16, 3, padding=1), nn.ReLU())
        self.dec = nn.Sequential(
            nn.Conv1d(16, 64, 3, padding=1), nn.ReLU(),
            nn.Conv1d(64, D, 3, padding=1))

    def forward(self, x):
        z = self.enc(x.transpose(1, 2))          # (B, D, T) -> (B, 16, T)
        return self.dec(z).transpose(1, 2)       # back to (B, T, D)


class TransformerAE(nn.Module):
    """Transformer autoencoder. Each timestep is projected to a small model width (bottleneck)."""
    def __init__(self, D, T, d_model=16, nhead=4, layers=2):
        super().__init__()
        self.proj = nn.Linear(D, d_model)
        self.pos = nn.Parameter(torch.zeros(1, T, d_model))
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=64,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, D)

    def forward(self, x):
        h = self.proj(x) + self.pos
        return self.out(self.encoder(h))


def build(arch, D, T):
    if arch == 'LSTM-ED':
        return LSTMED(D)
    if arch == 'CNN1D-AE':
        return CNNAE(D)
    if arch == 'Transformer-AE':
        return TransformerAE(D, T)
    raise ValueError(f'Unknown architecture: {arch}')


def make_and_train(arch, W, D, T, device, seed, epochs=15, batch=256, lr=1e-3, verbose=True):
    """Build a fresh model with a fixed seed and train it to reconstruct W."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build(arch, D, T).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(torch.tensor(W)), batch_size=batch, shuffle=True)
    loss_fn = nn.MSELoss()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for (xb,) in loader:
            xb = xb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        if verbose and (ep == 0 or (ep + 1) % 5 == 0):
            print(f'  epoch {ep+1:02d}/{epochs}  loss {tot/len(W):.6f}')
    model.eval()
    return model


def load_model(arch, path, D, T, device):
    model = build(arch, D, T).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def score_tensor(model, X):
    """Differentiable reconstruction-error score S(X) (paper Eq. 1), one value per window."""
    return ((model(X) - X) ** 2).mean(dim=(1, 2))


def input_grad(model, X):
    """Gradient of the summed score with respect to the input windows X (a tensor)."""
    # cuDNN can't run an LSTM backward pass in eval mode, so it is disabled for this step.
    with torch.backends.cudnn.flags(enabled=False):
        X = X.detach().clone().requires_grad_(True)
        g, = torch.autograd.grad(score_tensor(model, X).sum(), X)
    return g


@torch.no_grad()
def scores(model, W, device, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(W), bs):
        xb = torch.tensor(W[i:i + bs]).to(device)
        out.append(score_tensor(model, xb).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0, dtype='float32')
