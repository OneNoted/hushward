import sys, json, types, math
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, soundfile as sf
from safetensors.torch import load_file

class Mamba(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        di = expand * d_model; r = math.ceil(d_model / 16)
        self.di, self.r, self.ds = di, r, d_state
        self.in_proj = nn.Linear(d_model, 2 * di, bias=False)
        self.conv1d = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(di, r + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(r, di, bias=True)
        self.A_log = nn.Parameter(torch.zeros(di, d_state)); self.D = nn.Parameter(torch.zeros(di))
        self.out_proj = nn.Linear(di, d_model, bias=False)
    def forward(self, h):
        L = h.shape[1]
        x, z = self.in_proj(h).chunk(2, -1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L]).transpose(1, 2)
        dt, B, C = self.x_proj(x).split([self.r, self.ds, self.ds], -1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.to(h.dtype))
        s = torch.zeros(h.shape[0], self.di, self.ds, device=h.device, dtype=h.dtype); ys = []
        for l in range(L):
            d = dt[:, l, :, None]
            s = torch.exp(d * A) * s + d * B[:, l, None] * x[:, l, :, None]
            ys.append((s * C[:, l, None]).sum(-1))
        y = torch.stack(ys, 1) + x * self.D
        return self.out_proj(y * F.silu(z))
m = types.ModuleType('mamba_ssm'); m.Mamba = Mamba; sys.modules['mamba_ssm'] = m
sys.path.insert(0, sys.argv[1])
from models.generator_SEMamba_time_d4 import SEMamba
from models.stfts import mag_phase_stft, mag_phase_istft
cfg = json.load(open(sys.argv[1] + '/config.json'))
dtype = torch.float64 if sys.argv[5:] == ['f64'] else torch.float32
torch.set_default_dtype(dtype)
net = SEMamba(cfg); net.load_state_dict({k: v.to(dtype) for k, v in load_file(sys.argv[2]).items()}, strict=True); net = net.cuda().eval()
y, sr = sf.read(sys.argv[3], dtype='float64'); y = torch.tensor(y, dtype=dtype)[None].cuda()
even = lambda v: v + v % 2
n, h = even(320 * sr // 8000), even(40 * sr // 8000)
with torch.no_grad():
    mag, pha, _ = mag_phase_stft(y, n, h, n, 'relu_log1p')
    a, p, _ = net(mag, pha)
    z = torch.expm1(torch.relu(a)); a[:, :, (torch.sum(z == 0, 1) / z.shape[1] > 0.5)[0]] = 0
    w = mag_phase_istft(a, p, n, h, n, 'relu_log1p')[0].cpu().numpy()
out = np.full(y.shape[1], 1e-8); out[:min(len(w), len(out))] = w[:len(out)]
sf.write(sys.argv[4], out, sr, subtype='DOUBLE')
