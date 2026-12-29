"""
Phase 11 W3 - place recognition (PLACE) on KITTI Object with SYNTHETIC revisits (KITTI Object has no second drive through a place):
frames 0-2999, frame id % 5 == 0 = test database (600), queries = the same places after a synthetic change; value = recall@1.
  LiDAR  query = another random subset of the points, full random yaw, shift up to 2 m, 3 cm noise. Reference: 32-bin height histogram.
  image  query = random homography (corner shift up to 12 %), gain, blur, noise; 96x320. Reference: 32x32 grey-pixel descriptor.
pass >= reference + 0.05 (when the reference is above 0.90: half of its remaining error must be removed; fixed before the runs); learned models also last-10% <= 0.8 x first-10% loss. Learned models are LIGHT re-implementations trained from scratch
with one common loss (symmetric InfoNCE, temperature 0.1, batch 24) instead of the triplet / quadruplet losses of the papers.
Consecutive frames of one drive can be near duplicates in the database, so recall@1 below 1 does not always mean a wrong place.
  LiDAR: pointnetvlad pcan lpdnet spherevlad rinet oreos bevplace scancontextpp(CPU, not learned)   image: spevlad multires regionvlad mixvpr patchnetvlad
"""
import argparse
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

K = Path(os.environ.get("P11_KITTI", P.DATA / "Physical_AI" / "KITTI_Object" / "training")); NP = 16384
IMG = ("spevlad", "multires", "regionvlad", "mixvpr", "patchnetvlad")


def prep(img, n):
    import cv2
    f = P.P2_ROOT / "datasets" / f"p11_place_{'img' if img else 'pts'}_{n}.npy"; d = K / ("image_2" if img else "velodyne"); ids = sorted(p.stem for p in d.glob("*.png" if img else "*.bin"))[:n]
    if len(ids) < 10:
        raise FileNotFoundError(f"missing: {d}")
    te = np.array([int(i) % 5 == 0 for i in ids])
    if not f.exists():
        r = np.random.RandomState(777); o = []
        for i in ids:
            if img:
                o.append(cv2.resize(cv2.imread(str(d / f"{i}.png")), (320, 96), interpolation=cv2.INTER_AREA))
            else:
                p = np.fromfile(d / f"{i}.bin", np.float32).reshape(-1, 4)[:, :3]; q = np.hypot(p[:, 0], p[:, 1]); p = p[(q < 50) & (q > 2)]; o.append(p[r.choice(len(p), NP, len(p) < NP)].astype(np.float16))
        t = f.with_suffix(".tmp.npy"); np.save(t, np.stack(o)); t.replace(f)
    return np.load(f), te


def sub(x, n, g):                               # random subset of n points per cloud
    i = torch.rand(x.shape[:2], device=x.device, generator=g).topk(n, 1)[1]; return x.gather(1, i[..., None].expand(-1, -1, 3))


def view(p, g):                                 # query cloud: yaw, shift, noise; returns cloud and yaw
    B = len(p); r = lambda *s: torch.rand(*s, device=p.device, generator=g); a = r(B) * 2 * math.pi; c, s = a.cos(), a.sin(); q = p.clone(); q[..., :2] += (r(B, 1, 2) - .5) * 4; x, y = q[..., 0], q[..., 1]
    return torch.stack([c[:, None] * x - s[:, None] * y, s[:, None] * x + c[:, None] * y, q[..., 2]], -1) + torch.randn(p.shape, device=p.device, generator=g) * .03, a


def change(x, g):                               # x B,3,H,W in 0..1
    B, dev = len(x), x.device; r = lambda *s: torch.rand(*s, device=dev, generator=g); c = torch.tensor([[-1., -1], [1, -1], [1, 1], [-1, 1]], device=dev); d = c[None] * (1 - r(B, 4, 2) * .24); A = torch.zeros(B, 8, 8, device=dev); b = d.reshape(B, 8)
    for i in range(4):
        X, Y = c[i]; u, v = d[:, i, 0], d[:, i, 1]; A[:, 2 * i, 0], A[:, 2 * i, 1], A[:, 2 * i, 2] = X, Y, 1; A[:, 2 * i, 6], A[:, 2 * i, 7] = -u * X, -u * Y; A[:, 2 * i + 1, 3], A[:, 2 * i + 1, 4], A[:, 2 * i + 1, 5] = X, Y, 1; A[:, 2 * i + 1, 6], A[:, 2 * i + 1, 7] = -v * X, -v * Y
    M = torch.cat([torch.linalg.solve(A, b), torch.ones(B, 1, device=dev)], 1).view(B, 3, 3); H, W = x.shape[2:]; yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij"); q = torch.stack([xx, yy, torch.ones_like(xx)], -1).view(1, -1, 3) @ M.transpose(1, 2)
    y = F.grid_sample(x, (q[..., :2] / q[..., 2:]).view(B, H, W, 2), align_corners=True); y = F.avg_pool2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), 3, 1); return (y * (r(B, 1, 1, 1) * .9 + .5) + torch.randn(y.shape, device=dev, generator=g) * .04).clamp(0, 1)


class VLAD(nn.Module):                          # x B,C,N ; optional point weights
    def __init__(s, c, k=16, out=256):
        super().__init__(); s.a = nn.Conv1d(c, k, 1); s.c = nn.Parameter(torch.randn(k, c) * .1); s.o = nn.Linear(k * c, out) if out else None

    def raw(s, x, w=None):
        a = s.a(x).softmax(1); a = a if w is None else a * w; v = torch.einsum("bkn,bcn->bkc", a, x) - a.sum(2)[..., None] * s.c; return F.normalize(F.normalize(v, dim=2).flatten(1), dim=1)

    def forward(s, x, w=None):
        v = s.raw(x, w); return s.o(v) if s.o else v


def m1(*c):
    return nn.Sequential(*[l for i in range(len(c) - 1) for l in (nn.Conv1d(c[i], c[i + 1], 1, bias=False), nn.BatchNorm1d(c[i + 1]), nn.ReLU())])


def m2(*c):
    return nn.Sequential(*[l for i in range(len(c) - 1) for l in (nn.Conv2d(c[i], c[i + 1], 1, bias=False), nn.BatchNorm2d(c[i + 1]), nn.LeakyReLU(.2))])


def take(x, i):                                 # x B,N,C ; i B,M,k
    return x[torch.arange(len(x), device=x.device)[:, None, None], i]


def knn(q, x, k):
    return torch.cdist(q, x).topk(k, largest=False)[1]


class PointNetVLAD(nn.Module):
    n = 2048

    def __init__(s):
        super().__init__(); s.f = m1(3, 64, 64, 128, 256); s.v = VLAD(256)

    def forward(s, p):
        return s.v(s.f(p.transpose(1, 2) / 20))


class PCAN(PointNetVLAD):                       # contextual attention: per-point weight from multi-scale neighbourhood context
    def __init__(s):
        super().__init__(); s.g = nn.ModuleList(m2(256 + 3, 32) for _ in range(2)); s.w = nn.Conv1d(64 + 256, 1, 1)

    def forward(s, p):
        f = s.f(p.transpose(1, 2) / 20); q = p[:, :256]; c = []
        for g, k in zip(s.g, (16, 64)):
            i = knn(q, p, k); c.append(g(torch.cat([(take(p, i) - q[:, :, None]) / 5, take(f.transpose(1, 2), i)], -1).permute(0, 3, 1, 2)).amax(3))
        c = torch.cat(c, 1); j = knn(p, q, 1)[..., 0]; c = c.gather(2, j[:, None].expand(-1, 64, -1)); w = torch.sigmoid(s.w(torch.cat([c, f], 1))); return s.v(f, w)


class LPDNet(nn.Module):                        # local eigenvalue features + graph aggregation in feature space and in Cartesian space
    n = 1024

    def __init__(s):
        super().__init__(); s.i = m1(3 + 5, 64, 64); s.a, s.b = m2(128, 64), m2(64 + 3, 128); s.o = m1(192, 256); s.v = VLAD(256)

    def forward(s, p):
        i = knn(p, p, 16); d = take(p, i) - p[:, :, None]
        with torch.no_grad(), torch.autocast(p.device.type, enabled=False):
            C = torch.einsum("bnki,bnkj->bnij", d, d) / 16 + 1e-4 * torch.eye(3, device=p.device); e = torch.linalg.eigvalsh(C.cpu()).to(p.device).clamp(min=1e-6); t = e.sum(-1); g = torch.stack([e[..., 0] / t, (e[..., 2] - e[..., 1]) / e[..., 2], (e[..., 1] - e[..., 0]) / e[..., 2], d.norm(dim=-1).amax(-1) / 5, C[..., 2, 2] / t], -1)
        f = s.i(torch.cat([p / 20, g], -1).transpose(1, 2)).transpose(1, 2); n = take(f, knn(f, f, 16)); a = s.a(torch.cat([n - f[:, :, None], f[:, :, None].expand_as(n)], -1).permute(0, 3, 1, 2)).amax(3); b = s.b(torch.cat([d / 5, take(a.transpose(1, 2), i)], -1).permute(0, 3, 1, 2)).amax(3); return s.v(s.o(torch.cat([a, b], 1)))


def pano(p, H=32, W=180):                       # range panorama (nearest point per cell) + height
    r = p.norm(dim=-1); el = torch.asin((p[..., 2] / r).clamp(-1, 1)) * 57.2958; u = ((torch.atan2(p[..., 1], p[..., 0]) / (2 * math.pi) + .5) * W).long() % W; v = ((3 - el) / 28 * H).long().clamp(0, H - 1); k = v * W + u; B = len(p)
    o = torch.full((B, H * W), 1e3, device=p.device).scatter_reduce(1, k, r, "amin"); z = torch.full((B, H * W), -5., device=p.device).scatter_reduce(1, k, p[..., 2], "amax"); m = o < 999; return torch.stack([torch.where(m, o / 50, 0 * o), torch.where(m, z / 3, 0 * z), m.float()], 1).view(B, 3, H, W)


class Cc(nn.Module):                            # convolution with circular padding in azimuth
    def __init__(s, i, o, st=(1, 1)):
        super().__init__(); s.c = nn.Conv2d(i, o, 3, st, bias=False); s.b = nn.BatchNorm2d(o)

    def forward(s, x):
        return F.relu(s.b(s.c(F.pad(F.pad(x, (1, 1, 0, 0), mode="circular"), (0, 0, 1, 1)))))


class SphereVLAD(nn.Module):
    n = NP // 2

    def __init__(s):
        super().__init__(); s.f = nn.Sequential(Cc(3, 32), Cc(32, 64, (2, 2)), Cc(64, 64), Cc(64, 128, (2, 2)), Cc(128, 128, (2, 1))); s.v = VLAD(128)

    def forward(s, p):
        return s.v(s.f(pano(p)).flatten(2))


class OREOS(nn.Module):                         # one CNN on the panorama, two heads: place vector and yaw vector; the yaw difference is regressed
    n = NP // 2

    def __init__(s):
        super().__init__(); s.f = nn.Sequential(Cc(3, 32), Cc(32, 64, (2, 2)), Cc(64, 64), Cc(64, 128, (2, 2)), Cc(128, 128, (2, 3)), nn.Flatten()); d = 128 * 4 * 15; s.p = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 256)); s.y = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64)); s.h = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(s, p):
        f = s.f(pano(p)); s.last = s.y(f); return s.p(f)

    def aux(s, ya, yb, a):
        o = F.normalize(s.h(torch.cat([ya, yb], 1)), dim=1); return .2 * (1 - (o * torch.stack([a.cos(), a.sin()], 1)).sum(1)).mean()


class RINet(nn.Module):                         # polar sector features, circular (shift-equivariant) 1D network, attention pooling = yaw invariant
    n = NP // 2

    def __init__(s, A=60, R=20):
        super().__init__(); s.A, s.R = A, R; c = lambda i, o, d: nn.Sequential(nn.Conv1d(i, o, 3, padding=d, dilation=d, padding_mode="circular", bias=False), nn.BatchNorm1d(o), nn.LeakyReLU(.1)); s.f = nn.ModuleList([c(2 * R, 128, 1), c(128, 128, 2), c(128, 128, 4), c(128, 128, 8)]); s.a = nn.Conv1d(128, 1, 1); s.o = nn.Linear(4 * 256, 256)

    def forward(s, p):
        r = p[..., :2].norm(dim=-1); u = ((torch.atan2(p[..., 1], p[..., 0]) / (2 * math.pi) + .5) * s.A).long() % s.A; v = (r / 50 * s.R).long().clamp(0, s.R - 1); k = v * s.A + u; B = len(p); z = torch.full((B, s.R * s.A), -3., device=p.device).scatter_reduce(1, k, p[..., 2], "amax").view(B, s.R, s.A); n = torch.zeros(B, s.R * s.A, device=p.device).scatter_add(1, k, torch.ones_like(r)).view(B, s.R, s.A); x = torch.cat([z / 3, torch.log1p(n) / 4], 1); o = []
        for f in s.f:
            x = f(x); w = s.a(x).softmax(2); o += [(x * w).sum(2), x.amax(2)]
        return s.o(torch.cat(o, 1))


class BEVPlace(nn.Module):                      # BEV density image; the CNN sees 8 rotations, features are rotated back and max-pooled (group convolution), then VLAD
    n = NP // 2

    def __init__(s, R=8):
        super().__init__(); s.R = R; c = lambda i, o, st=1: nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()); s.f = nn.Sequential(c(1, 24), c(24, 48, 2), c(48, 48), c(48, 96, 2), c(96, 96)); s.v = VLAD(96)

    def rot(s, x, k):
        a = 2 * math.pi * k / s.R; c, d = math.cos(a), math.sin(a); return F.grid_sample(x, F.affine_grid(torch.tensor([[[c, -d, 0], [d, c, 0]]], device=x.device, dtype=x.dtype).expand(len(x), -1, -1), x.shape, align_corners=False), align_corners=False)

    def forward(s, p):
        G = 80; ij = ((p[..., :2] / 40 + 1) / 2 * G).long(); ok = ((ij >= 0) & (ij < G)).all(-1); k = (ij[..., 1].clamp(0, G - 1) * G + ij[..., 0].clamp(0, G - 1)); x = (torch.log1p(torch.zeros(len(p), G * G, device=p.device).scatter_add(1, k, ok.float())) / 3).view(-1, 1, G, G); y = torch.stack([s.rot(s.f(s.rot(x, r)), -r) for r in range(s.R)]).amax(0); return s.v(y.flatten(2))


# ---------------------------------------------------------------------------------------------- images
class Cnn(nn.Module):
    n = 0

    def __init__(s, c=192):
        super().__init__(); f = lambda i, o, st=1: nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()); s.f = nn.Sequential(f(3, 32, 2), f(32, 64, 2), f(64, 64), f(64, 128, 2), f(128, 128), f(128, c, 2), f(c, c))

    def b(s, x):
        return s.f((x - .4) / .25)              # B,C,6,20


class SPEVLAD(Cnn):                             # spatial pyramid 1x1, 1x3, 2x4 with one shared VLAD
    def __init__(s):
        super().__init__(); s.v = VLAD(192, 16, 0); s.o = nn.ModuleList(nn.Linear(16 * 192, 32) for _ in range(12)); s.w = nn.Linear(12 * 32, 256)

    def forward(s, x):
        y = s.b(x); c = [y[:, :, i * 6 // a:(i + 1) * 6 // a, j * 20 // b:(j + 1) * 20 // b] for a, b in ((1, 1), (1, 3), (2, 4)) for i in range(a) for j in range(b)]; return s.w(torch.cat([o(s.v(q.flatten(2))) for o, q in zip(s.o, c)], 1))


class MultiRes(Cnn):                            # low-resolution image pyramid, one VLAD over the union of all features
    def __init__(s):
        super().__init__(); s.v = VLAD(192)

    def forward(s, x):
        return s.v(torch.cat([s.b(x if k == 1 else F.interpolate(x, scale_factor=k, mode="bilinear")).flatten(2) for k in (1, .75, .5)], 2))


class RegionVLAD(Cnn):                          # the 24 most energetic 3x3 regions of the feature map are pooled and aggregated by VLAD
    def __init__(s):
        super().__init__(); s.v = VLAD(192)

    def forward(s, x):
        y = s.b(x); e = F.avg_pool2d(y.pow(2).mean(1, keepdim=True), 3, 1, 1).flatten(2); r = F.avg_pool2d(y, 3, 1, 1).flatten(2); i = e.topk(24, 2)[1]; return s.v(r.gather(2, i.expand(-1, r.shape[1], -1)), torch.sigmoid(e.gather(2, i)))


class MixVPR(Cnn):                              # feature mixer MLPs over the flattened maps, then channel and row projection
    def __init__(s):
        super().__init__(); s.m = nn.ModuleList(nn.Sequential(nn.LayerNorm(120), nn.Linear(120, 120), nn.ReLU(), nn.Linear(120, 120)) for _ in range(4)); s.c, s.r = nn.Linear(192, 64), nn.Linear(120, 4)

    def forward(s, x):
        y = s.b(x).flatten(2)
        for m in s.m:
            y = y + m(y)
        return s.r(s.c(y.transpose(1, 2)).transpose(1, 2)).flatten(1)


class PatchNetVLAD(MultiRes):                   # NetVLAD global descriptor for the shortlist; re-ranking by mutual nearest patch-VLADs with a consistent offset
    def forward(s, x):
        return s.v(s.b(x).flatten(2))

    @torch.no_grad()
    def patches(s, x):
        y = s.b(x); B, C, H, W = y.shape; a = s.v.a(y.flatten(2)).softmax(1).view(B, -1, 1, H, W); v = (a * (y[:, None] - s.v.c[None, :, :, None, None])).flatten(1, 2); v = F.avg_pool2d(v, 3, 1).flatten(2).view(B, -1, C, (H - 2) * (W - 2)); return F.normalize(F.normalize(v, dim=2).flatten(1, 2), dim=1).transpose(1, 2)

    def rerank(s, q, db, top):
        out = []
        for i in range(len(q)):
            S = q[i][None] @ db[top[i]].transpose(1, 2); a, b = S.argmax(2), S.argmax(1); n = torch.arange(S.shape[1], device=S.device)[None]; mu = b.gather(1, a) == n; W = 18; dx, dy = (a % W - n % W).float(), (a // W - n // W).float(); w = mu.float(); z = w.sum(1, keepdim=True).clamp(min=1); mx, my = (dx * w).sum(1, keepdim=True) / z, (dy * w).sum(1, keepdim=True) / z; out.append(top[i][(w * torch.exp(-((dx - mx) ** 2 + (dy - my) ** 2) / 8)).sum(1).argmax()])
        return torch.stack(out)


M = {"pointnetvlad": PointNetVLAD, "pcan": PCAN, "lpdnet": LPDNet, "spherevlad": SphereVLAD, "oreos": OREOS, "rinet": RINet, "bevplace": BEVPlace, "spevlad": SPEVLAD, "multires": MultiRes, "regionvlad": RegionVLAD, "mixvpr": MixVPR, "patchnetvlad": PatchNetVLAD}


def scpp(db, q):                                # Scan Context++: polar context (max height, 20 x 60) with root-shifted database copies, best column shift by FFT
    def ctx(p, sh=0.):
        x, y = p[..., 0], p[..., 1] - sh; r = np.hypot(x, y); u = ((np.arctan2(y, x) / (2 * np.pi) + .5) * 60).astype(int) % 60; v = (r / 50 * 20).astype(int); k = v < 20; o = np.zeros((20, 60), np.float32); np.maximum.at(o, (v[k], u[k]), p[k, 2] + 2); return o
    F_ = lambda c: np.fft.rfft(c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-6), axis=2)     # cosine distance per sector, as in Scan Context
    Q = F_(np.stack([ctx(p) for p in q])); S = np.full((len(q), len(db)), -1e9)
    for sh in (-2., 0., 2.):
        D = F_(np.stack([ctx(p, sh) for p in db]))
        for i in range(len(Q)):
            S[i] = np.maximum(S[i], np.fft.irfft((np.conj(Q[i])[None] * D).sum(1), n=60, axis=1).max(1) / 60)
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=[*M, "scancontextpp"]); ap.add_argument("--name", required=True); ap.add_argument("--frames", type=int, default=3000); ap.add_argument("--steps", type=int, default=5000); ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--bs", type=int, default=24); a = ap.parse_args(); img = a.model in IMG; sc = a.model == "scancontextpp"

    def body(job):
        torch.manual_seed(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() and not sc else "cpu"); X, te = prep(img, a.frames); X = torch.from_numpy(X); tr, ts = np.where(~te)[0], np.where(te)[0]; rng = np.random.RandomState(P.SEED); g = torch.Generator(dev).manual_seed(P.SEED); gt = torch.Generator(dev).manual_seed(12345)
        ld = lambda i: X[i].to(dev).permute(0, 3, 1, 2).float() / 255 if img else X[i].to(dev).float(); y = torch.arange(len(ts), device=dev); rec = lambda S: float((S.argmax(1) == y).float().mean()); job.extra(database=len(ts), data="KITTI Object, synthetic revisit", seed=P.SEED); n = 2048 if sc else M[a.model].n; ds, qs = [], []

        def pair(x, g):                         # (database view, query view, yaw)
            if img:
                return x, change(x, g), None
            u, v = sub(x, 2 * min(n, NP // 2), g).chunk(2, 1); v, w = view(v, g); return u, v, w
        def simple(x):
            if img:
                z = F.interpolate(x.mean(1, keepdim=True), size=(32, 32), mode="area").flatten(1); z = z - z.mean(1, keepdim=True)
            else:
                z = torch.stack([torch.histc(p[:, 2], 32, -3, 3) for p in x])
            return F.normalize(z, dim=1)
        if sc:
            u, v = [], []
            for i in ts:
                p, q, _ = pair_full(ld([i]), gt); u.append(p[0].numpy()); v.append(q[0].numpy())
            r = [rec(torch.from_numpy(scpp(u, v))) for _ in range(2)]; ref = rec(torch.cat([simple(torch.from_numpy(q)[None]) for q in v]) @ torch.cat([simple(torch.from_numpy(p)[None]) for p in u]).T); job.res["criteria"]["metric_min"] = round(min(ref + .05, (1 + ref) / 2), 4); job.res["baseline"] = ref; job.extra(ref_height_histogram=ref); job.finish(r[0], *(("ok", "") if r[0] == r[1] else ("fail", "not_repeatable"))); return
        net = M[a.model]().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); t0 = time.time(); st = 0; lab = torch.arange(a.bs, device=dev); job.extra(params=sum(p.numel() for p in net.parameters()), light_reimplementation=True)
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            u, v, w = pair(ld(rng.choice(tr, a.bs, False)), g); e = net(u); ya = getattr(net, "last", None); f = net(v); S = F.normalize(e, dim=1) @ F.normalize(f, dim=1).T / .1; l = (F.cross_entropy(S, lab) + F.cross_entropy(S.T, lab)) / 2
            if ya is not None:
                l = l + net.aux(ya, net.last, w)
            opt.zero_grad(set_to_none=True); l.backward(); q = nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if not torch.isfinite(q):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); sch.step(); job.log_step(st, 0, l.item()); st += 1
            if st % 1000 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval(); sd, sq, pd, pq = [], [], [], []
        with torch.no_grad():
            for i in np.array_split(ts, max(1, len(ts) // 20)):
                u, v, _ = pair(ld(i), gt); ds.append(F.normalize(net(u), dim=1)); qs.append(F.normalize(net(v), dim=1)); sd.append(simple(u)); sq.append(simple(v))
                if a.model == "patchnetvlad":
                    pd.append(net.patches(u)); pq.append(net.patches(v))
            S = torch.cat(qs) @ torch.cat(ds).T; r1 = rec(S); ref = rec(torch.cat(sq) @ torch.cat(sd).T); job.extra(recall5=float((S.topk(5, 1)[1] == y[:, None]).any(1).float().mean()))
            if pd:
                job.extra(recall1_before_rerank=r1); r1 = float((net.rerank(torch.cat(pq), torch.cat(pd), S.topk(20, 1)[1]) == y).float().mean())
        torch.save(net.state_dict(), job.dir / "model.pth"); job.res["criteria"]["metric_min"] = round(min(ref + .05, (1 + ref) / 2), 4); job.res["baseline"] = ref; job.extra(simple_reference_recall1=ref, train_min=round((time.time() - t0) / 60, 1)); job.finish(r1)

    def pair_full(x, g):
        u, v = sub(x, NP, g).chunk(2, 1); v, w = view(v, g); return u, v, w
    P.run_guarded(lambda: P.Job(a.name, "PLACE", "S-run" if sc else "S-train", "recall_at_1", criteria={"metric_min": 0.} if sc else {"loss_drop": .8, "metric_min": 0.}), body)
