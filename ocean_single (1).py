"""
Subsurface Ocean Temperature Reconstruction - SINGLE FILE, CSV-BASED.

Run:   python ocean_single.py
It will:
  1. create 'ocean_data.csv' (synthetic demo data) if the file does not exist,
  2. load the CSV, train a U-Net on CPU, evaluate per depth,
  3. estimate uncertainty (MC Dropout) and compute Cyclone Heat Potential,
  4. save plots into ./results/

Use your OWN data: put a CSV named 'ocean_data.csv' next to this file with columns
  date, lat, lon, sst, sss, ssh, u_cur, v_cur, u_wind, v_wind,
  t_0, t_5, t_10, t_20, t_30, t_50, t_75, t_100, t_125, t_150, t_200, t_300, t_500, t_700, t_1000
(one row per day x grid point; land points simply left out).

Needs: pip install torch numpy pandas matplotlib
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV_PATH = "ocean_data.csv"
RESULTS_DIR = "results"
DEPTHS = [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000]
IN_COLS = ["sst", "sss", "ssh", "u_cur", "v_cur", "u_wind", "v_wind"]
OUT_COLS = [f"t_{d}" for d in DEPTHS]

EPOCHS = 25
BATCH_SIZE = 8
LR = 1e-3
DROPOUT = 0.15
MC_SAMPLES = 20
SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------- 1. DEMO CSV
def make_demo_csv(path, n_days=100, H=32, W=48):
    """Synthetic (fake but physically-shaped) data written in long CSV format."""
    rng = np.random.default_rng(SEED)
    lats = np.linspace(5, 30, H)
    lons = np.linspace(45, 105, W)
    yy, xx = np.meshgrid(np.linspace(0, 3, H), np.linspace(0, 3, W), indexing="ij")
    pattern = np.sin(yy) * np.cos(xx)
    land = np.zeros((H, W), bool)
    land[:6, :8] = True  # small fake coastline

    rows = []
    start = np.datetime64("2020-01-01")
    for t in range(n_days):
        season = np.sin(2 * np.pi * t / 365)
        eddy = np.exp(-(((yy - 1.5 - 0.5 * np.sin(t / 15)) ** 2) + ((xx - 1.5) ** 2)) / 0.3)
        sst = 28 + 1.5 * season + 1.5 * pattern + 1.0 * eddy + rng.normal(0, 0.2, (H, W))
        sss = 34 + 0.4 * pattern - 0.3 * eddy + rng.normal(0, 0.05, (H, W))
        ssh = 0.1 * pattern + 0.25 * eddy + rng.normal(0, 0.01, (H, W))
        u_c = 0.2 * np.cos(xx) + 0.1 * eddy + rng.normal(0, 0.03, (H, W))
        v_c = 0.2 * np.sin(yy) - 0.1 * eddy + rng.normal(0, 0.03, (H, W))
        u_w = 3 + 2 * season + rng.normal(0, 0.7, (H, W))
        v_w = 1 + rng.normal(0, 0.7, (H, W))
        # thermocline gets deeper where SSH is high (physically sensible link)
        z0 = 60 + 400 * ssh
        temps = []
        for d in DEPTHS:
            frac = 1 / (1 + np.exp((d - z0) / 40.0))
            temps.append(6 + (sst - 6) * frac + 2.0 * np.exp(-d / 500.0) * (0.5 * pattern + 0.5 * eddy)
                         + rng.normal(0, 0.1, (H, W)))
        date = str(start + np.timedelta64(t, "D"))
        for i in range(H):
            for j in range(W):
                if land[i, j]:
                    continue
                rows.append([date, lats[i], lons[j], sst[i, j], sss[i, j], ssh[i, j],
                             u_c[i, j], v_c[i, j], u_w[i, j], v_w[i, j]]
                            + [tmp[i, j] for tmp in temps])
    df = pd.DataFrame(rows, columns=["date", "lat", "lon"] + IN_COLS + OUT_COLS)
    df.to_csv(path, index=False, float_format="%.4f")
    print(f"Created demo CSV '{path}' with {len(df):,} rows.")


# ---------------------------------------------------------------- 2. LOAD CSV
def load_csv(path):
    """CSV (long format) -> arrays X (T,7,H,W), Y (T,15,H,W), mask (H,W)."""
    df = pd.read_csv(path)
    missing = [c for c in ["date", "lat", "lon"] + IN_COLS + OUT_COLS if c not in df.columns]
    if missing:
        sys.exit(f"CSV is missing columns: {missing}")
    dates = np.sort(df["date"].unique())
    lats = np.sort(df["lat"].unique())
    lons = np.sort(df["lon"].unique())
    T, H, W = len(dates), len(lats), len(lons)
    di = pd.Series(range(T), index=dates)[df["date"]].values
    li = pd.Series(range(H), index=lats)[df["lat"]].values
    wi = pd.Series(range(W), index=lons)[df["lon"]].values

    X = np.full((T, len(IN_COLS), H, W), np.nan, np.float32)
    Y = np.full((T, len(OUT_COLS), H, W), np.nan, np.float32)
    for k, c in enumerate(IN_COLS):
        X[di, k, li, wi] = df[c].values
    for k, c in enumerate(OUT_COLS):
        Y[di, k, li, wi] = df[c].values
    mask = ~np.isnan(X[0, 0])  # True = ocean
    print(f"Loaded: {T} days, grid {H}x{W}, ocean points {mask.sum()}")
    return X, Y, mask, dates, lats, lons


# ---------------------------------------------------------------- 3. MODEL
def block(i, o, p):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Dropout2d(p))


class UNet(nn.Module):
    """Encoder compresses surface maps into an embedding; decoder (with skip
    connections) expands it into one temperature map per depth."""

    def __init__(self, cin=7, cout=15, p=DROPOUT):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, 16, p), block(16, 32, p), block(32, 64, p)
        self.bott = block(64, 96, p)           # <- the "embedding"
        self.pool = nn.MaxPool2d(2)
        self.u3, self.d3 = nn.ConvTranspose2d(96, 64, 2, 2), block(128, 64, p)
        self.u2, self.d2 = nn.ConvTranspose2d(64, 32, 2, 2), block(64, 32, p)
        self.u1, self.d1 = nn.ConvTranspose2d(32, 16, 2, 2), block(32, 16, p)
        self.out = nn.Conv2d(16, cout, 1)

    @staticmethod
    def _cat(a, b):
        if a.shape[-2:] != b.shape[-2:]:
            a = nn.functional.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([a, b], 1)

    def forward(self, x, return_embedding=False):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        emb = self.bott(self.pool(e3))
        d3 = self.d3(self._cat(self.u3(emb), e3))
        d2 = self.d2(self._cat(self.u2(d3), e2))
        d1 = self.d1(self._cat(self.u1(d2), e1))
        y = self.out(d1)
        return (y, emb) if return_embedding else y


def masked_mse(pred, target, mask):
    m = mask.unsqueeze(1).expand_as(pred)
    return ((pred - target) ** 2)[m].mean()


# ---------------------------------------------------------------- 4. TRAIN
def train_model(Xtr, Ytr, Xva, Yva, mask):
    model = UNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    m = torch.from_numpy(mask)
    best, best_state, hist = 1e9, None, []

    def run(X, Y, train):
        model.train(train)
        idx = np.random.permutation(len(X)) if train else np.arange(len(X))
        tot = 0.0
        with torch.set_grad_enabled(train):
            for s in range(0, len(X), BATCH_SIZE):
                b = idx[s:s + BATCH_SIZE]
                xb, yb = torch.from_numpy(X[b]), torch.from_numpy(Y[b])
                mb = m.unsqueeze(0).expand(len(b), -1, -1)
                loss = masked_mse(model(xb), yb, mb)
                if train:
                    opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(b)
        return tot / len(X)

    for ep in range(1, EPOCHS + 1):
        tr, va = run(Xtr, Ytr, True), run(Xva, Yva, False)
        sched.step(va)
        hist.append((tr, va))
        if va < best:
            best = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"Epoch {ep:2d}/{EPOCHS} | train {tr:.4f} | val {va:.4f}")
    model.load_state_dict(best_state)
    return model, hist


# ---------------------------------------------------------------- 5. EVALUATE
def evaluate(model, X, Y, mask, ystats):
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(torch.from_numpy(X[i:i + 8])) for i in range(0, len(X), 8)]).numpy()
    mean, std = ystats
    pred = pred * std[None, :, None, None] + mean[None, :, None, None]
    true = Y * std[None, :, None, None] + mean[None, :, None, None]
    rows = []
    for d, depth in enumerate(DEPTHS):
        p, t = pred[:, d][:, mask], true[:, d][:, mask]
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        bias = float(np.mean(p - t))
        corr = float(np.corrcoef(p.ravel(), t.ravel())[0, 1])
        r2 = float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))
        rows.append((depth, rmse, corr, bias, r2))
    df = pd.DataFrame(rows, columns=["depth_m", "rmse_C", "corr", "bias_C", "r2"])
    print("\nPER-DEPTH TEST METRICS (real units, test period only)")
    print(df.round(3).to_string(index=False))
    df.to_csv(f"{RESULTS_DIR}/metrics_per_depth.csv", index=False)
    return df, pred, true


# ---------------------------------------------------------------- 6. UNCERTAINTY
@torch.no_grad()
def mc_uncertainty(model, x, n=MC_SAMPLES):
    """Keep ONLY dropout active, run the same input n times: mean = prediction,
    std = uncertainty."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, nn.Dropout2d):
            mod.train()
    s = torch.stack([model(x) for _ in range(n)])
    model.eval()
    return s.mean(0), s.std(0)


# ---------------------------------------------------------------- 7. TCHP
def tchp_profile(depths, temps):
    """Tropical Cyclone Heat Potential in kJ/cm^2 and D26 depth (m)."""
    depths, temps = np.asarray(depths, float), np.asarray(temps, float)
    if temps[0] < 26:
        return 0.0, 0.0
    d26 = depths[-1]
    for i in range(len(depths) - 1):
        if temps[i] >= 26 > temps[i + 1]:
            d26 = depths[i] + (temps[i] - 26) / (temps[i] - temps[i + 1] + 1e-9) * (depths[i + 1] - depths[i])
            break
    z = list(depths[depths <= d26]) + ([d26] if depths[depths <= d26][-1] < d26 else [])
    t = list(temps[:len(depths[depths <= d26])]) + ([26.0] if depths[depths <= d26][-1] < d26 else [])
    ex = np.clip(np.array(t) - 26, 0, None)
    integ = (np.trapezoid if hasattr(np, "trapezoid") else np.trapz)(ex, z)
    return float(1025 * 4178 * integ * 1e-7), float(d26)


# ---------------------------------------------------------------- MAIN
def main():
    if not os.path.exists(CSV_PATH):
        make_demo_csv(CSV_PATH)
    X, Y, mask, dates, lats, lons = load_csv(CSV_PATH)

    # chronological split (no shuffling -> no leakage)
    T = len(X)
    a, b = int(T * 0.7), int(T * 0.85)
    # normalise with TRAIN statistics only
    xm = np.nanmean(X[:a][:, :, mask], axis=(0, 2)); xs = np.nanstd(X[:a][:, :, mask], axis=(0, 2)) + 1e-6
    ym = np.nanmean(Y[:a][:, :, mask], axis=(0, 2)); ys = np.nanstd(Y[:a][:, :, mask], axis=(0, 2)) + 1e-6
    Xn = np.nan_to_num((X - xm[None, :, None, None]) / xs[None, :, None, None]).astype(np.float32)
    Yn = np.nan_to_num((Y - ym[None, :, None, None]) / ys[None, :, None, None]).astype(np.float32)

    model, hist = train_model(Xn[:a], Yn[:a], Xn[a:b], Yn[a:b], mask)
    metrics, pred, true = evaluate(model, Xn[b:], Yn[b:], mask, (ym, ys))

    # ---- uncertainty on one test day
    x0 = torch.from_numpy(Xn[b:b + 1])
    mu, sd = mc_uncertainty(model, x0)
    unc = (sd[0].numpy() * ys[:, None, None])[:, mask].mean(axis=1)

    # ---- TCHP map for that day
    day_pred = pred[0]
    H, W = mask.shape
    tchp = np.full((H, W), np.nan)
    for i in range(H):
        for j in range(W):
            if mask[i, j]:
                tchp[i, j] = tchp_profile(DEPTHS, day_pred[:, i, j])[0]

    # ---- plots
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    ax[0, 0].plot([h[0] for h in hist], label="train"); ax[0, 0].plot([h[1] for h in hist], label="val")
    ax[0, 0].set_title("Training curve (normalised MSE)"); ax[0, 0].legend()
    ax[0, 1].plot(metrics.depth_m, metrics.rmse_C, "o-"); ax[0, 1].invert_xaxis()
    ax[0, 1].set_title("RMSE vs depth (°C)"); ax[0, 1].set_xlabel("Depth (m)")
    ax[0, 2].plot(metrics.depth_m, metrics["corr"], "o-", color="green"); ax[0, 2].invert_xaxis()
    ax[0, 2].set_title("Correlation vs depth"); ax[0, 2].set_xlabel("Depth (m)")
    ax[1, 0].plot(DEPTHS, unc, "o-", color="red"); ax[1, 0].invert_xaxis()
    ax[1, 0].set_title("MC-Dropout uncertainty vs depth (°C)"); ax[1, 0].set_xlabel("Depth (m)")
    k = DEPTHS.index(100)
    im = ax[1, 1].imshow(np.where(mask, day_pred[k], np.nan), origin="lower", cmap="turbo")
    ax[1, 1].set_title("Predicted temperature @100 m"); plt.colorbar(im, ax=ax[1, 1])
    im = ax[1, 2].imshow(tchp, origin="lower", cmap="inferno")
    ax[1, 2].set_title("TCHP (kJ/cm²)"); plt.colorbar(im, ax=ax[1, 2])
    plt.tight_layout(); plt.savefig(f"{RESULTS_DIR}/summary.png", dpi=130)
    print(f"\nSaved {RESULTS_DIR}/summary.png and {RESULTS_DIR}/metrics_per_depth.csv")


if __name__ == "__main__":
    main()
