
import os, sys, time, copy, numpy as np, torch, av
sys.path.insert(0, os.path.expanduser("~"))
import torch_xla.core.xla_model as xm, torch_xla.runtime as xr, torch_xla.distributed.spmd as xs
from wm import WorldDiT
from vae import VAE
from text_emb import encode

D = os.path.expanduser("~/wm_data"); OUT = os.path.expanduser("~/wm1b_run"); os.makedirs(OUT, exist_ok=True)
CFG_MODEL = dict(d=1408, depth=24, heads=22)
BATCH, LR, WARM, EMA = 32, 1e-4, 1000, 0.999
SAVE_EVERY = 1000
MAX_MIN = float(os.environ.get("MAX_MIN", 300))
PROMPT = "adding ingredients to skillet, kitchen counter. Now: add tomato sauce. [EA1-0024 1439s]"
TEST_STEPS, CFG = 40, 1.0
LOG = open(f"{OUT}/log.txt", "a", buffering=1)

def main():
    xr.use_spmd(); n = xr.global_runtime_device_count()
    mesh = xs.Mesh(np.arange(n), (n,), ("data",)); dev = xm.xla_device()
    st = np.load(os.path.expanduser("~/wm_run/lat_stats.npz")); mean, std = st["mean"], st["std"]
    np.savez(f"{OUT}/lat_stats.npz", mean=mean, std=std)
    lat = np.load(f"{D}/latents.npy").astype(np.float32)
    lat = torch.from_numpy((lat - mean) / std).to(torch.bfloat16).to(dev)
    emb = torch.from_numpy(np.load(f"{D}/txt_emb.npy")).to(torch.bfloat16).to(dev)
    msk = torch.from_numpy(np.load(f"{D}/txt_mask.npy")).to(dev)
    idx = torch.from_numpy(np.load(f"{D}/txt_idx.npy")).long().to(dev)
    Nseg = lat.shape[0]

    def fsdp(m):  # шардируем веса по чипам: FSDP через GSPMD
        for p in m.parameters():
            for dim in range(p.dim()):
                if p.shape[dim] % n == 0 and p.shape[dim] >= 256:
                    spec = [None] * p.dim(); spec[dim] = "data"
                    xs.mark_sharding(p, mesh, tuple(spec)); break
        return m

    model = WorldDiT(**CFG_MODEL)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    step0 = 0
    if os.path.exists(f"{OUT}/wm.pt"):
        sd = torch.load(f"{OUT}/wm.pt", map_location="cpu")
        model.load_state_dict(sd["model"]); ema.load_state_dict(sd.get("ema", sd["model"])); step0 = sd["step"]
        print(f"resumed from {step0}", file=LOG)
    model, ema = fsdp(model.to(dev)), fsdp(ema.to(dev))
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.0f}M", file=LOG)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + step0 + 1) / WARM))
    pm, pe = list(model.parameters()), list(ema.parameters())

    e_, m_ = encode([PROMPT])
    p_txt = torch.from_numpy(e_).float().repeat(2, 1, 1).to(dev)
    p_tm = torch.from_numpy(m_).repeat(2, 1).to(dev)
    p_drop = torch.tensor([False, True]).to(dev)
    v_ = VAE(); v_.load_state_dict(torch.load(os.path.expanduser("~/vae_run/last.pt"), map_location="cpu")["model"])
    dec = v_.dec.to(dev).eval().requires_grad_(False); del v_
    mean_t, std_t = torch.from_numpy(mean).float(), torch.from_numpy(std).float()

    def test_video(step):
        t_start = time.time()
        x = torch.randn(1, 128, 13, 8, 8, generator=torch.Generator().manual_seed(0)).to(dev)
        with torch.no_grad():
            for i in range(TEST_STEPS):
                t = torch.full((2, 13), 1 - i / TEST_STEPS).to(dev)
                with torch.autocast("xla", dtype=torch.bfloat16):
                    v = ema(torch.cat([x, x]), t, p_txt, p_tm, p_drop).float()
                x = x - (v[1:] + CFG * (v[:1] - v[1:])) / TEST_STEPS
                xm.mark_step()
            z = x.cpu() * std_t + mean_t
            with torch.autocast("xla", dtype=torch.bfloat16):
                vid = dec(z.to(dev)).float().clamp(-1, 1).cpu()
        vid = ((vid[0].permute(1, 2, 3, 0) + 1) * 127.5).byte().numpy()
        path = f"{OUT}/test_step{step:07d}.mp4"
        with av.open(path, "w") as c:
            s = c.add_stream("libx264", rate=24); s.width = s.height = 256; s.pix_fmt = "yuv420p"
            for fr in vid:
                for p in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")): c.mux(p)
            for p in s.encode(): c.mux(p)
        print(f"test video {path} ({time.time()-t_start:.0f}s)", file=LOG)

    def shard(x): xs.mark_sharding(x, mesh, ("data",) + (None,) * (x.dim() - 1)); return x
    def save(step):
        xm.save({"model": model.state_dict(), "ema": ema.state_dict(), "step": step, "cfg": CFG_MODEL}, f"{OUT}/wm.pt.tmp")
        os.replace(f"{OUT}/wm.pt.tmp", f"{OUT}/wm.pt"); print(f"saved {step}", file=LOG)
        try: test_video(step)
        except Exception as e: print(f"test video failed: {e}", file=LOG)

    t0, step = time.time(), step0
    while time.time() - t0 < MAX_MIN * 60:
        ii = torch.randint(0, Nseg, (BATCH,), device=dev)
        x0 = shard(lat[ii].float()); j = idx[ii]
        txt = shard(emb[j].float()); tm = shard(msk[j])
        B, Fr = x0.shape[0], x0.shape[2]
        t = torch.sigmoid(torch.randn(B, Fr, device=dev))
        same = torch.rand(B, 1, device=dev) < 0.5
        t = torch.where(same, t[:, :1].expand(B, Fr), t)
        drop = torch.zeros(B, dtype=torch.bool, device=dev)
        eps = torch.randn_like(x0); tt = t[:, None, :, None, None]
        xt = (1 - tt) * x0 + tt * eps
        with torch.autocast("xla", dtype=torch.bfloat16):
            pred = model(xt, t, txt, tm, drop)
        loss = ((pred.float() - (eps - x0)) ** 2).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(pm, 1.0); opt.step(); sched.step()
        with torch.no_grad():
            torch._foreach_mul_(pe, EMA); torch._foreach_add_(pe, [p.detach() for p in pm], alpha=1 - EMA)
        xm.mark_step(); step += 1
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} {(time.time()-t0)/60:.1f} min", file=LOG)
        if step % SAVE_EVERY == 0: save(step)
    save(step)

if __name__ == "__main__":
    main()
