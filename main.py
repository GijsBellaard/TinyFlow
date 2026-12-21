import argparse, copy, math, os
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision.utils import make_grid
from PIL import Image

DATASETS = {
    'mnist': dict(channels=1, img_size=28, num_classes=10),
    'celeba': dict(channels=3, img_size=64, num_classes=0),
}

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h

        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(self.n1(x)).view(B, N, 3, self.h, self.dh) # [B, N, 3, h, dh]
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0) # 3 x [B, h, N, dh]
        if self.dh >= 32: # fused attention kernels are only faster for large enough heads
            a = F.scaled_dot_product_attention(q, k, v) # [B, h, N, dh]
        else:
            a = (q @ k.transpose(-1, -2)) * self.dh ** -.5 # [B, h, N, N]
            a = a.softmax(-1) @ v # [B, h, N, dh]
        x = x + self.o(a.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))

def sinusoidal_embedding(t, d): # [B] -> [B, d] sinusoidal embedding of t in [0, 1]
    f = torch.exp(torch.arange(d // 2, device=t.device) * (-math.log(10000) / (d // 2)))
    a = 1000 * t[:, None].float() * f
    return torch.cat([a.sin(), a.cos()], -1)

class Model(nn.Module):
    def __init__(self, embedding_dim, depth, heads, patch_size, patch_stride, channels=1, img_size=28, num_classes=10):
        super().__init__()
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.depth = depth
        self.num_classes = num_classes # index num_classes is the NULL class meaning 'no class', used for CFG
        self.g = (img_size - patch_size) // patch_stride + 1

        self.proj = nn.Conv2d(channels, embedding_dim, patch_size, stride=patch_stride)
        self.pos = nn.Parameter(torch.randn(1, self.g * self.g, embedding_dim) * .02)
        self.cls = nn.Embedding(num_classes + 1, embedding_dim) # + 1 for the NULL class
        self.time = nn.Linear(embedding_dim, embedding_dim)
        self.depth_emb = nn.Parameter(torch.randn(depth, 1, 1, embedding_dim) * .02)
        self.block = Block(embedding_dim, heads)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x, t, y):
        h = self.proj(x) # [B, C, H, W] -> [B, D, g, g]
        h = h.flatten(2).transpose(1, 2) # [B, D, g, g] -> [B, N, D]
        h = h + self.pos
        c = self.cls(y).unsqueeze(1) # [B] -> [B, 1, D]
        s = self.time(sinusoidal_embedding(t, h.shape[-1])).unsqueeze(1) # [B] -> [B, 1, D]
        h = torch.cat([c, s, h], 1) # prepend class and time tokens -> [B, 2 + N, D]
        for i in range(self.depth):
            h = self.block(h + self.depth_emb[i])
        h = self.norm(h[:, 2:]) # drop class and time tokens -> [B, N, D]
        h = h.transpose(1, 2).unflatten(2, (self.g, self.g)).contiguous() # [B, N, D] -> [B, D, g, g]
        return F.conv_transpose2d(h, self.proj.weight, stride=self.patch_stride) # [B, D, g, g] -> [B, C, H, W]

def unit_from_uint8(x): # [0, 255] -> [-1, 1]
    return x.float() / 255 * 2 - 1

def uint8_from_unit(x): # [-1, 1] -> [0, 255]
    return ((x.clamp(-1, 1) + 1) / 2 * 255).round().byte()

def load_data(dataset): # uint8 images [N, C, H, W], labels [N]
    if dataset == 'mnist':
        mnist_train = MNIST('./data', train=True, download=True)
        mnist_test = MNIST('./data', train=False, download=True)
        return {
            'train_x': mnist_train.data.unsqueeze(1),
            'train_y': mnist_train.targets,
            'test_x': mnist_test.data.unsqueeze(1),
            'test_y': mnist_test.targets,
        }
    if dataset == 'celeba':
        if not os.path.exists('./data/celeba64.pt'):
            raise SystemExit('./data/celeba64.pt not found, run prep_celeba.py first')
        celeba = torch.load('./data/celeba64.pt')
        celeba_train = celeba['train']
        celeba_test = celeba['test']
        return {
            'train_x': celeba_train,
            'train_y': torch.zeros(len(celeba_train), dtype=torch.long),
            'test_x': celeba_test,
            'test_y': torch.zeros(len(celeba_test), dtype=torch.long),
        }
    raise ValueError(f'Unknown dataset: {dataset}')

def train(model, X, Y, steps, batch_size, lr, warmup, ema_decay, class_dropout):
    device = next(model.parameters()).device
    X, Y = X.to(device), Y.to(device)
    params = list(model.parameters())
    ema = [torch.zeros_like(q) for q in params] # ema of parameters
    loss_ema = torch.zeros((), device=device) # ema of loss
    fwd = torch.compile(model, mode='max-autotune') if device.type == 'cuda' else model
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95), fused=device.type == 'cuda')
    W = max(1, int(warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / W))

    it = 0
    try:
        for it in range(steps):
            idx = torch.randint(0, X.shape[0], (batch_size,), device=device)
            x1, y = unit_from_uint8(X[idx]), Y[idx]
            drop = torch.rand(batch_size, device=device) < class_dropout # drop class to learn unconditional too
            y = torch.where(drop, model.num_classes, y)
            u = (torch.arange(batch_size, device=device) + torch.rand(1, device=device)) / batch_size
            t = torch.sigmoid(torch.special.ndtri(u.clamp(1e-5, 1 - 1e-5)) * 0.8 - 0.8) # shifted logit-normal spread
            x0 = torch.randn_like(x1)
            tt = t.view(-1, 1, 1, 1)
            xt = (1 - tt) * x0 + tt * x1
            with torch.autocast(device.type, torch.bfloat16):
                x1_pred = fwd(xt, t, y)
            loss = (((x1_pred.float() - x1) / (1 - tt).clamp(min=0.2)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema, params, 1 - ema_decay)
                loss_ema.lerp_(loss.float(), 1 - ema_decay)
            if (it + 1) % 1000 == 0:
                loss_avg = loss_ema.item() / (1 - ema_decay ** (it + 1)) # ema bias correction
                print(f'{it+1}/{steps}  loss {loss_avg:.5f}  lr {sched.get_last_lr()[0]:.2e}')
    except KeyboardInterrupt:
        steps = it + 1
        print(f'\ninterrupted after {steps} steps')

    with torch.no_grad():
        for q, e in zip(params, ema):
            q.copy_(e / (1 - ema_decay ** steps)) # ema bias correction

def predict(model, xt, t, y, cfg):
    t = torch.full((len(xt),), t, device=xt.device)
    with torch.autocast(xt.device.type, torch.bfloat16):
        if cfg == 1.0 or model.num_classes == 0:
            return model(xt, t, y).float()
        xx, tt = torch.cat([xt, xt]), torch.cat([t, t])
        yy = torch.cat([y, torch.full_like(y, model.num_classes)]) # conditional and unconditional
        c, u = model(xx, tt, yy).float().chunk(2)
    return u + cfg * (c - u)

@torch.no_grad()
def make_sampling_gif(model, path, steps, cfg, end_time=0.9, size=10):
    model.eval()
    gif = []
    device = next(model.parameters()).device
    xt = torch.randn(size * size, *model_shape(model), device=device)
    y = torch.arange(size * size, device=device) % max(model.num_classes, 1) # class labels 0, 1, ..., 9 arranged
    dt = end_time / steps
    for i in range(steps):
        t = i * dt
        x1 = predict(model, xt, t, y, cfg)
        g = make_grid(uint8_from_unit(x1), nrow=size, padding=2).permute(1, 2, 0) # [H, W, 3]
        g = g[..., 0] if xt.shape[1] == 1 else g # grayscale
        gif.append(Image.fromarray(g.cpu().numpy()).quantize(16 if xt.shape[1] == 1 else 256))
        xt = xt + (x1 - xt) / (1 - t) * dt
    gif[0].save(path, save_all=True, append_images=gif[1:], loop=0, duration=max(1,1800//steps))
    print(f'wrote {path}')

def model_shape(model): # [C, H, W] of the images the model generates
    C, s, p = model.proj.in_channels, model.patch_stride, model.patch_size
    H = (model.g - 1) * s + p
    return C, H, H

def frechet_distance(m1, c1, m2, c2): # frechet distance between two gaussians
    e, v = torch.linalg.eigh(c1)
    r = v @ torch.diag(e.clamp(min=0).sqrt()) @ v.T # c1^(1/2)
    s = torch.linalg.eigvalsh(r @ c2 @ r).clamp(min=0).sqrt().sum() # tr((c1 c2)^(1/2))
    return (((m1 - m2) ** 2).sum() + c1.trace() + c2.trace() - 2 * s).item()

@torch.no_grad()
def sample(model, n, steps, cfg, end_time=0.9, batch=512):
    model.eval()
    out = []
    device = next(model.parameters()).device
    dt = end_time / steps
    for i in range(0, n, batch):
        B = min(batch, n - i)
        xt = torch.randn(B, *model_shape(model), device=device)
        y = torch.randint(0, max(model.num_classes, 1), (B,), device=device)
        for j in range(steps):
            t = j * dt
            x1 = predict(model, xt, t, y, cfg)
            xt = xt + (x1 - xt) / (1 - t) * dt
        out.append(uint8_from_unit(x1))
    return torch.cat(out)

def calculate_fid(model, train, test, n, steps, cfg, end_time=0.9, batch=512):
    from torchvision.models import inception_v3, Inception_V3_Weights
    device = next(model.parameters()).device
    inc = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False).to(device).eval()
    inc.fc = nn.Identity() # [B, 3, 299, 299] -> [B, 2048] pool features

    @torch.no_grad()
    def stats(x): # mean and covariance of the inception features
        f = []
        for i in range(0, len(x), batch):
            y = unit_from_uint8(x[i:i + batch].to(device))
            y = y.expand(-1, 3, -1, -1) # grayscale -> rgb, no-op for rgb
            y = F.interpolate(y, 299, mode='bilinear', align_corners=False) # Inception-v3's native resolution
            f.append(inc(y).double())
        f = torch.cat(f)
        return f.mean(0), torch.cov(f.T)

    train_stats = stats(train[:n])
    test_stats = stats(test[:n])
    samples_stats = stats(sample(model, n, steps, cfg, end_time=end_time, batch=batch))

    print(f'fid train vs test {frechet_distance(*train_stats, *test_stats):.2f}')
    print(f'fid model vs test {frechet_distance(*samples_stats, *test_stats):.2f}')
    print(f'fid model vs train {frechet_distance(*samples_stats, *train_stats):.2f}')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    # which dataset
    p.add_argument('--dataset', default='mnist', choices=DATASETS)
    # model parameters
    p.add_argument('--embedding-dim', type=int, default=96)
    p.add_argument('--depth', type=int, default=8)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--patch-size', type=int, default=4)
    p.add_argument('--patch-stride', type=int, default=4)
    # training parameters
    p.add_argument('--train-steps', type=int, default=64000)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--warmup', type=float, default=0.05)
    p.add_argument('--ema', type=float, default=0.999)
    p.add_argument('--class-dropout', type=float, default=0.1)
    # sampling parameters
    p.add_argument('--sampling-steps', type=int, default=15)
    p.add_argument('--end-time', type=float, default=0.9)
    p.add_argument('--cfg', type=float, default=1.0)
    # gif, fid, checkpoint, skip training
    p.add_argument('--gif', default=None)
    p.add_argument('--ckpt', default='model.pt')
    p.add_argument('--skip-train', action='store_true')
    p.add_argument('--fid', type=int, default=0)
    # seeds for reproducibility
    p.add_argument('--gif-seed', type=int, default=0)
    p.add_argument('--train-seed', type=int, default=0)
    p.add_argument('--fid-seed', type=int, default=0)
    args = p.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device {device}')

    if args.skip_train:
        ckpt = torch.load(args.ckpt, map_location=device)
        model_args = ckpt['model_args']
        dataset_name = ckpt['dataset_name']
    else:
        dataset_name = args.dataset
        d = DATASETS[dataset_name]
        model_args = dict(
            embedding_dim=args.embedding_dim,
            depth=args.depth,
            heads=args.heads,
            patch_size=args.patch_size,
            patch_stride=args.patch_stride,
            channels=d['channels'],
            img_size=d['img_size'],
            num_classes=d['num_classes'],
        )
    model = Model(**model_args).to(device)
    param_count = sum(q.numel() for q in model.parameters())
    print(f'{param_count} params')

    dataset = None
    if not args.skip_train or args.fid:
        dataset = load_data(dataset_name)
        print(f'{dataset_name} train {len(dataset["train_x"])} test {len(dataset["test_x"])}')
    
    if args.skip_train:
        ckpt['model'].setdefault('depth_emb', torch.zeros_like(model.depth_emb))
        model.load_state_dict(ckpt['model'])
    else:
        torch.manual_seed(args.train_seed)
        train(model, dataset["train_x"], dataset["train_y"], args.train_steps, args.batch_size, args.lr, args.warmup, args.ema, args.class_dropout)
        ckpt_data = {'model_args': model_args, 'dataset_name': dataset_name, 'model': model.state_dict()}
        torch.save(ckpt_data, args.ckpt)
        print(f'wrote {args.ckpt}')

    if args.gif:
        torch.manual_seed(args.gif_seed)
        make_sampling_gif(model, args.gif, args.sampling_steps, args.cfg, end_time=args.end_time)

    if args.fid:
        torch.manual_seed(args.fid_seed)
        calculate_fid(model, dataset["train_x"], dataset["test_x"], args.fid, args.sampling_steps, args.cfg, end_time=args.end_time)
