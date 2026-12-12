"""Fine-tuning seed study for frozen BRAQ configurations, uniform references (incl. 3/5-bit) and HAWQ-style dense baselines.

Re-uses the project's own modules so that the QAT protocol is identical to the frozen runs:
    braq.data / braq.train / braq.metrics      (source/braq_edge_final)
    braq_v2_operators                          (build_compressed_model, balanced_svd, original_layers)
    baseline_models, baseline_quantization     (build_model, prepare_uniform_quantization, observers)
Protocol (from the verified full-QAT run): calibration = 20 batches of 256 (fixed, seed 0); QAT = 3 epochs, SGD (momentum 0.9, Nesterov),
lr 0.005, weight decay 0, cosine schedule, gradient-norm clip 5.0, batch 256, drop_last. ONLY the data-order/augmentation seed varies.

NOTE: written against the interfaces read from the recovered notebooks; run `--selftest` first (CPU, no data), then `--smoke`.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np


def add_paths(dirs):
    for d in dirs:
        d = str(Path(d).expanduser())
        if d not in sys.path:
            sys.path.insert(0, d)


class Context:  # plain container
    pass


def _import_pipeline():
    import torch
    from braq.data import get_datasets, loader
    from braq.train import seed_all, qat_finetune
    from braq.metrics import collect_logits
    import braq_v2_operators as ops
    import baseline_quantization as bq
    from baseline_models import build_model
    return torch, get_datasets, loader, seed_all, qat_finetune, collect_logits, ops, bq, build_model


def load_context(args):
    torch, get_datasets, loader, seed_all, qat_finetune, collect_logits, ops, bq, build_model = _import_pipeline()
    ctx = Context(); ctx.torch, ctx.loader, ctx.seed_all, ctx.qat_finetune, ctx.collect_logits, ctx.ops, ctx.bq = torch, loader, seed_all, qat_finetune, collect_logits, ops, bq
    ctx.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ctx.workers = args.workers; ctx.arch = args.arch
    seed_all(0)
    train_ds, minival_ds, test_ds, nc, size = get_datasets(name=args.dataset, root=args.data_root, input_size=args.input_size,
                                                           minival_per_class=args.minival_per_class, seed=0)   # split seed fixed at 0 (frozen split)
    if args.split_json:
        split = json.load(open(args.split_json))
        assert [int(i) for i in train_ds.indices] == split['train_indices'], 'training split differs from the frozen split'
    ctx.train_ds, ctx.test_ds, ctx.nc = train_ds, test_ds, nc
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert saved['architecture'] == args.arch
    base = build_model(args.arch); base.load_state_dict(saved['model'], strict=True)
    ctx.base = base.to(ctx.device).float().eval()
    seed_all(0)                                                       # fixed calibration batches (not part of the seed study)
    if args.calib_pt:
        ctx.calib = [x.to(ctx.device) for x in torch.load(args.calib_pt)]
    else:
        tl = loader(train_ds, 256, True, workers=args.workers, drop_last=True)
        ctx.calib = [x.to(ctx.device) for i, (x, _) in zip(range(20), tl)]
    ctx.svd_cache = None
    return ctx


def selftest_context():
    """CPU context with random data and a random-init ShuffleNetV2: exercises build -> calibrate -> QAT -> evaluate without any dataset."""
    torch, _, loader, seed_all, qat_finetune, collect_logits, ops, bq, build_model = _import_pipeline()
    from torch.utils.data import TensorDataset
    ctx = Context(); ctx.torch, ctx.loader, ctx.seed_all, ctx.qat_finetune, ctx.collect_logits, ctx.ops, ctx.bq = torch, loader, seed_all, qat_finetune, collect_logits, ops, bq
    ctx.device = torch.device('cpu'); ctx.workers = 0; ctx.arch = 'shufflenet_v2_x0_5'; ctx.nc = 100
    g = torch.Generator().manual_seed(0)
    ctx.train_ds = TensorDataset(torch.randn(512, 3, 32, 32, generator=g), torch.randint(0, 100, (512,), generator=g))
    ctx.test_ds = TensorDataset(torch.randn(256, 3, 32, 32, generator=g), torch.randint(0, 100, (256,), generator=g))
    ctx.base = build_model(ctx.arch).float().eval()
    ctx.calib = [torch.randn(64, 3, 32, 32, generator=g) for _ in range(2)]; ctx.svd_cache = None
    return ctx


def uniform_model(ctx, bits):
    bq = ctx.bq
    allowed = tuple(sorted(set(getattr(bq, 'SUPPORTED_BITS', ())) | {2, 3, 4, 5, 6, 8}, reverse=True))
    bq.SUPPORTED_BITS = allowed                                       # enable 3- and 5-bit weights (symmetric per-channel, same quantizer)
    if hasattr(ctx.ops, 'SUPPORTED_BITS'):
        ctx.ops.SUPPORTED_BITS = allowed
    return bq.prepare_uniform_quantization(ctx.base, bits, 8).to(ctx.device).float().eval()


def config_model(ctx, cfg):
    return ctx.ops.build_compressed_model(ctx.base, cfg, ctx.svd_cache).to(ctx.device).float().eval()


def calibrate_and_finetune(ctx, q, seed, epochs=3, lr=0.005, max_steps=None):
    torch, bq = ctx.torch, ctx.bq
    bq.reset_calibration(q); bq.set_quant_mode(q, 'observe')
    with torch.inference_mode():
        for x in ctx.calib:
            q(x)
    bq.freeze_calibration(q); bq.set_quant_mode(q, 'quant'); q.eval()
    tl = ctx.loader(ctx.train_ds, 256 if len(ctx.train_ds) >= 256 else 64, True, workers=ctx.workers, drop_last=True)
    ctx.seed_all(seed)                                                # fine-tuning seed: data order and augmentation
    hist = ctx.qat_finetune(q, tl, None, ctx.device, epochs=epochs, lr=lr, wd=0.0, opt='sgd', log=print,
                            max_steps_per_epoch=max_steps, log_every=50)
    bq.set_quant_mode(q, 'quant'); q.eval()
    return hist


def evaluate_correct(ctx, q, max_batches=None):
    import torch.nn.functional as F
    tl = ctx.loader(ctx.test_ds, 256 if len(ctx.test_ds) >= 256 else 64, False, workers=ctx.workers, drop_last=False)
    logits, labels = ctx.collect_logits(q, tl, ctx.device, max_batches=max_batches)
    correct = (logits.argmax(1) == labels).numpy()
    return dict(top1=100.0 * float(correct.mean()), loss=float(F.cross_entropy(logits, labels).item()), n=int(len(labels))), correct


def run_jobs(ctx, jobs, seeds, out_dir, epochs=3, lr=0.005, max_steps=None, test_limit=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        for seed in seeds:
            tag = f"{job['id']}__seed{seed}"
            if (out / f'{tag}.json').exists():
                print('skip', tag); continue
            t0 = time.time(); ctx.seed_all(0)
            q = uniform_model(ctx, job['bits']) if job['kind'] == 'uniform' else config_model(ctx, job['configuration'])
            hist = calibrate_and_finetune(ctx, q, seed, epochs, lr, max_steps)
            res, correct = evaluate_correct(ctx, q, max_batches=test_limit)
            res.update(job_id=job['id'], seed=seed, kind=job['kind'], seconds=time.time() - t0, epochs=epochs, lr=lr,
                       configuration_sha256=job.get('configuration_sha256'), train_history=hist)
            np.save(out / f'{tag}.npy', correct.astype(np.uint8)); json.dump(res, open(out / f'{tag}.json', 'w'), indent=1)
            print(f"[{tag}] top1={res['top1']:.2f}  ({res['seconds']:.0f}s)")
            del q


def jobs_from_registry(registry_path, selections):
    reg = json.load(open(registry_path)); jobs = []
    for sel in selections:                                            # "METHOD:BUDGET", e.g. A_ptq_additive:256
        method, budget = sel.rsplit(':', 1)
        item = next(r for r in reg['method_budget_selections'] if r['method'] == method and int(r['budget_KiB']) == int(budget))
        h = item['configuration_sha256']
        jobs.append(dict(id=f'{method}_{int(budget)}', kind='config', configuration=reg['optimized_checkpoints'][h]['configuration'], configuration_sha256=h))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--module-dirs', nargs='*', default=[], help='directories containing braq/, braq_v2_operators.py, baseline_*.py')
    ap.add_argument('--selftest', action='store_true', help='CPU self-test with random data (no dataset or checkpoint needed)')
    ap.add_argument('--smoke', action='store_true', help='tiny real run: 1 epoch, 5 steps, 512 test images, first job, 2 seeds')
    ap.add_argument('--dataset', default='cifar100'); ap.add_argument('--data-root'); ap.add_argument('--input-size', type=int, default=32)
    ap.add_argument('--minival-per-class', type=int, default=50); ap.add_argument('--arch', default='shufflenet_v2_x0_5')
    ap.add_argument('--checkpoint'); ap.add_argument('--split-json'); ap.add_argument('--calib-pt'); ap.add_argument('--registry')
    ap.add_argument('--select', nargs='*', default=[]); ap.add_argument('--uniform', nargs='*', type=int, default=[])
    ap.add_argument('--hawq-json', help='JSON list of {id, configuration} produced by hawq_baseline step')
    ap.add_argument('--seeds', nargs='*', type=int, default=[0, 1, 2, 3, 4]); ap.add_argument('--out', default='seed_study')
    ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--lr', type=float, default=0.005); ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args(argv); add_paths(a.module_dirs)
    if a.selftest:
        ctx = selftest_context(); import random
        cfg = {n: dict(form='dense', rank=0, weight_bits=random.choice([2, 4, 6, 8]), activation_bits=8) for n in ctx.ops.original_layers(ctx.base)}
        jobs = [dict(id='selftest_cfg', kind='config', configuration=cfg), dict(id='selftest_W3', kind='uniform', bits=3)]
        run_jobs(ctx, jobs, [0, 1], a.out, epochs=1, max_steps=2); print('SELFTEST OK'); return
    ctx = load_context(a); jobs = []
    if a.registry and a.select: jobs += jobs_from_registry(a.registry, a.select)
    jobs += [dict(id=f'uniform_W{b}A8', kind='uniform', bits=b) for b in a.uniform]
    if a.hawq_json: jobs += [dict(id=j['id'], kind='config', configuration=j['configuration']) for j in json.load(open(a.hawq_json))]
    if a.smoke:
        run_jobs(ctx, jobs[:1], a.seeds[:2], a.out + '_smoke', epochs=1, max_steps=5, test_limit=2); print('SMOKE OK'); return
    run_jobs(ctx, jobs, a.seeds, a.out, epochs=a.epochs, lr=a.lr)


if __name__ == '__main__':
    main()
