"""Measure how much temporal information each stage of ViViT-CTC keeps.

CTC can only emit a sequence if the model's output changes over time, so this
measures how much each stage varies across the time steps of a clip, compared
with how much it varies between clips, including at every ViViT layer. It does
this for the pretrained weights and for a trained checkpoint, on the same clips.

    python scripts/diagnose_temporal.py
    python scripts/diagnose_temporal.py --checkpoint path/to/last_checkpoint.pth
    python scripts/diagnose_temporal.py --config test --split val
    python scripts/diagnose_temporal.py --config subset --csv path/to/subset.csv --split val
    python scripts/diagnose_temporal.py --config subset --csv path/to/subset.csv --layers 12
"""
import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F


def temporal_fraction(seq):
    """Share of the variance in (N, T, F) features that comes from time.

    Near 0 means each clip's output is almost constant over time, which leaves
    CTC nothing to align. The global mean is removed first, because transformer
    features share a large common direction that would otherwise dominate.
    """
    seq = seq - seq.mean(dim=(0, 1), keepdim=True)
    within = seq.var(dim=1, unbiased=False).mean()
    between = seq.mean(dim=1).var(dim=0, unbiased=False).mean()
    total = within + between
    return (within / total).item() if total > 0 else float('nan')


def adjacent_cosine(seq):
    """Mean cosine similarity between consecutive time steps, after centering."""
    seq = seq - seq.mean(dim=(0, 1), keepdim=True)
    return F.cosine_similarity(seq[:, :-1], seq[:, 1:], dim=-1).mean().item()


def forward_stages(model, videos, lengths):
    """Run the model's own feature path, returning each stage for measurement."""
    compressed = model.compressor(videos, lengths)                  # (B, 3, Tc, H, W)
    batch = compressed.size(0)
    patches = model.patch_features(compressed)                      # (B, Tt, S, D)
    pooled = patches.mean(dim=2)                                    # as the model pools
    # The same features averaged over only the patches that show something,
    # leaving out flat ones such as the bars of a padded frame
    mask = model.content_mask(compressed)                           # (B, S)
    # In full precision: summing many half-precision activations can overflow
    weights = mask.float()[:, None, :, None]
    content = (patches.float() * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1.0)
    head_input = model.feature_norm(pooled)
    log_probs = F.log_softmax(model.classifier(head_input).float(), dim=-1)

    # Pixels are downsampled spatially; the aim is to measure change over time,
    # which does not need full resolution
    small = F.adaptive_avg_pool3d(compressed.float(), (compressed.size(2), 20, 20))
    pixels = small.permute(0, 2, 1, 3, 4).reshape(batch, compressed.size(2), -1)
    return pixels, pooled, head_input, log_probs, content, mask.float().mean(dim=1)


def layer_profile(model, batches, device, use_amp, proj_dim=64):
    """Temporal share at every ViViT layer, pooled and per patch location.

    'pooled' averages the spatial patches, as the model does. 'local' keeps each
    patch location separate, so it shows whether motion survives in individual
    patches even when the average hides it. Features are randomly projected to
    a smaller width first, which preserves variance structure closely enough
    for this purpose and keeps memory small.
    """
    generator = torch.Generator().manual_seed(0)
    projection = None
    pooled_layers, local_layers = None, None

    with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
        for videos, lengths in batches:
            compressed = model.compressor(videos.to(device), lengths.to(device))
            outputs = model.vivit(model.scale_input(compressed).permute(0, 2, 1, 3, 4),
                                  output_hidden_states=True)
            states = outputs.hidden_states
            if pooled_layers is None:
                pooled_layers = [[] for _ in states]
                local_layers = [[] for _ in states]

            for index, hidden in enumerate(states):
                batch = hidden.size(0)
                patches = hidden[:, 1:].float().reshape(
                    batch, model.num_temporal, model.num_spatial, -1)
                if projection is None:
                    projection = torch.randn(patches.size(-1), proj_dim,
                                             generator=generator) / proj_dim ** 0.5
                    projection = projection.to(patches.device)
                pooled_layers[index].append(patches.mean(dim=2).cpu())
                # Outside autocast: deep layers carry large activations, and a
                # half-precision matmul overflows to inf
                with torch.amp.autocast('cuda', enabled=False):
                    local = (patches @ projection).permute(0, 2, 1, 3)
                local_layers[index].append(
                    local.reshape(batch * model.num_spatial, model.num_temporal, proj_dim).cpu())

    return [(temporal_fraction(torch.cat(pooled)), temporal_fraction(torch.cat(local)))
            for pooled, local in zip(pooled_layers, local_layers)]


def report_layers(label, profile):
    print(f"\n=== {label}: temporal share by ViViT layer ===")
    print(f"  {'layer':>12}  {'pooled':>7}  {'per location':>12}")
    for index, (pooled, local) in enumerate(profile):
        name = 'embeddings' if index == 0 else f'layer {index}'
        print(f"  {name:>12}  {pooled:7.3f}  {local:12.3f}")


def measure(model, batches, device, use_amp):
    pixels, pooled, head_input, log_probs, content, shown = [], [], [], [], [], []
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=use_amp):
        for videos, lengths in batches:
            p, q, h, r, c, m = forward_stages(model, videos.to(device), lengths.to(device))
            pixels.append(p.float().cpu())
            pooled.append(q.float().cpu())
            head_input.append(h.float().cpu())
            log_probs.append(r.float().cpu())
            content.append(c.float().cpu())
            shown.append(m.float().cpu())
    pixels, pooled = torch.cat(pixels), torch.cat(pooled)
    content, shown = torch.cat(content), torch.cat(shown)
    head_input, log_probs = torch.cat(head_input), torch.cat(log_probs)

    argmax = log_probs.argmax(dim=-1)
    probs = log_probs.exp()
    distinct = [len(set(row[row != 0].tolist())) for row in argmax]
    return {
        'pixel_time': temporal_fraction(pixels),
        'pixel_adj': adjacent_cosine(pixels),
        'pooled_time': temporal_fraction(pooled),
        'pooled_adj': adjacent_cosine(pooled),
        'content_time': temporal_fraction(content),
        'content_share': shown.mean().item(),
        'head_time': temporal_fraction(head_input),
        'logit_time': temporal_fraction(log_probs),
        'blank_argmax': (argmax == 0).float().mean().item(),
        'blank_prob': probs[..., 0].mean().item(),
        'top_token_prob': probs[..., 1:].max(dim=-1).values.mean().item(),
        'distinct_tokens': sum(distinct) / len(distinct),
        'steps': log_probs.size(1),
        'clips': log_probs.size(0),
    }


def report(label, m):
    print(f"\n=== {label} ({m['clips']} clips, {m['steps']} CTC steps) ===")
    print("  share of variance from change over time (0 = constant in time)")
    print(f"    compressor output (input to ViViT): {m['pixel_time']:.3f}")
    print(f"    pooled ViViT features:              {m['pooled_time']:.3f}")
    print(f"    pooled over non-empty patches only: {m['content_time']:.3f}  "
          f"({100 * m['content_share']:.0f}% of patches are non-empty)")
    print(f"    CTC head input (after its norm):    {m['head_time']:.3f}")
    print(f"    CTC log-probs:                      {m['logit_time']:.3f}")
    print("  cosine between consecutive steps (1 = no change)")
    print(f"    compressor output:                  {m['pixel_adj']:.3f}")
    print(f"    pooled ViViT features:              {m['pooled_adj']:.3f}")
    print("  CTC head output")
    print(f"    steps where blank is the argmax:    {100 * m['blank_argmax']:.1f}%")
    print(f"    mean blank probability:             {m['blank_prob']:.3f}")
    print(f"    mean top non-blank probability:     {m['top_token_prob']:.3f}")
    print(f"    distinct non-blank tokens per clip: {m['distinct_tokens']:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Locate temporal information loss")
    parser.add_argument('--config', choices=['overfit', 'test', 'prod', 'subset'],
                        default='overfit')
    parser.add_argument('--csv', default=None,
                        help="Dataset CSV (defaults to the config's csv_path). With "
                             "--config overfit, the overfit check run on this subset CSV")
    parser.add_argument('--split', choices=['train', 'val'], default='train')
    parser.add_argument('--checkpoint', default=None,
                        help="Trained checkpoint (defaults to last_checkpoint.pth "
                             "in the config's checkpoint directory)")
    parser.add_argument('--batches', type=int, default=8,
                        help="Batches of clips to measure")
    parser.add_argument('--layers', type=int, default=None,
                        help="Build the pretrained model with this many ViViT layers "
                             "instead of the config's vivit_feature_layer, to profile "
                             "layers the config cuts off. No checkpoint is loaded.")
    parser.add_argument('--input-scaling', default=None,
                        help="Pixel scaling for the pretrained model (defaults to the config's)")
    parser.add_argument('--frame-fit', choices=['stretch_smooth', 'stretch', 'pad'], default=None,
                        help="How frames are fitted to the square (defaults to the config's). "
                             "A frame cache built the other way is refused.")
    parser.add_argument('--temporal-reduction', choices=['pick', 'average'], default=None,
                        help="How frames are reduced before ViViT (defaults to the config's)")
    args = parser.parse_args()

    if args.config == 'overfit':
        from configs.overfit_vivit_ctc_config import config, use_subset_cache
        if args.csv:
            # The subset's frame cache, 224 pixels and its own checkpoints
            use_subset_cache(config, args.csv)
    elif args.config == 'test':
        from configs.test_vivit_ctc_config import config
    elif args.config == 'subset':
        from configs.subset_vivit_ctc_config import config
    else:
        from configs.vivit_ctc_config import config
    from src.training.vivit_trainer import ViViTTrainer
    from src.utils.text_utils import label_fingerprint_mismatch
    from src.utils.environment import checkpoint_environment_mismatch
    from src.utils.input_scaling import checkpoint_input_scaling

    config.auto_resume = False
    # Measured on the clips as recorded, including with --split train
    config.augment = False
    if args.csv:
        config.csv_path = args.csv
    if args.layers is not None:
        config.vivit_feature_layer = args.layers
    if args.input_scaling is not None:
        config.input_scaling = args.input_scaling
    if args.frame_fit is not None:
        config.frame_fit = args.frame_fit
    if args.temporal_reduction is not None:
        config.temporal_reduction = args.temporal_reduction
    # A checkpoint belongs to the config's own settings, so any of these
    # overrides means only the pretrained model is measured
    pretrained_only = any(value is not None for value in (
        args.layers, args.input_scaling, args.frame_fit, args.temporal_reduction))
    trainer = ViViTTrainer(config, log_filename='diagnose.log')
    model = getattr(trainer.model, 'module', trainer.model)
    model.eval()
    device = config.device
    use_amp = device.type == 'cuda'

    checkpoint_path = args.checkpoint or os.path.join(
        trainer.checkpoint_dir, 'last_checkpoint.pth')

    # The same clips are measured before and after loading the checkpoint
    loader = trainer.train_loader if args.split == 'train' else trainer.val_loader
    batches = []
    for index, batch in enumerate(loader):
        if index >= args.batches:
            break
        batches.append((batch['videos'], batch['video_lengths']))

    before = measure(model, batches, device, use_amp)
    label = (f"Pretrained ViViT (CTC head untrained), input scaling {model.input_scaling}, "
             f"frames {trainer.train_loader.dataset.frame_fit}, {model.temporal_reduction}")
    report(label, before)
    report_layers(label, layer_profile(model, batches, device, use_amp))

    if pretrained_only:
        print("\nSettings were overridden on the command line: showing the pretrained model only.")
    elif not os.path.exists(checkpoint_path):
        print(f"\nNo checkpoint at {checkpoint_path}; showing the pretrained model only.")
    else:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        # The temporal measurements do not depend on what each output id means,
        # so a checkpoint from another tokenizer is still worth measuring
        mismatch = label_fingerprint_mismatch(checkpoint, trainer.label_fingerprint,
                                             checkpoint_path)
        if mismatch:
            print(f"\nWarning: {mismatch} The feature measurements below are still "
                  f"valid; the token statistics are not.")
        mismatch = checkpoint_environment_mismatch(checkpoint, trainer.environment, checkpoint_path)
        if mismatch:
            print(f"\nWarning: {mismatch}")
        try:
            model.load_state_dict(checkpoint['model_state_dict'])
        except RuntimeError as exc:
            # e.g. a checkpoint with a different number of encoder layers
            print(f"\nSkipping {checkpoint_path}: it does not match this model's "
                  f"architecture ({str(exc).splitlines()[0]})")
        else:
            # Measured on frames scaled the way the checkpoint was trained on
            model.input_scaling = checkpoint_input_scaling(checkpoint)
            label = (f"Trained checkpoint, epoch {checkpoint.get('epoch', '?')}, "
                     f"input scaling {model.input_scaling}")
            after = measure(model, batches, device, use_amp)
            report(label, after)
            report_layers(label, layer_profile(model, batches, device, use_amp))

    print("\n=== Reading it ===")
    print("Compare the three 'change over time' numbers after training. Where the")
    print("value drops sharply from one stage to the next is where temporal")
    print("information is being lost:")
    print("  - low already at the compressor output: the input to ViViT barely")
    print("    changes over time (averaging, or clips that are mostly static)")
    print("  - high at the compressor, low after pooling: ViViT plus spatial")
    print("    mean-pooling is flattening time")
    print("  - high in the pooled features but blank dominating the head: the")
    print("    features vary, and the problem is the CTC head or its time budget")
    print()
    print("In the per-layer table:")
    print("  - 'per location' stays high while 'pooled' is low: motion survives in")
    print("    individual patches and averaging them hides it")
    print("  - both fall together with depth: the attention layers themselves erase")
    print("    time, and earlier layers carry more of it")


if __name__ == "__main__":
    main()
