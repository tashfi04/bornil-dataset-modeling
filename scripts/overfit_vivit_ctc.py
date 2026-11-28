"""Train the ViViT-CTC model on a small fixed subset, as a capability check.

Run scripts/train_bpe_tokenizer.py first; this script expects the tokenizer at
config.bpe_tokenizer_path to already exist.

    python scripts/overfit_vivit_ctc.py
    python scripts/overfit_vivit_ctc.py --csv path/to/subset.csv
    python scripts/overfit_vivit_ctc.py --csv path/to/subset.csv --no-cache

Without --csv the clips come from the full dataset and are decoded at 160
pixels. With --csv they come from that subset CSV and are read from the
subset's frame cache at 224 pixels, as built by
scripts/preprocess_cache_frames.py --config subset; outputs then go to
vivit_ctc_overfit_subset.
"""
import os
import sys
import argparse

os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(repo_root)

from configs.overfit_vivit_ctc_config import config, use_subset_cache
from src.training.vivit_trainer import ViViTTrainer
from src.data_loader import check_dataset_health
from src.utils.run_info import print_run_summary


def main():
    parser = argparse.ArgumentParser(description="ViViT-CTC overfit check")
    parser.add_argument('--csv', default=None,
                        help="Subset CSV: run on its clips, read from the subset's "
                             "frame cache at its frame size")
    parser.add_argument('--no-cache', action='store_true',
                        help="With --csv, decode the videos instead of reading the cache")
    parser.add_argument('--augment', choices=['true', 'false'], default=None,
                        help="Augment training clips, overriding the config's setting")
    args = parser.parse_args()
    if args.no_cache and not args.csv:
        parser.error("--no-cache only applies with --csv; without it nothing is cached")

    if args.csv:
        use_subset_cache(config, args.csv)
    if args.no_cache:
        config.cached_frames_path = None
    if args.augment:
        config.augment = args.augment == 'true'

    print_run_summary(config, "ViViT-CTC Overfit Check")

    if not check_dataset_health(config):
        print("Dataset health check failed! Fix paths before training.")
        exit(1)
    print("Dataset health check passed!")

    trainer = ViViTTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
