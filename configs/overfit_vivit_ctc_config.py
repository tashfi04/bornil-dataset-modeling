import os
from configs.base_config import config as base_config

class OverfitViViTCTCConfig:
    """Overfit a small fixed subset to check the model can learn the task.

    A model that cannot memorise 200 clips will not learn from the full
    training set either. This is not a quality measurement: validation metrics
    are expected to get worse as the subset is memorised.
    """

    # Model architecture
    model_type = "vivit_ctc_overfit"
    vivit_model_name = "google/vivit-b-16x2-kinetics400"
    # Read features from this encoder layer and drop the later ones. The last
    # layers of the Kinetics checkpoint condense a clip into one summary and lose
    # the variation over time that CTC needs; scripts/diagnose_temporal.py
    # measures this per layer.
    vivit_feature_layer = 7

    # Model parameters
    # Everything trains from the first step. With a frozen backbone the trainer
    # unfreezes it once validation loss plateaus, then swaps to a scheduler that
    # halves the learning rate whenever validation loss stalls. Here validation
    # loss is meant to rise, so both would fire and starve the memorisation.
    freeze_backbone = False

    # Training
    # No accumulation, so every batch is an optimizer step: 100 per epoch
    # instead of 25. The rate is higher than a real run because fast
    # memorisation is the goal, but kept moderate since the whole pretrained
    # transformer is updating.
    learning_rate = 1e-4
    batch_size = 2
    gradient_accumulation_steps = 1  # 1 = no accumulation
    num_epochs = 50
    warmup_epochs = 5
    metrics_interval = 5

    # Decode the clips being memorised rather than the held-out ones, so each
    # metrics pass shows directly whether the model can reproduce them
    metrics_split = 'train'

    # Validation loss is supposed to get worse as the model memorises, so early
    # stopping would cut the run short at exactly the wrong moment.
    early_stopping_patience = 10 ** 6
    # Metrics are on train and every 5 epochs, which a decoded score cannot
    # select from. Nothing is selected here anyway: evaluate last_checkpoint.pth.
    selection_metric = 'val_loss'

    # Paths
    csv_path = "/kaggle/input/datasets/tashfi04/bornil-bdsl-video-dataset/video_data.csv"
    chunk_base_path = "/kaggle/input/datasets/tashfi04/bornil-bdsl-video-dataset"

    # Written outside the repo so re-cloning does not delete the checkpoints.
    # Kaggle still discards this when a session ends unless the version is saved.
    output_dir = "/kaggle/working/outputs"

    # The same 200 clips every epoch. Batch caps cannot be used for this: they
    # reshuffle, so the model would never see a sample twice.
    train_subset_size = 200
    val_subset_size = 40

    # Matches the test config, so the position-embedding interpolation path and
    # the CTC axis are the same ones a real run uses.
    frame_size = (160, 160)
    num_frames = 80
    compressed_frames = 64
    # How they are reduced: "pick" takes evenly spaced real frames, "average"
    # blends neighbouring frames with a trainable conv
    temporal_reduction = "pick"
    sampling_strategy = "uniform"
    sampling_segments = 6

    gradient_checkpointing = True

    tokenization_type = "bpe"  # or "character"

    valid_samples_path = os.path.join(base_config.repo_root, "data", "valid_samples_vivit.json")

class CombinedConfig:
    def __init__(self):
        # Copy all base config attributes
        for key in dir(base_config):
            if not key.startswith('_'):
                setattr(self, key, getattr(base_config, key))

        # Override with overfit-specific attributes
        overfit_config = OverfitViViTCTCConfig()
        for key in dir(overfit_config):
            if not key.startswith('_'):
                setattr(self, key, getattr(overfit_config, key))

        # Set overfit-specific output directory
        self.model_output_dir = os.path.join(self.output_dir, self.model_type)
        os.makedirs(self.model_output_dir, exist_ok=True)

def use_subset_cache(config, csv_path):
    """Run the check on the subset's clips, reading the subset's frame cache.

    Decoding video is the slow part of the check, and the subset's frames are
    already cached. A cache only serves a config with its own frame size, so
    the size and the frames read per clip come from the subset config. The
    200 training and 40 val clips are then drawn from the subset's splits.
    Outputs go to their own directory: a checkpoint from the 160-pixel check
    must never be resumed at 224 pixels.
    """
    from configs.subset_vivit_ctc_config import SubsetViViTCTCConfig as subset

    config.csv_path = csv_path
    config.cached_frames_path = subset.cached_frames_path
    config.frame_size = subset.frame_size
    config.num_frames = subset.num_frames
    config.model_type = OverfitViViTCTCConfig.model_type + "_subset"
    config.model_output_dir = os.path.join(config.output_dir, config.model_type)
    os.makedirs(config.model_output_dir, exist_ok=True)

# Global config instance
config = CombinedConfig()
