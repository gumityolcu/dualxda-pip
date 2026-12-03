from .base import KernelSurrogate
import torch

class Featdot(KernelSurrogate):
    """Feature dot-product based attribution and shared XDA visualization."""

    def __init__(self, model, dataset, classifier_layer, device, features_dir=None):
        # Unit coefficients are always created in memory; only features are cached.
        super().__init__(model, dataset, classifier_layer, device,
                         cache_dir=None, features_dir=features_dir)

    def train(self):
        """Use the feature dot product with unit coefficients for every class."""
        num_classes = max(2, int(self.labels.max().item()) + 1)
        layer = dict(self.model.named_modules())[self.classifier]
        num_classes = max(num_classes, getattr(layer, "out_features", num_classes))
        self.coefficients = torch.ones(len(self.samples), num_classes, device=self.device)
        self._active_indices = torch.ones(len(self.samples), dtype=torch.bool, device=self.device)
        self.train_time = torch.tensor(0.0, device=self.device)

    @property
    def name(self):
        return "FeatDot"
