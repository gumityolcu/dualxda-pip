# Copyright (c) 2024, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & the authors: Galip Ümit Yolcu, Moritz Weckbecker, Thomas Wiegand, Wojciech Samek, Sebastian Lapuschkin.
# Licensed under CC-BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)
import time

import torch

from .base import KernelSurrogate


class DualDA(KernelSurrogate):
    """Feature attribution weighted by multiclass SVM dual coefficients."""

    def __init__(self, model, dataset, classifier_layer, device, cache_dir=None,
                 C=1.0, max_iter=1000000, features_dir=None):
        self.C = C
        self.max_iter = max_iter
        super().__init__(model, dataset, classifier_layer, device, cache_dir, features_dir)

    def train(self):
        from sklearn_dual.svm import LinearSVC

        tstart = time.time()
        model = LinearSVC(
            multi_class="crammer_singer",
            max_iter=self.max_iter,
            C=self.C,
            fit_intercept=True,
        )
        print("Training via sklearn.LinearSVC(multi_class='crammer_singer')")
        model.fit(self.samples.cpu(), self.labels.cpu())
        print("SVM training finished")

        coefficients = torch.tensor(
            model.alpha_.T, dtype=torch.float, device=self.device
        )
        self.learned_weights = torch.tensor(
            model.coef_, dtype=torch.float, device=self.device
        )

        self._active_indices = ~(
            torch.all(
                torch.isclose(
                    coefficients,
                    torch.tensor(0.0, device=self.device),
                ),
                dim=-1,
            )
        )
        self.coefficients = coefficients[self._active_indices]

        self.train_time = torch.tensor(time.time() - tstart, device=self.device)

    @property
    def name(self):
        return f"DualDA_C={str(self.C)}"
