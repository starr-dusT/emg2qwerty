
from typing import Any, ClassVar

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.lightning import TDSConvCTCModule
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import SpectrogramNorm


class RNNCTCModule(TDSConvCTCModule):
    """RNN recognizer reusing the project's CTC train/eval steps."""

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        # Skip the parent constructor because it builds the TDS model. Keep the
        # inherited Lightning training, validation, testing, and optimizer code.
        pl.LightningModule.__init__(self)
        self.hparams.update({
            "in_features": in_features,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
            "decoder": decoder,
        })
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler

        # Two bands, each with 528 features (16 electrodes × 33 frequency bins).
        input_size = self.NUM_BANDS * in_features
        rnn_output_size = hidden_size * (2 if bidirectional else 1)
        self.preprocess = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            nn.Flatten(start_dim=2),
        )
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=False,
            bidirectional=bidirectional,
        )
        self.classifier = nn.Linear(rnn_output_size, charset().num_classes)
        self.log_softmax = nn.LogSoftmax(dim=-1)

        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)
        self.decoder = instantiate(decoder)
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self.preprocess(inputs)
        outputs, _ = self.rnn(inputs)
        return self.log_softmax(self.classifier(outputs))

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.optimizer_config,
            lr_scheduler_config=self.lr_scheduler_config,
        )
