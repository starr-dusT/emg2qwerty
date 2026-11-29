from typing import Any, ClassVar, Sequence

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
from emg2qwerty.modules import MultiBandRotationInvariantMLP, SpectrogramNorm


class LSTMCTCModule(TDSConvCTCModule):
    """LSTM recognizer reusing the project's CTC train/eval steps."""

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        hidden_size: int,
        num_layers: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        dropout: float,
        bidirectional: bool = True,
    ) -> None:
        # Skip the parent constructor because it builds the TDS model. Keep the
        # inherited Lightning training, validation, testing, and optimizer code.
        pl.LightningModule.__init__(self)
        self.hparams.update({
            "in_features": in_features,
            "mlp_features": mlp_features,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler,
            "decoder": decoder,
            "dropout": dropout,
            "bidirectional": bidirectional,
        })
        self.optimizer_config = optimizer
        self.lr_scheduler_config = lr_scheduler

        num_features = self.NUM_BANDS * mlp_features[-1]
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.preprocess = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            MultiBandRotationInvariantMLP(
                in_features=in_features,
                mlp_features=mlp_features,
                num_bands=self.NUM_BANDS,
            ),
            nn.Flatten(start_dim=2),
        )
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bias=True,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        self.classifier = nn.Linear(lstm_output_size, charset().num_classes)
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
        outputs, _ = self.lstm(inputs)
        return self.log_softmax(self.classifier(outputs))

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.optimizer_config,
            lr_scheduler_config=self.lr_scheduler_config,
        )