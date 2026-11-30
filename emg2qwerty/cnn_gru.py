from typing import Any, ClassVar, Sequence

import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import SpectrogramCNN, SpectrogramNorm


class CNNCTCModule(pl.LightningModule):
    """2D spectro-temporal CNN trained"""

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16

    def __init__(
        self,
        freq_bins: int,
        channels: Sequence[int],
        kernel_time: int,
        num_features: int,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,   
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.preGRU = nn.Sequential(
            SpectrogramNorm(channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS),
            SpectrogramCNN(
                in_channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS,
                freq_bins=freq_bins,
                channels=channels,
                kernel_time=kernel_time,
                out_features=num_features,
            ),
            nn.ReLU(),
        )

        self.postGRU = nn.Sequential(
            nn.Linear(num_features, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Criterion
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.postGRU(self.preGRU(inputs))

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)  # batch_size

        emissions = self.forward(inputs)

        # Shrink input lengths by an amount equivalent to the conv encoder's
        # temporal receptive field to compute output activation lengths for CTCLoss.
        # NOTE: This assumes the encoder doesn't perform any temporal downsampling
        # such as by striding.
        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,  # (T, N, num_classes)
            targets=targets.transpose(0, 1),  # (T, N) -> (N, T)
            input_lengths=emission_lengths,  # (N,)
            target_lengths=target_lengths,  # (N,)
        )

        # Decode emissions
        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        # Update metrics
        metrics = self.metrics[f"{phase}_metrics"]
        targets = targets.detach().cpu().numpy()
        target_lengths = target_lengths.detach().cpu().numpy()
        for i in range(N):
            # Unpad targets (T, N) for batch entry
            target = LabelData.from_labels(targets[: target_lengths[i], i])
            metrics.update(prediction=predictions[i], target=target)

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("test", *args, **kwargs)

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )


class CNNGRUCTCModule(CNNCTCModule):
    """2D spectro-temporal CNN trained with additional GRU layer prior to CTC"""

    def __init__(
        self,
        freq_bins: int,
        channels: Sequence[int],
        kernel_time: int,
        num_features: int,
        hidden_size: int,
        num_layers: int,
        gru_dropout: float,
        bidirectional: bool,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
        cnn_dropout: float = 0.0,
        head_dropout: float = 0.0,
        layer_norm: bool = False,
    ) -> None:
        super().__init__(
            freq_bins=freq_bins,
            channels=channels,
            kernel_time=kernel_time,
            num_features=num_features,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            decoder=decoder,
        )

        # nn.GRU's `dropout` only acts between stacked GRU layers, so add
        # dropout on the CNN features and before the output layer as well.
        self.cnn_dropout = nn.Dropout(cnn_dropout)
        
        # Keep the parent's preGRU (SpectrogramNorm -> CNN -> ReLU) and insert
        # a GRU before a new output layer sized for the GRU's output.
        # (T', N, hidden_size * num_directions)
        self.GRU = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bias=True,
            dropout=gru_dropout,
            bidirectional=bidirectional,
        )

        gru_out = hidden_size * (2 if bidirectional else 1)

        # Defaults (off) keep checkpoints trained without these layers loadable.
        self.gru_norm = nn.LayerNorm(gru_out) if layer_norm else nn.Identity()
        self.head_dropout = nn.Dropout(head_dropout)
        self.postGRU = nn.Sequential(
            nn.Linear(gru_out, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.cnn_dropout(self.preGRU(inputs))
        x, _ = self.GRU(x)  # drop the final hidden state
        x = self.head_dropout(self.gru_norm(x))
        return self.postGRU(x)