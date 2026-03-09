from dataclasses import dataclass, field
import torch


@dataclass
class ModelConfig:
    window_size: int = 30
    hidden_dim: int = 64
    latent_dim: int = 20
    num_layers: int = 2
    dropout: float = 0.1
    n_heads: int = 4
    n_estimators: int = 200


@dataclass
class TrainingConfig:
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-3
    train_split: float = 0.8
    patience: int = 5
    device: str = "auto"

    def get_device(self) -> torch.device:
        if self.device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(self.device)


@dataclass
class AppConfig:
    model_config: ModelConfig = field(default_factory=ModelConfig)
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    ensemble_method: str = "weighted_average"
    threshold_percentile: float = 95.0
