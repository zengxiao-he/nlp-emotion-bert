from dataclasses import dataclass

@dataclass
class TrainConfig:
    model_name: str = "bert-base-uncased"
    lr: float = 2e-5
    batch_size: int = 16
    epochs: int = 3
    max_len: int = 128
    out_dir: str = "results"
