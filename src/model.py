import torch
from torch import nn

INPUT_FEATURES = 122


class IDSNet(nn.Module):
    """Small MLP for binary intrusion detection (normal vs attack).

    122 inputs -> 64 -> 32 -> 1 output.
    The output is a raw score (a "logit"). Positive means attack,
    negative means normal. We turn it into a probability later.
    """

    def __init__(self, input_features: int = INPUT_FEATURES):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(1)


if __name__ == "__main__":
    # Quick sanity check: build the model and push fake data through it.
    model = IDSNet()
    total = sum(p.numel() for p in model.parameters())
    print(model)
    print(f"\nTotal trainable weights: {total:,}")

    fake_batch = torch.randn(8, INPUT_FEATURES)  # 8 fake network records
    out = model(fake_batch)
    print("Output shape:", tuple(out.shape))