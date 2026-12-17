
import torch
import torch.nn as nn


# ================================================================
# 1D RESIDUAL BLOCK
# ================================================================

class ResidualBlock1D(nn.Module):
    """1D residual-blok langs CIR-tap-aksen."""

    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),

            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x):
        return torch.relu(x + self.block(x))


# ================================================================
# 1D RESNET
# ================================================================

class CIRPositionCorrectorResNet1D(nn.Module):
    """
    1D ResNet til 8 CIR-målinger.

    Input:
        [B, 8, taps, 8]

    De 8 første kanaler:
        4 RX * real/imag

    Den sidste dimension:
        8 CIR-målinger (H_real + 7 H_sim)

    Internt input til Conv1D:
        [B, 64, taps]
    """

    def __init__(
        self,
        in_channels=64,
        output_dim=3,
    ):
        super().__init__()

        self.in_channels = in_channels

        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                64,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )

        self.layer1 = nn.Sequential(
            ResidualBlock1D(64),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.layer2 = nn.Sequential(
            ResidualBlock1D(64),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

        self.layer3 = nn.Sequential(
            nn.Conv1d(
                64,
                128,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        self.regressor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):

        if x.ndim == 4:

            if x.shape[1] != 8 or x.shape[3] != 8:
                raise ValueError(
                    f"Expected [B, 8, taps, 8], got {tuple(x.shape)}"
                )

            batch_size = x.shape[0]
            taps = x.shape[2]

            # [B, 8, taps, 8]
            # ->
            # [B, 8, 8, taps]

            x = x.permute(0, 1, 3, 2).contiguous()

            # [B, 8, 8, taps]
            # ->
            # [B, 64, taps]

            x = x.reshape(batch_size, 64, taps)

        elif x.ndim == 3:

            if x.shape[1] != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} channels, "
                    f"got {x.shape[1]}"
                )

        else:
            raise ValueError(
                f"Expected 4D or 3D input, got {tuple(x.shape)}"
            )

        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = torch.flatten(x, 1)

        return self.regressor(x)




# ================================================================
# BACKWARD COMPATIBILITY
# ================================================================

CIRPositionCorrector1D = CIRPositionCorrectorResNet1D


# ================================================================
# MODEL TEST
# ================================================================

if __name__ == "__main__":

    dummy_input = torch.randn(4, 8, 300, 8)

    model_1d = CIRPositionCorrectorResNet1D()

    output_1d = model_1d(dummy_input)

    print("Input shape:", dummy_input.shape)
    print("1D output:", output_1d.shape)

    print(
        "1D parameters:",
        sum(p.numel() for p in model_1d.parameters())
    )


    print("Model tests completed.")
