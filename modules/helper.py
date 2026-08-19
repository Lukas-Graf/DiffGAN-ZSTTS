"""
Hold helper classes and functions that make code easier to read
or saves continuous operations

File is written in PyLint
@author: Lukas Graf
"""
from torch import nn


class Conv1dAutoTranspose(nn.Module):
    """
    TBD
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size,
        stride = 1,
        padding = 0,
        dilation = 1,
        groups: int =1,
        bias: bool =True,
        padding_mode: str ="zeros"
    ):
        """
        Reimplementation Conv1d so transpose is done automatically
        """
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode
        )

    def forward(self, x):
        """
        TBD
        """
        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)
        return x


class SEBlock(nn.Module):
    """
    TBD
    """
    def __init__(self, hidden_dim, reduction=16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)

        self.excitation = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // reduction, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(hidden_dim // reduction, hidden_dim, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        """
        TBD
        """
        # x is [B, Se, Features]
        x_conv = x.transpose(1, 2)
        pooled = self.squeeze(x_conv)
        weights = self.excitation(pooled)
        output = x_conv * weights
        return output.transpose(1, 2)
