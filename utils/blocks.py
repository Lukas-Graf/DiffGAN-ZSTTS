"""
Files for building the model
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

class FFTBlock(torch.nn.Module):
    """FFT Block"""

    def __init__(self, d_model, n_head, d_k, d_v, d_inner, kernel_size, dropout=0.1):
        super(FFTBlock, self).__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.pos_ffn = PositionwiseFeedForward(
            d_model, d_inner, kernel_size, dropout=dropout
        )

    def forward(self, enc_input, mask=None, slf_attn_mask=None):
        enc_output, enc_slf_attn = self.slf_attn(
            enc_input, enc_input, enc_input, mask=slf_attn_mask
        )
        enc_output = enc_output.masked_fill(mask.unsqueeze(-1), 0)

        enc_output = self.pos_ffn(enc_output)
        enc_output = enc_output.masked_fill(mask.unsqueeze(-1), 0)

        return enc_output, enc_slf_attn

class SERes2FFTBlock(nn.Module):
    """
    SE-Res2FFT Block (DiffGAN-ZSTTS, Fig. 5): MHSA and SE-Res2Net in parallel on the
    same input, both branches are summed + normed, then the Conv1D feed forward.
    """

    def __init__(self, d_model, n_head, d_k, d_v, d_inner, kernel_size,
                 scale=8, dilation=2, se_reduction=8, dropout=0.1):
        super().__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.se_res2net = SERes2NetBlock(d_model, scale, dilation, se_reduction)
        self.layer_norm = nn.LayerNorm(d_model)
        self.pos_ffn = PositionwiseFeedForward(
            d_model, d_inner, kernel_size, dropout=dropout
        )

    def forward(self, enc_input, mask=None, slf_attn_mask=None):
        # MHSA branch (Add&Norm is inside MultiHeadAttention)
        attn_output, enc_slf_attn = self.slf_attn(
            enc_input, enc_input, enc_input, mask=slf_attn_mask
        )
        # SE-Res2Net branch with residual connection
        res2_output = enc_input + self.se_res2net(enc_input, mask)

        enc_output = self.layer_norm(attn_output + res2_output)
        enc_output = enc_output.masked_fill(mask.unsqueeze(-1), 0)

        enc_output = self.pos_ffn(enc_output)
        enc_output = enc_output.masked_fill(mask.unsqueeze(-1), 0)

        return enc_output, enc_slf_attn

class SERes2NetBlock(nn.Module):
    """ Conv1D+ReLU+BN -> Res2 dilated Conv1D+ReLU+BN -> Conv1D+ReLU+BN -> SE-Block """

    def __init__(self, channels, scale=8, dilation=2, se_reduction=8):
        super().__init__()
        assert channels % scale == 0, "channels have to be divisible by scale"
        self.scale = scale
        width = channels // scale
        self.conv_in = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.ReLU(), nn.BatchNorm1d(channels))
        # scale - 1 convs, the first sub-feature is passed through (Res2Net)
        self.res2_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation),
                nn.ReLU(),
                nn.BatchNorm1d(width),
            )
            for _ in range(scale - 1)
        ])
        self.conv_out = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.ReLU(), nn.BatchNorm1d(channels))
        self.se_block = SEBlock(channels, se_reduction)

    def forward(self, x, mask=None):
        """ x: [B, T, C], mask: [B, T] (True = padding) """
        out = self.conv_in(x.transpose(1, 2))
        chunks = torch.chunk(out, self.scale, dim=1)
        outputs = [chunks[0]]
        y = None
        for chunk, conv in zip(chunks[1:], self.res2_convs):
            y = conv(chunk if y is None else chunk + y)
            outputs.append(y)
        out = self.conv_out(torch.cat(outputs, dim=1)).transpose(1, 2)
        return self.se_block(out, mask)

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block (DiffGAN-ZSTTS, Fig. 6):
    global pooling -> Conv1d(k=1) H->H/r -> ReLU -> Conv1d(k=1) H/r->H -> Sigmoid -> scale
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        self.excitation = nn.Sequential(
            nn.Conv1d(channels, channels // reduction, 1),
            nn.ReLU(),
            nn.Conv1d(channels // reduction, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, mask=None):
        """ x: [B, T, C], mask: [B, T] (True = padding) -> masked mean over T """
        if mask is None:
            pooled = x.mean(dim=1, keepdim=True)
        else:
            valid = (~mask).unsqueeze(-1).float()
            pooled = (x * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp(min=1)
        weights = self.excitation(pooled.transpose(1, 2)).transpose(1, 2)  # [B, 1, C]
        return x * weights

class MultiHeadAttention(nn.Module):
    """ Multi-Head Attention module """

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k)
        self.w_ks = nn.Linear(d_model, n_head * d_k)
        self.w_vs = nn.Linear(d_model, n_head * d_v)

        self.attention = ScaledDotProductAttention(temperature=np.power(d_k, 0.5))
        self.layer_norm = nn.LayerNorm(d_model)

        self.fc = nn.Linear(n_head * d_v, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):

        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head

        sz_b, len_q, _ = q.size()
        sz_b, len_k, _ = k.size()
        sz_b, len_v, _ = v.size()

        residual = q

        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)
        q = q.permute(2, 0, 1, 3).contiguous().view(-1, len_q, d_k)  # (n*b) x lq x dk
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, len_k, d_k)  # (n*b) x lk x dk
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, len_v, d_v)  # (n*b) x lv x dv

        mask = mask.repeat(n_head, 1, 1)  # (n*b) x .. x ..
        output, attn = self.attention(q, k, v, mask=mask)

        output = output.view(n_head, sz_b, len_q, d_v)
        output = (
            output.permute(1, 2, 0, 3).contiguous().view(sz_b, len_q, -1)
        )  # b x lq x (n*dv)

        output = self.dropout(self.fc(output))
        output = self.layer_norm(output + residual)

        return output, attn

class PositionwiseFeedForward(nn.Module):
    """ A two-feed-forward-layer module """

    def __init__(self, d_in, d_hid, kernel_size, dropout=0.1):
        super().__init__()

        # Use Conv1D
        # position-wise
        self.w_1 = nn.Conv1d(
            d_in,
            d_hid,
            kernel_size=kernel_size[0],
            padding=(kernel_size[0] - 1) // 2,
        )
        # position-wise
        self.w_2 = nn.Conv1d(
            d_hid,
            d_in,
            kernel_size=kernel_size[1],
            padding=(kernel_size[1] - 1) // 2,
        )

        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        output = x.transpose(1, 2)
        output = self.w_2(F.relu(self.w_1(output)))
        output = output.transpose(1, 2)
        output = self.dropout(output)
        output = self.layer_norm(output + residual)

        return output

class ScaledDotProductAttention(nn.Module):
    """ Scaled Dot-Product Attention used by the FFTBlocks (FastSpeech2) """

    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, mask=None):
        attn = torch.bmm(q, k.transpose(1, 2)) / self.temperature
        if mask is not None:
            attn = attn.masked_fill(mask, -np.inf)
        attn = self.softmax(attn)
        output = torch.bmm(attn, v)
        return output, attn

class RefScaledDotProductAttention(nn.Module):
    # https://github.com/jadore801120/attention-is-all-you-need-pytorch/blob/master/transformer/Modules.py
    """
    Multi-head Scaled Dot-Product Attention for the reference attention of the
    Multi-Head Speaker Encoder (MHSE). Query and key are projected to ref_attention_dim,
    query, key and value are split into n_head sub-spaces, the heads are concatenated.
    n_head = 1 is the original CDFSE reference attention.
    """

    def __init__(self, query_dim, key_dim, ref_attention_dim, ref_attention_dropout, n_head=4):
        super().__init__()
        assert ref_attention_dim % n_head == 0, "attention_dim has to be divisible by n_head"
        self.dropout = nn.Dropout(ref_attention_dropout) \
            if ref_attention_dropout > 0 else None

        self.n_head = n_head
        self.d_head = ref_attention_dim // n_head

        self.linears = nn.ModuleList([
            LinearNorm(in_dim, ref_attention_dim, bias=False, w_init_gain='tanh') \
            for in_dim in (query_dim, key_dim)
        ])

        self.score_mask_value = -1e9

    def split_heads(self, x):
        """ [B, T, H] -> [B, n_head, T, H / n_head] """
        return x.view(x.size(0), x.size(1), self.n_head, -1).transpose(1, 2)

    def forward(self, q, k, v, mask=None):
        q, k = [self.split_heads(linear(vector)) for linear, vector in zip(self.linears, (q, k))]
        v = self.split_heads(v)
        alignment = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [N, heads, seq_len, ref_len]

        if mask is not None:
            alignment = alignment.masked_fill(mask.unsqueeze(1) == 0, self.score_mask_value)

        attention_weights = F.softmax(alignment, dim=-1)
        attention_weights = self.dropout(attention_weights) \
            if self.dropout is not None else attention_weights

        attention_context = torch.matmul(attention_weights, v)  # [N, heads, seq_len, v_dim / heads]
        attention_context = attention_context.transpose(1, 2).reshape(v.size(0), -1, self.n_head * v.size(-1))

        return attention_context, attention_weights

class LinearNorm(torch.nn.Module):
    def __init__(self, in_dim, out_dim, bias=True, w_init_gain='linear'):
        super(LinearNorm, self).__init__()
        self.linear_layer = torch.nn.Linear(in_dim, out_dim, bias=bias)

        torch.nn.init.xavier_uniform_(
            self.linear_layer.weight,
            gain=torch.nn.init.calculate_gain(w_init_gain))

    def forward(self, x):
        return self.linear_layer(x)

def get_sinusoid_encoding_table(n_position, d_hid, padding_idx=None):
    """ Sinusoid position encoding table """

    def cal_angle(position, hid_idx):
        return position / np.power(10000, 2 * (hid_idx // 2) / d_hid)

    def get_posi_angle_vec(position):
        return [cal_angle(position, hid_j) for hid_j in range(d_hid)]

    sinusoid_table = np.array(
        [get_posi_angle_vec(pos_i) for pos_i in range(n_position)]
    )

    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])  # dim 2i
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])  # dim 2i+1

    if padding_idx is not None:
        # zero vector for padding dimension
        sinusoid_table[padding_idx] = 0.0

    return torch.FloatTensor(sinusoid_table)

class GradientReversalFunction(torch.autograd.Function):
    """
    Gradient Reversal Layer from:
    Unsupervised Domain Adaptation by Backpropagation (Ganin & Lempitsky, 2015)
    Forward pass is the identity function.
    In the backward pass,
    the upstream gradients are multiplied by -lambda (i.e. gradient is reversed)
    """

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grads):
        lambda_ = ctx.lambda_
        lambda_ = grads.new_tensor(lambda_)
        dx = -lambda_ * grads
        return dx, None

class GradientReversal(torch.nn.Module):
    """
    Gradient Reversal Layer
    Code from:
    https://github.com/jvanvugt/pytorch-domain-adaptation/blob/master/utils.py
    """
    def __init__(self, lambda_=1):
        super(GradientReversal, self).__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)

class ConvNorm(nn.Module):
    """ 1D Convolution """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=1,
        stride=1,
        padding=None,
        dilation=1,
        bias=True,
        w_init_gain="linear",
    ):
        super(ConvNorm, self).__init__()

        if padding is None:
            assert kernel_size % 2 == 1
            padding = int(dilation * (kernel_size - 1) / 2)

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )
        nn.init.kaiming_normal_(self.conv.weight)

    def forward(self, signal):
        conv_signal = self.conv(signal)

        return conv_signal

class Mish(nn.Module):
    def forward(self, x):
        return x * torch.tanh(F.softplus(x))

class DiffusionEmbedding(nn.Module):
    """ Diffusion Step Embedding """

    def __init__(self, d_denoiser):
        super(DiffusionEmbedding, self).__init__()
        self.dim = d_denoiser

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb
