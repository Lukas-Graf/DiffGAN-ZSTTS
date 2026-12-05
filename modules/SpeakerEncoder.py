"""
Implementation of the Multi head speaker encoder class (MHSE)
The class uses CDFSE from an Interspeech paper from 2022
"""
import torch
from torch import nn
import torch.nn.functional as F

from preprocessing.text.symbols import n_symbols
from utils.tools import get_mask_from_lengths, get_nr_speakers
from utils.blocks import (
    get_sinusoid_encoding_table,
    FFTBlock,
    RefScaledDotProductAttention,
    SEBlock,
    GradientReversal
)


class SpeakerEncoder(nn.Module):
    """
    TBD
    """
    def __init__(self, model_config, preprocess_config):
        super().__init__()

        # Frame-level Encoder for Reference Mel
        self.frame_encoder = NormalEncoder(
            conv_channels=model_config["frame_encoder"]["conv_filters"],
            kernel_size=model_config["frame_encoder"]["kernel_size"],
            stride=model_config["frame_encoder"]["stride"],
            padding=model_config["frame_encoder"]["padding"],
            dropout=model_config["frame_encoder"]["dropout"],
            out_dim=model_config["frame_encoder"]["out_dim"],
        )
        self.content_encoder = MelEncoder(model_config)

        self.phoneme_classifier = AdversarialClassifier(
            in_dim=model_config["frame_encoder"]["out_dim"],
            out_dim=n_symbols(preprocess_config["preprocessing"]["text"]["language"]),
            hidden_dims=model_config["classifier"]["cls_hidden"]
        )

        self.ds_content_encoder = DownsampleEncoder(
            in_dim=model_config["frame_encoder"]["out_dim"],
            conv_channels=model_config["downsample_encoder"]["conv_filters"],
            kernel_size=model_config["downsample_encoder"]["kernel_size"],
            stride=model_config["downsample_encoder"]["stride"],
            padding=model_config["downsample_encoder"]["padding"],
            dropout=model_config["downsample_encoder"]["dropout"],
            pooling_sizes=model_config["downsample_encoder"]["pooling_sizes"],
            out_dim=model_config["downsample_encoder"]["out_dim"],
        )

        self.ds_speaker_encoder = DownsampleEncoder(
            in_dim=model_config["frame_encoder"]["out_dim"],
            conv_channels=model_config["downsample_encoder"]["conv_filters"],
            kernel_size=model_config["downsample_encoder"]["kernel_size"],
            stride=model_config["downsample_encoder"]["stride"],
            padding=model_config["downsample_encoder"]["padding"],
            dropout=model_config["downsample_encoder"]["dropout"],
            pooling_sizes=model_config["downsample_encoder"]["pooling_sizes"],
            out_dim=model_config["downsample_encoder"]["out_dim"],
        )

        self.ds_times = 1
        for i in model_config["downsample_encoder"]["pooling_sizes"]:
            self.ds_times *= i 

        # Speaker classifier on every local speaker embedding (L_speaker, Eq. 15)
        self.speaker_classifier = AdversarialClassifier(
            in_dim=model_config["downsample_encoder"]["out_dim"],
            out_dim=get_nr_speakers(model_config),
            hidden_dims=model_config["classifier"]["cls_hidden"]
        )

        # Multi-head reference attention + SE-Block = MHSE
        self.ref_atten = ReferenceAttention(
            query_dim=model_config["transformer"]["encoder_hidden"],
            key_dim=model_config["reference_attention"]["key_dim"],
            ref_attention_dim=model_config["reference_attention"]["attention_dim"],
            ref_attention_dropout=model_config["reference_attention"]["attention_dropout"],
            n_head=model_config["reference_attention"]["n_head"],
        )
        self.se_block = SEBlock(
            model_config["downsample_encoder"]["out_dim"],
            model_config["reference_attention"]["se_reduction"],
        )

    def forward(self, ref_mels, text_emb, text_lengths, ref_mel_masks, ref_mel_lens, max_ref_mel_lens):
        """
        Multi-Head Speaker Encoder (MHSE): CDFSE with multi-head reference attention + SE-Block.

        Returns:
            dict: phoneme-level speaker embedding [B, T_text, H] and the classifier logits
        """
        frame_feature = self.frame_encoder(ref_mels)
        content_feature = self.content_encoder(frame_feature, ref_mel_masks)
        ref_content_predict = self.phoneme_classifier(content_feature, is_reversal=False)
        ref_local_content_emb = self.ds_content_encoder(content_feature)
        ref_local_speaker_emb = self.ds_speaker_encoder(frame_feature)

        # Local speaker labels are predicted for every downsampled frame
        ref_local_lens = torch.clamp(ref_mel_lens // self.ds_times, min=1)
        ref_local_masks = get_mask_from_lengths(ref_local_lens, ref_local_speaker_emb.size(1))
        speaker_predicts = self.speaker_classifier(ref_local_speaker_emb, is_reversal=False)

        local_spk_emb, ref_alignments = self.ref_atten(
            text_emb, text_lengths, ref_local_content_emb, ref_local_speaker_emb, ref_mels, ref_mel_lens
        )
        text_masks = get_mask_from_lengths(text_lengths, text_emb.size(1))
        local_spk_emb = self.se_block(local_spk_emb, text_masks)

        return {
            "ref_mel_content_pred" : ref_content_predict,
            "ref_mel_alignments" : ref_alignments,
            "ref_mel_masks" : ref_mel_masks,
            "local_speaker_emb" : local_spk_emb,
            "speaker_predict" : speaker_predicts,
            "ref_local_masks" : ref_local_masks,
        }


class NormalEncoder(nn.Module):
    def __init__(self, in_dim=80, conv_channels=[256, 128, 64], kernel_size=3,
                 stride=1, padding=1, dropout=0.5, out_dim=256):
        super(NormalEncoder, self).__init__()

        # convolution layers followed by batch normalization and ReLU activation
        K = len(conv_channels)
        
        # 1-D convolution layers
        filters = [in_dim] + conv_channels

        self.conv1ds = nn.ModuleList(
            [nn.Conv1d(in_channels=filters[i],
                       out_channels=filters[i+1],
                       kernel_size=kernel_size,
                       stride=stride,
                       padding=padding)
             for i in range(K)])

        # 1-D batch normalization (BN) layers
        self.bns = nn.ModuleList(
            [nn.BatchNorm1d(num_features=conv_channels[i])
             for i in range(K)])

        # ReLU
        self.relu = nn.ReLU()

        # dropout
        self.dropout = nn.Dropout(dropout)

        self.outlayer = nn.Linear(in_features=conv_channels[-1], out_features=out_dim)

    def forward(self, x):
        # transpose to (B, embed_dim, T) for convolution, and then back
        out = x.transpose(1, 2)
        for conv, bn in zip(self.conv1ds, self.bns):
            out = conv(out)
            out = self.relu(out)
            out = bn(out)  # [B, 128, T//2^K, mel_dim//2^K], where 128 = conv_channels[-1]
            out = self.dropout(out)

        out = out.transpose(1, 2)  # [B, T//2^K, 128, mel_dim//2^K]
        B, T = out.size(0), out.size(1)
        out = out.contiguous().view(B, T, -1)  # [B, T//2^K, 128*mel_dim//2^K]

        out = self.outlayer(out)
        return out

class AdversarialClassifier(nn.Module):
    """
    AdversarialClassifier
        - 1 gradident reversal layer
        - n hidden linear layers with ReLU activation
        - 1 output linear layer returning logits (CrossEntropyLoss applies the softmax)
    """
    def __init__(self, in_dim, out_dim, hidden_dims=[256], rev_scale=1):
        """
        Args:
            in_dim: input dimension
            out_dim: number of units of output layer (number of classes)
            hidden_dims: number of units of hidden layers
            rev_scale: gradient reversal scale
        """
        super(AdversarialClassifier, self).__init__()

        self.gradient_rev = GradientReversal(rev_scale)

        in_sizes = [in_dim] + hidden_dims[:]
        out_sizes = hidden_dims[:] + [out_dim]
        self.layers = nn.ModuleList(
            [nn.Linear(in_size, out_size, bias=True)
             for (in_size, out_size) in zip(in_sizes, out_sizes)])

        self.activations = [nn.ReLU()] * len(hidden_dims) + [nn.Identity()]

    def forward(self, x, is_reversal=True):
        if is_reversal:
            x = self.gradient_rev(x)
        for (linear, activate) in zip(self.layers, self.activations):
            x = activate(linear(x))
        return x

class MelEncoder(nn.Module):
    """ Reference Mel Encoder """

    def __init__(self, config):
        super(MelEncoder, self).__init__()

        n_position = config["max_seq_len"] + 1
        n_layers = config["transformer"]["encoder_layer"]
        n_head = config["transformer"]["encoder_head"]
        d_k = d_v = (
            config["transformer"]["encoder_hidden"]
            // config["transformer"]["encoder_head"]
        )
        d_model = config["transformer"]["encoder_hidden"]
        d_inner = config["transformer"]["conv_filter_size"]
        kernel_size = config["transformer"]["conv_kernel_size"]
        dropout = config["transformer"]["encoder_dropout"]

        self.max_seq_len = config["max_seq_len"]
        self.d_model = d_model

        self.position_enc = nn.Parameter(
            get_sinusoid_encoding_table(n_position, config["transformer"]["encoder_hidden"]).unsqueeze(0),
            requires_grad=False,
        )

        self.layer_stack = nn.ModuleList(
            [
                FFTBlock(
                    d_model, n_head, d_k, d_v, d_inner, kernel_size, dropout=dropout
                )
                for _ in range(n_layers)
            ]
        )

        self.IN = nn.InstanceNorm1d(config["transformer"]["encoder_hidden"])


    def forward(self, src_seq, mask, return_attns=False):

        enc_slf_attn_list = []
        batch_size, max_len = src_seq.shape[0], src_seq.shape[1]

        # -- Prepare masks
        slf_attn_mask = mask.unsqueeze(1).expand(-1, max_len, -1)

        # -- Forward
        # Longer than the positional table -> build a fitting table on the fly
        if src_seq.shape[1] > self.max_seq_len:
            enc_output = src_seq + get_sinusoid_encoding_table(
                src_seq.shape[1], self.d_model
            )[: src_seq.shape[1], :].unsqueeze(0).expand(batch_size, -1, -1).to(
                src_seq.device
            )
        else:
            enc_output = src_seq + self.position_enc[
                :, :max_len, :
            ].expand(batch_size, -1, -1)

        for enc_layer in self.layer_stack:
            enc_output, enc_slf_attn = enc_layer(
                enc_output, mask=mask, slf_attn_mask=slf_attn_mask
            )
            if return_attns:
                enc_slf_attn_list += [enc_slf_attn]

        enc_output = enc_output.transpose(1, 2)
        enc_output = self.IN(enc_output)
        enc_output = enc_output.transpose(1, 2)


        return enc_output

class DownsampleEncoder(nn.Module):
    def __init__(self, in_dim=256, conv_channels=[256, 256, 256, 256], kernel_size=3, stride=1, padding=1, dropout=0.2, pooling_sizes=[2, 2, 2, 2], out_dim=256):
        super(DownsampleEncoder, self).__init__()

        K = len(conv_channels)
        
        # 1-D convolution layers
        filters = [in_dim] + conv_channels

        self.conv1ds = nn.ModuleList(
            [nn.Conv1d(in_channels=filters[i],
                       out_channels=filters[i+1],
                       kernel_size=kernel_size,
                       stride=stride,
                       padding=padding)
             for i in range(K)])

        # 1-D batch normalization (BN) layers
        self.bns = nn.ModuleList(
            [nn.BatchNorm1d(num_features=conv_channels[i])
             for i in range(K)])

        self.pools = nn.ModuleList(
            [nn.AvgPool1d(kernel_size=pooling_sizes[i]) for i in range(K)]
        )

        # ReLU
        self.relu = nn.ReLU()

        # dropout
        self.dropout = nn.Dropout(dropout)



        self.local_outlayer = nn.Sequential(
            nn.Linear(in_features=conv_channels[-1],
                      out_features=out_dim),
            nn.Tanh()
        )

    def forward(self, inputs):
        out = inputs.transpose(1, 2)
        for conv, bn, pool in zip(self.conv1ds, self.bns, self.pools):
            out = conv(out)    
            out = self.relu(out)  
            out = bn(out) # [B, 128, T//2^K, mel_dim//2^K], where 128 = conv_channels[-1]
            out = self.dropout(out)
            out = pool(out)

        out = out.transpose(1, 2)  # [B, T//2^K, 128, mel_dim//2^K]
        B, T = out.size(0), out.size(1)
        out = out.contiguous().view(B, T, -1)  # [B, T//2^K, 128*mel_dim//2^K]

        local_output = self.local_outlayer(out)
        return local_output

class ReferenceAttention(nn.Module):
    '''
    embedded_text --- [N, seq_len, text_embedding_dim]
    mels --- [N, n_mels*r, Ty/r], r=1
    style_embed --- [N, seq_len, style_embedding_dim]
    alignments --- [N, seq_len, ref_len], Ty/r = ref_len
    '''
    def __init__(self, query_dim=256, key_dim=256, ref_attention_dim=128, ref_attention_dropout=0, n_head=4):
        super(ReferenceAttention, self).__init__()
        self.attn = RefScaledDotProductAttention(query_dim, key_dim, ref_attention_dim, ref_attention_dropout, n_head)

    def forward(self, text_embeddings, text_lengths, key, value, ref_mels, ref_mel_lengths):

        if text_lengths is None and ref_mel_lengths is None:
            attn_mask = None
        else:
            # Get attention mask (1 = valid, 0 = padding)
            # get_mask_from_lengths returns True for padding -> invert it
            # 1. text mask
            text_total_length = text_embeddings.size(1)  # [N, T_x, dim]
            text_mask = (~get_mask_from_lengths(text_lengths, text_total_length)).float().unsqueeze(-1)  # [B, seq_len, 1]
            # 2. mel mask (regularized to phoneme_scale)
            ref_mel_total_length = ref_mels.size(1)  # [N, T_y, n_mels]
            ref_mel_mask = (~get_mask_from_lengths(ref_mel_lengths, ref_mel_total_length)).float().unsqueeze(-1)  # [B, rseq_len, 1]
            ref_mel_mask = F.interpolate(ref_mel_mask.transpose(1, 2), size=key.size(1))  # [B, 1, Ty]
            # 3. The attention mask -> 1 where text AND ref frame are valid
            attn_mask = torch.bmm(text_mask, ref_mel_mask)  # [N, seq_len, ref_len]


        # Attention
        style_embed, alignments = self.attn(text_embeddings, key, value, attn_mask)


        return style_embed, alignments
