import math
import random

import torch
import torch.nn.functional as F
from torch import nn, einsum
from einops import rearrange


class FeatureFusion(nn.Module):
    def __init__(self, feat_dim):
        super(FeatureFusion, self).__init__()
        self.nnf_projection_layer = nn.Linear(feat_dim, feat_dim)
        self.af_projection_layer = nn.Linear(feat_dim, feat_dim)
        self.dropout = nn.Dropout(0.1)

        self.combiner_layer = nn.Linear(feat_dim * 2, feat_dim)
        self.output_layer = nn.Linear(feat_dim, feat_dim)
        self.norm = nn.LayerNorm(feat_dim)
        self.W1 = nn.Linear(feat_dim, feat_dim, bias=False)
        self.W2 = nn.Linear(feat_dim, feat_dim, bias=False)
        self.gate_bias = nn.Parameter(torch.zeros(feat_dim))

    def forward(self, nnf_features, af_features):
        nnf_projected_features = self.dropout(F.relu(self.nnf_projection_layer(nnf_features)))
        af_projected_features = self.dropout(F.relu(self.af_projection_layer(af_features)))

        raw_combined_features = torch.cat((nnf_projected_features, af_projected_features), -1)
        combined_features = self.dropout(F.relu(self.combiner_layer(raw_combined_features)))

        local_norm = self.norm(nnf_projected_features)
        global_norm = self.norm(af_projected_features)
        gate = torch.sigmoid(
            self.W1(local_norm) +
            self.W2(global_norm) +
            self.gate_bias
        )

        output = self.output_layer(combined_features) + gate * nnf_features + (
                1 - gate) * af_features
        return F.normalize(output, dim=-1)


class SentenceDifficultyModule(nn.Module):
    def __init__(self, input_size, num_heads=8, dropout=0.1, top_k=15):
        super(SentenceDifficultyModule, self).__init__()
        self.num_heads = num_heads
        self.dim_per_head = input_size // num_heads
        self.top_k = top_k

        self.query = nn.Linear(input_size, input_size)
        self.key = nn.Linear(input_size, input_size)
        self.value = nn.Linear(input_size, input_size)
        self._norm_fact = 1 / math.sqrt(input_size)
        self.softmax = nn.Softmax(dim=-1)
        self.out_proj = nn.Linear(input_size, input_size)
        self.norm = nn.LayerNorm(input_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v):
        B, S, D = q.size()
        H = self.num_heads
        d_k = self.dim_per_head

        Q = self.query(q).view(B, S, H, d_k).transpose(1, 2)
        K = self.key(k).view(B, S, H, d_k).transpose(1, 2)
        V = self.value(v).view(B, S, H, d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)

        attn_output = attn_output.transpose(1, 2).contiguous().view(B, S, D)
        sent_reps = self.out_proj(attn_output)
        sent_reps = F.relu(sent_reps)
        sent_reps = self.dropout(sent_reps)
        sent_reps = self.norm(q + sent_reps)

        difficulty_scores = attn_weights.mean(dim=1).sum(dim=-1)

        topk_values, topk_indices = torch.topk(difficulty_scores, self.top_k, dim=1)

        mask = torch.zeros_like(difficulty_scores).bool()
        mask.scatter_(1, topk_indices, True)
        mask = mask.unsqueeze(-1).expand(-1, -1, D)

        selected_sentences = sent_reps.masked_fill(~mask, 0.0)
        doc_rep = selected_sentences.sum(dim=1) / self.top_k

        return sent_reps, doc_rep


class TextCNNModel(nn.Module):
    def __init__(self, num_filter, filter_size, input_size, padding_size, sent_num, top_k=15):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=1,
                              out_channels=num_filter,
                              kernel_size=(filter_size, input_size + 2 * padding_size),
                              padding=padding_size)
        self.sdm = SentenceDifficultyModule(input_size, top_k=top_k)
        self.linear = nn.Linear(input_size * sent_num, input_size)

    def conv_pool(self, tokens, conv):
        tokens = conv(tokens)
        tokens = tokens.squeeze(3)
        tokens = tokens.permute(0, 2, 1)
        return tokens

    def forward(self, tokens, text_len):
        batch_size, sent_num, dim = tokens.shape
        cnn_tokens = tokens.unsqueeze(1)
        cnn_tokens = self.conv_pool(cnn_tokens, self.conv)
        context_weight, doc_rep = self.sdm(tokens, tokens, cnn_tokens)
        context = context_weight.reshape(batch_size, -1)
        attention_output = self.linear(context)
        return attention_output, doc_rep


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()

        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()


    def forward(self, x):
        b, n, _ = x.shape
        h = self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = dots.softmax(dim=-1)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                PreNorm(dim, FeedForward(dim, mlp_dim, dropout=dropout))
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


class TIFVector(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm_e = nn.LayerNorm(dim)
        self.norm_r = nn.LayerNorm(dim)

        self.linear_e = nn.Linear(dim, dim)
        self.linear_r = nn.Linear(dim, dim)

        self.transformer = Transformer(
            dim=dim,
            depth=1,
            heads=4,
            dim_head=32,
            mlp_dim=dim * 2
        )

        self.out_linear = nn.Linear(dim, dim)

    def forward(self, e, r):
        e = self.norm_e(e)
        r = self.norm_r(r)
        token_seq = torch.stack([self.linear_e(e), self.linear_r(r)], dim=1)
        fused = self.transformer(token_seq)
        fusion_token = fused.mean(dim=1)
        fusion_token = self.out_linear(fusion_token)
        return self.out_linear(fusion_token)


def combined_cross_entropy_and_ordinal_loss(pred_logits, true_labels, lambda_ord=0.2):
    probs = F.softmax(pred_logits, dim=1)
    class_ids = torch.arange(pred_logits.size(1), device=pred_logits.device).float()
    expected_labels = torch.sum(probs * class_ids, dim=1)
    ordinal_loss = F.l1_loss(expected_labels, true_labels.float())

    loss = lambda_ord * ordinal_loss
    return loss, ordinal_loss.item()