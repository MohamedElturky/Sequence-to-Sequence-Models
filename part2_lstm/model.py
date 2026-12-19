"""Part 2: Bi-LSTM encoder / LSTM decoder with Additive (Bahdanau) attention."""
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Encoder(nn.Module):
    """Bidirectional LSTM. Forward/backward states are concatenated -> (B, n, 2h)."""

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, dropout, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_size, hidden_size, num_layers=num_layers, batch_first=True,
            bidirectional=True, dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(self, src, src_len):
        emb = self.dropout(self.embedding(src))
        # packing makes the LSTM skip <pad> positions (and the backward LSTM start at the real last token)
        packed = pack_padded_sequence(emb, src_len.cpu(), batch_first=True, enforce_sorted=False)
        out, (h, c) = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        return out, (h, c)  # out: (B,n,2h); h,c: (layers*2, B, h)


class AdditiveAttention(nn.Module):
    """score(s, h_i) = v^T tanh(W_q s + W_k h_i)  ->  softmax over (non-pad) source positions."""

    def __init__(self, query_dim, key_dim, attn_dim):
        super().__init__()
        self.W_q = nn.Linear(query_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(key_dim, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def project_keys(self, enc_out):  # computed once per sentence, reused at every decoding step
        return self.W_k(enc_out)

    def forward(self, query, keys_proj, values, mask):
        # query (B,q)  keys_proj (B,n,a)  values (B,n,2h)  mask (B,n) True = real token
        energy = self.v(torch.tanh(keys_proj + self.W_q(query).unsqueeze(1))).squeeze(-1)  # (B,n)
        energy = energy.masked_fill(~mask, float("-inf"))
        alpha = F.softmax(energy, dim=-1)
        context = torch.bmm(alpha.unsqueeze(1), values).squeeze(1)  # (B,2h)
        return context, alpha


class Seq2SeqLSTM(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, src_pad_id, tgt_pad_id,
                 embed_size=256, hidden_size=512, num_layers=1, dropout=0.3):
        super().__init__()
        self.num_layers, self.hidden_size = num_layers, hidden_size
        self.encoder = Encoder(src_vocab, embed_size, hidden_size, num_layers, dropout, src_pad_id)

        # decoder init: learned linear projections of the encoder's final (fwd ++ bwd) states
        self.init_h = nn.Linear(2 * hidden_size, hidden_size)
        self.init_c = nn.Linear(2 * hidden_size, hidden_size)

        self.tgt_embedding = nn.Embedding(tgt_vocab, embed_size, padding_idx=tgt_pad_id)
        self.attention = AdditiveAttention(hidden_size, 2 * hidden_size, hidden_size)
        # decoder LSTM input = [embedding of previous token ; attention context]
        self.decoder = nn.LSTM(
            embed_size + 2 * hidden_size, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # output layer combines decoder state, context and previous-token embedding
        self.combine = nn.Linear(hidden_size + 2 * hidden_size + embed_size, hidden_size)
        self.out = nn.Linear(hidden_size, tgt_vocab)
        self.dropout = nn.Dropout(dropout)

    # ---------------------------------------------------------------- encoding
    def encode(self, src, src_len):
        enc_out, (h, c) = self.encoder(src, src_len)
        B, L, H = src.size(0), self.num_layers, self.hidden_size
        # (L*2,B,H) -> (L,2,B,H) -> concat fwd/bwd of every layer -> (L,B,2H)
        h = h.view(L, 2, B, H); h = torch.cat([h[:, 0], h[:, 1]], dim=-1)
        c = c.view(L, 2, B, H); c = torch.cat([c[:, 0], c[:, 1]], dim=-1)
        state = (self.init_h(h).contiguous(), self.init_c(c).contiguous())
        mask = torch.arange(src.size(1), device=src.device).unsqueeze(0) < src_len.unsqueeze(1)
        keys = self.attention.project_keys(enc_out)
        return enc_out, keys, mask, state

    # ---------------------------------------------------------------- one decoding step
    def decode_step(self, prev_tok, state, enc_out, keys, mask):
        e = self.dropout(self.tgt_embedding(prev_tok))                       # (B,d)
        ctx, alpha = self.attention(state[0][-1], keys, enc_out, mask)       # query = previous top-layer state
        out, state = self.decoder(torch.cat([e, ctx], -1).unsqueeze(1), state)
        s = out.squeeze(1)                                                   # (B,h)
        comb = torch.tanh(self.combine(torch.cat([s, ctx, e], -1)))
        logits = self.out(self.dropout(comb))                                # (B,V)
        return logits, state, alpha

    # ---------------------------------------------------------------- training forward
    def forward(self, src, src_len, tgt_in, teacher_forcing=1.0):
        enc_out, keys, mask, state = self.encode(src, src_len)
        prev, all_logits, all_alpha = tgt_in[:, 0], [], []
        T = tgt_in.size(1)
        for t in range(T):
            logits, state, alpha = self.decode_step(prev, state, enc_out, keys, mask)
            all_logits.append(logits); all_alpha.append(alpha)
            if t + 1 < T:
                use_gold = teacher_forcing >= 1.0 or random.random() < teacher_forcing
                prev = tgt_in[:, t + 1] if use_gold else logits.argmax(-1)
        return torch.stack(all_logits, 1), torch.stack(all_alpha, 1)  # (B,T,V), (B,T,n)