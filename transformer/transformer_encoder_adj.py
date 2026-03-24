import torch as th
import torch.nn as nn
from transformer.physics_attention import PhysicsBiasedAttention, make_heads


class EncoderLayer(nn.Module):
    def __init__(self, embedding_dim, n_heads=8):
        super(EncoderLayer, self).__init__()

        self.n_heads = n_heads

        self.Wq = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, embedding_dim, bias=False)
        self.multi_head_combine = nn.Linear(embedding_dim, embedding_dim)
        self.attention = PhysicsBiasedAttention()
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4), nn.ReLU(),
            nn.Linear(embedding_dim * 4, embedding_dim))
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

    def forward(self, x, mask=None, attn_bias=None):
        q = make_heads(self.Wq(x), self.n_heads)
        k = make_heads(self.Wk(x), self.n_heads)
        v = make_heads(self.Wv(x), self.n_heads)
        x = x + self.multi_head_combine(self.attention(q, k, v, mask, attn_bias))
        x = self.norm1(x.view(-1, x.size(-1))).view(*x.size())
        x = x + self.feed_forward(x)
        x = self.norm2(x.view(-1, x.size(-1))).view(*x.size())
        return x


class TransformerEncoder(nn.Module):
    # sa_sizes, hidden_dim=32, norm_in=True, attend_heads=1
    def __init__(self, obs_num, obs_dim, args):
        super(TransformerEncoder, self).__init__()
        self.hidden_dim = args.hid_size
        # self.out_hidden_dim = args.out_hid_size
        self.attend_heads = args.attend_heads
        assert (self.hidden_dim % self.attend_heads) == 0
        self.n_layers = args.n_layers
        self.attend_heads = args.attend_heads
        self.args = args
        self.obs_num = obs_num
        self.obs_dim = obs_dim
        self.init_projection_layer = nn.Linear(obs_dim, self.hidden_dim)
        self.attn_layers = nn.ModuleList([
            EncoderLayer(embedding_dim=self.hidden_dim,
                         n_heads=self.attend_heads)
            for _ in range(self.n_layers)
        ])
        if args.layernorm:
            self.layernorm = nn.LayerNorm(self.hidden_dim)
        if args.hid_activation == 'relu':
            self.hid_activation = nn.ReLU()
        elif args.hid_activation == 'tanh':
            self.hid_activation = nn.Tanh()

    def forward(self, obs, hidden_state, agent_index, mask=None, final_mask=None, attn_bias=None, final_attn_bias=None):
        # obs : (b*n, self.obs_num, self.obs_dim)
        # hidden_state : (b, n, self.hidden_dim )
        # agent_index : (b*n, 1)
        # mask : (b*n, 1, self.obs_num + 1)
        x = self.init_projection_layer(obs)
        if hidden_state is not None:
            x = th.cat(
                (x, hidden_state.view(-1, self.hidden_dim).unsqueeze(dim=1)), dim=1)

        # gather agent index
        for layer in self.attn_layers[:-1]:
            x = layer(x, mask, attn_bias)
        emb = x
        x = self.attn_layers[-1](x, final_mask, final_attn_bias)
        index = agent_index.unsqueeze(dim=-1).expand(-1, 1, self.hidden_dim)
        output = x.gather(1, index).contiguous().squeeze(dim=1)  # (b*n, h)

        # mean
        # for layer in self.attn_layers:
        #     x = layer(x, mask)
        # output = (x * final_mask).sum(dim=1) / final_mask.sum(dim=1)

        if hidden_state is None:
            h = None
        else:
            h = x[:, -1:, :].contiguous().squeeze(dim=1)  # (b*n, h)
        return output, h, emb
