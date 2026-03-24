import torch as th
import torch.nn as nn
from transformer.physics_attention import PhysicsBiasedAttention, make_heads
from transformer.physics_graph import PhysicsGraphBuilder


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


class TransformerCritic(nn.Module):
    # sa_sizes, hidden_dim=32, norm_in=True, attend_heads=1
    def __init__(self, input_shape, args):
        super(TransformerCritic, self).__init__()
        self.hidden_dim = args.hid_size
        # self.out_hidden_dim = args.out_hid_size
        self.attend_heads = args.attend_heads
        assert (self.hidden_dim % self.attend_heads) == 0
        self.n_ = args.agent_num
        self.n_layers = args.n_layers
        self.attend_heads = args.attend_heads
        self.args = args
        self.init_projection_layer = nn.Linear(input_shape, self.hidden_dim)
        self.attn_layers = nn.ModuleList([
            EncoderLayer(embedding_dim=self.hidden_dim,
                         n_heads=self.attend_heads)
            for _ in range(self.n_layers)
        ])
        self.reward_head = nn.Sequential(
            nn.Linear(self.hidden_dim * self.n_, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        self.cost_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        if args.layernorm:
            self.layernorm = nn.LayerNorm(self.hidden_dim)
        if args.hid_activation == 'relu':
            self.hid_activation = nn.ReLU()
        elif args.hid_activation == 'tanh':
            self.hid_activation = nn.Tanh()

    def forward(self, obs, mask=None, attn_bias=None):
        # obs : (b, n, d)
        x = self.init_projection_layer(obs)
        for layer in self.attn_layers:
            x = layer(x, mask, attn_bias)
        pred_r = self.reward_head(
            x.view(-1, self.n_ * self.hidden_dim))    # (b, 1)
        pred_c = self.cost_head(x)  # (b,n,1)
        return pred_r, pred_c


class GraphTransformerCritic(TransformerCritic):
    def __init__(self, input_shape, args):
        super(GraphTransformerCritic, self).__init__(input_shape, args)
        self.use_physics_graph = getattr(args, "use_physics_graph", False)
        self.lambda_topo = getattr(args, "lambda_topo", 0.0)
        self.lambda_sens = getattr(args, "lambda_sens", 0.0)

        if self.use_physics_graph:
            graph = PhysicsGraphBuilder.build_graph_components(
                sensitivity=getattr(args, "agent_sens_adj", None),
                topology=getattr(args, "agent_topology_adj", None),
                tau=getattr(args, "tau", 0.0),
                auxiliary_edges=getattr(args, "auxiliary_edges", None),
                ensure_connectivity=getattr(args, "ensure_physics_graph_connectivity", True),
            )
            mask = graph["mask"]
            topo_bias = graph["topo_bias"]
            sens_bias = graph["sens_bias"]

            if mask is not None:
                self.register_buffer("graph_mask", th.tensor(mask, dtype=th.float32))
            else:
                self.graph_mask = None

            total_bias = None
            if topo_bias is not None or sens_bias is not None:
                total_bias = 0.0
                if topo_bias is not None:
                    total_bias = total_bias + self.lambda_topo * topo_bias
                if sens_bias is not None:
                    total_bias = total_bias + self.lambda_sens * sens_bias
                total_bias = th.tensor(total_bias, dtype=th.float32)
                self.register_buffer("graph_attn_bias", total_bias)
            else:
                self.graph_attn_bias = None
        else:
            self.graph_mask = None
            self.graph_attn_bias = None

    def forward(self, obs):
        mask = self.graph_mask
        attn_bias = self.graph_attn_bias
        if mask is not None:
            mask = mask.unsqueeze(0).expand(obs.size(0), -1, -1)
        if attn_bias is not None:
            attn_bias = attn_bias.unsqueeze(0).expand(obs.size(0), -1, -1)
        return super(GraphTransformerCritic, self).forward(obs, mask=mask, attn_bias=attn_bias)
