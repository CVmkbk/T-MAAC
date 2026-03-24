import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F


def _resolve_critic_adjacency(args):
    adjacency = getattr(args, "critic_adj", None)
    if adjacency is None:
        adjacency = np.ones((args.agent_num, args.agent_num), dtype=np.float32)
    adjacency = np.asarray(adjacency, dtype=np.float32)
    if adjacency.shape != (args.agent_num, args.agent_num):
        raise ValueError(
            f"critic_adj must have shape {(args.agent_num, args.agent_num)}, "
            f"got {adjacency.shape}"
        )
    adjacency = (adjacency > 0).astype(np.float32)
    np.fill_diagonal(adjacency, 1.0)
    return th.tensor(adjacency, dtype=th.float32)


class GraphAttentionLayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_heads, negative_slope=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.projection = nn.Linear(input_dim, output_dim * num_heads, bias=False)
        self.attn_src = nn.Parameter(th.empty(num_heads, output_dim))
        self.attn_dst = nn.Parameter(th.empty(num_heads, output_dim))
        self.output_projection = nn.Linear(output_dim * num_heads, output_dim)
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.output_projection.weight)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, x, adjacency):
        batch_size, num_agents, _ = x.shape
        h = self.projection(x).view(batch_size, num_agents, self.num_heads, self.output_dim)
        h_heads = h.permute(0, 2, 1, 3).contiguous()

        src_logits = (h * self.attn_src.view(1, 1, self.num_heads, self.output_dim)).sum(dim=-1)
        dst_logits = (h * self.attn_dst.view(1, 1, self.num_heads, self.output_dim)).sum(dim=-1)
        src_logits = src_logits.permute(0, 2, 1).unsqueeze(-1)
        dst_logits = dst_logits.permute(0, 2, 1).unsqueeze(-2)
        logits = self.leaky_relu(src_logits + dst_logits)

        attention_mask = adjacency.unsqueeze(0).unsqueeze(0)
        logits = logits.masked_fill(attention_mask <= 0, -1e9)
        attention = F.softmax(logits, dim=-1)

        aggregated = th.matmul(attention, h_heads)
        aggregated = aggregated.permute(0, 2, 1, 3).contiguous().view(
            batch_size, num_agents, self.num_heads * self.output_dim
        )
        return F.relu(self.output_projection(aggregated))


class PaperGraphAttentionLayer(nn.Module):
    def __init__(self, input_dim, output_dim, num_heads, negative_slope=0.2):
        super(PaperGraphAttentionLayer, self).__init__()
        self.output_dim = output_dim
        self.num_heads = num_heads
        self.projection = nn.Linear(input_dim, output_dim * num_heads, bias=False)
        self.attn_src = nn.Parameter(th.empty(num_heads, output_dim))
        self.attn_dst = nn.Parameter(th.empty(num_heads, output_dim))
        self.leaky_relu = nn.LeakyReLU(negative_slope)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(self, x, adjacency):
        batch_size, num_agents, _ = x.shape
        projected = self.projection(x).view(batch_size, num_agents, self.num_heads, self.output_dim)
        src_logits = (projected * self.attn_src.view(1, 1, self.num_heads, self.output_dim)).sum(dim=-1)
        dst_logits = (projected * self.attn_dst.view(1, 1, self.num_heads, self.output_dim)).sum(dim=-1)
        src_logits = src_logits.permute(0, 2, 1).unsqueeze(-1)
        dst_logits = dst_logits.permute(0, 2, 1).unsqueeze(-2)
        logits = self.leaky_relu(src_logits + dst_logits)

        attention_mask = adjacency.unsqueeze(0).unsqueeze(0)
        logits = logits.masked_fill(attention_mask <= 0, -1e9)
        attention = F.softmax(logits, dim=-1)

        head_features = projected.permute(0, 2, 1, 3).contiguous()
        aggregated = th.matmul(attention, head_features)
        aggregated = aggregated.mean(dim=1)
        return F.relu(aggregated)


class GAMARLGATCritic(nn.Module):
    def __init__(self, input_shape, args):
        super(GAMARLGATCritic, self).__init__()
        self.args = args
        self.hidden_dim = args.hid_size
        self.n_ = args.agent_num
        self.graph_source = getattr(args, "critic_graph_source", "unspecified")

        self.input_projection = nn.Linear(input_shape, self.hidden_dim)
        self.gat_layer = GraphAttentionLayer(
            input_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_heads=args.attend_heads,
        )
        self.reward_head = nn.Sequential(
            nn.Linear(self.hidden_dim * self.n_, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.cost_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        if args.layernorm:
            self.layernorm = nn.LayerNorm(self.hidden_dim)
        if args.hid_activation == "relu":
            self.hid_activation = nn.ReLU()
        elif args.hid_activation == "tanh":
            self.hid_activation = nn.Tanh()
        else:
            raise NotImplementedError()
        self.register_buffer("adjacency", _resolve_critic_adjacency(args))

    def forward(self, obs):
        # obs : (b, n, d)
        x = self.input_projection(obs)
        if self.args.layernorm:
            x = self.layernorm(x)
        x = self.hid_activation(x)
        x = self.gat_layer(x, self.adjacency)
        pred_r = self.reward_head(x.reshape(-1, self.n_ * self.hidden_dim))
        pred_c = self.cost_head(x)
        return pred_r, pred_c


class GAMARLTrueCritic(nn.Module):
    def __init__(self, input_shape, args):
        super(GAMARLTrueCritic, self).__init__()
        self.args = args
        self.hidden_dim = args.hid_size
        self.n_ = args.agent_num
        self.graph_source = getattr(args, "critic_graph_source", "unspecified")

        self.input_projection = nn.Linear(input_shape, self.hidden_dim)
        self.gat_layer = PaperGraphAttentionLayer(
            input_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_heads=args.attend_heads,
        )
        self.reward_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        self.cost_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1),
        )
        if args.layernorm:
            self.layernorm = nn.LayerNorm(self.hidden_dim)
        if args.hid_activation == "relu":
            self.hid_activation = nn.ReLU()
        elif args.hid_activation == "tanh":
            self.hid_activation = nn.Tanh()
        else:
            raise NotImplementedError()
        self.register_buffer("adjacency", _resolve_critic_adjacency(args))

    def forward(self, obs):
        # obs : (b, n, d), where d is concat(obs_i, act_i)
        x = self.input_projection(obs)
        if self.args.layernorm:
            x = self.layernorm(x)
        x = self.hid_activation(x)
        x = self.gat_layer(x, self.adjacency)
        pred_r = self.reward_head(x)
        pred_c = self.cost_head(x)
        return pred_r, pred_c
