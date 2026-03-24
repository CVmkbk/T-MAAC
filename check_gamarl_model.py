from types import SimpleNamespace

import numpy as np
import torch as th

from models.ics_trans_maddpg import ICSTRANSMADDPG


def build_dummy_args():
    agent_num = 3
    obs_bus_dim = 4
    obs_bus_num = np.array([2, 2, 2], dtype=np.int64)
    obs_size = int(obs_bus_num.max() * obs_bus_dim)
    critic_adj = np.array(
        [
            [1, 1, 0],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float32,
    )
    region_adj = [np.eye(obs_bus_num.max(), dtype=np.float32) for _ in range(agent_num)]
    return SimpleNamespace(
        cuda=False,
        agent_num=agent_num,
        obs_size=obs_size,
        action_dim=1,
        hid_size=16,
        init_lambda=0.0,
        upper_bound=0.0,
        obs_bus_dim=obs_bus_dim,
        obs_bus_num=obs_bus_num,
        agent_index_in_obs=[0, 1, 0],
        agent2region=[0, 1, 2],
        region_adj=region_adj,
        pretrained=None,
        agent_type="transformer",
        shared_params=True,
        gaussian_policy=False,
        fixed_policy_std=1.0,
        critic_type="gamarl_true",
        critic_encoder=False,
        use_emb="glimpsed",
        value_grad=True,
        merge_act=False,
        auxiliary=False,
        encoder=True,
        mixer=False,
        layernorm=True,
        hid_activation="relu",
        attend_heads=4,
        n_layers=2,
        target=True,
        target_lr=0.1,
        continuous=True,
        action_enforcebound=True,
        double_q=True,
        gamma=0.99,
        cost_gamma=0.0,
        normalize_advantages=False,
        reward_normalisation=False,
        multiplier=False,
        init_type="normal",
        init_std=0.1,
        clip_c=1.0,
        critic_adj=critic_adj,
        critic_graph_source="jacobian_sensitivity_topology",
    )


def main():
    args = build_dummy_args()
    target_net = ICSTRANSMADDPG(args)
    net = ICSTRANSMADDPG(args, target_net)

    batch_size = 4
    state = th.randn(batch_size, args.agent_num, args.obs_size)
    action = th.randn(batch_size, args.agent_num, args.action_dim)
    last_hid = th.zeros(batch_size, args.agent_num, args.hid_size)
    actions_avail = th.ones(batch_size, args.agent_num, args.action_dim)

    means, log_stds, hids = net.policy(state, last_hid=last_hid)
    values, costs = net.value(state, action)
    transitions = []
    for i in range(batch_size):
        transitions.append(
            net.Transition(
                state[i].numpy(),
                action[i : i + 1].numpy(),
                np.zeros((1, args.agent_num, args.action_dim), dtype=np.float32),
                values[i : i + 1].detach().numpy(),
                values[i : i + 1].detach().numpy(),
                np.zeros((args.agent_num,), dtype=np.float32),
                np.zeros((args.agent_num,), dtype=np.float32),
                state[i].numpy(),
                0.0,
                0.0,
                actions_avail[i : i + 1].numpy(),
                last_hid[i : i + 1].numpy(),
                hids[i : i + 1].detach().numpy(),
            )
        )
    batch = net.Transition(*zip(*transitions))
    policy_loss, value_loss, _, lambda_loss = net.get_loss(batch)

    print("means", tuple(means.shape))
    print("values", tuple(values.shape), "costs", tuple(costs.shape))
    print("policy_loss", float(policy_loss.detach()))
    print("value_loss", float(value_loss.detach()))
    print("lambda_loss", float(lambda_loss.detach()))
    print("target_values", tuple(net.target_net.value(state, action)[0].shape))


if __name__ == "__main__":
    main()
