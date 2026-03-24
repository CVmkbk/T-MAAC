from numpy import random
from ..multiagentenv import MultiAgentEnv
import numpy as np
import pandapower as pp
from pandapower import ppException
from pandapower.convert_format import convert_format
import pandas as pd
import copy
import os
import math
from collections import namedtuple
import networkx as nx
from .pf_res_plot import pf_res_plotly
from .voltage_barrier.voltage_barrier_backend import VoltageBarrier
from utilities.graph_utils import build_sensitivity_graph

from datetime import datetime
import pandapower.topology as top

def convert(dictionary):
    return namedtuple('GenericDict', dictionary.keys())(**dictionary)


class ActionSpace(object):
    def __init__(self, low, high):
        self.low = low
        self.high = high
        self.np_random = np.random.RandomState()

    def seed(self, seed=None):
        if seed is None:
            self.np_random = np.random.RandomState()
        else:
            self.np_random = np.random.RandomState(int(seed))
        return seed


class VoltageControl(MultiAgentEnv):
    """this class is for the environment of distributed active voltage control

        it is easy to interact with the environment, e.g.,

        state, global_state = env.reset()
        for t in range(240):
            actions = agents.get_actions(state) # a vector involving all agents' actions
            reward, done, info = env.step(actions)
            next_state = env.get_obs()
            state = next_state
    """
    def __init__(self, kwargs):
        """initialisation
        """
        # unpack args
        args = kwargs
        if isinstance(args, dict):
            args = convert(args)
        self.args = args

        # set the data path
        self.data_path = args.data_path

        # load the model of power network
        self.base_powergrid = self._load_network()

        # load data
        self.pv_data = self._load_pv_data()
        self.active_demand_data = self._load_active_demand_data()
        self.reactive_demand_data = self._load_reactive_demand_data()

        # define episode and rewards
        self.episode_limit = args.episode_limit
        self.voltage_loss_type = getattr(
            args,
            "voltage_loss_type",
            getattr(args, "voltage_barrier_type", getattr(args, "voltage_loss", "l1")),
        )
        self.voltage_weight = getattr(args, "voltage_weight", 1.0)
        self.q_weight = getattr(args, "q_weight", 0.1)
        self.line_weight = getattr(args, "line_weight", None)
        self.total_voltage_weight = getattr(args, "total_voltage_weight", None)
        self.dv_dq_weight = getattr(args, "dq_dv_weight", None)
        self.independ_reward = getattr(args, "independ_reward", False)

        # define constraints and uncertainty
        self.v_upper = getattr(args, "v_upper", 1.05)
        self.v_lower = getattr(args, "v_lower", 0.95)
        self.active_demand_std = self.active_demand_data.values.std(axis=0) / 100.0
        self.reactive_demand_std = self.reactive_demand_data.values.std(axis=0) / 100.0
        self.pv_std = self.pv_data.values.std(axis=0) / 100.0
        self._set_reactive_power_boundary()
        self.pv_index = self.base_powergrid.sgen['bus'].sort_index().to_numpy(copy=True)
        if self.args.season == 'all':
            self.start_day_func = self._select_start_day
        elif self.args.season == 'summer':
            self.start_day_func = self._select_summer_start_day
        elif self.args.season == 'winter':
            self.start_day_func = self._select_winter_start_day
        else:
            raise NotImplementedError("Please select correct season!")

        # define action space and observation space
        self.action_space = ActionSpace(low=-self.args.action_scale+self.args.action_bias, high=self.args.action_scale+self.args.action_bias)
        self._seed = None
        self.np_random = np.random.RandomState()
        self.seed(getattr(self.args, "seed", None))
        self.history = getattr(args, "history", 1)
        self.state_space = getattr(args, "state_space", ["pv", "demand", "reactive", "vm_pu", "va_degree"])
        if self.args.mode == "distributed":
            self.n_actions = 1
            self.n_agents = len(self.base_powergrid.sgen)
        elif self.args.mode == "decentralised":
            self.n_actions = len(self.base_powergrid.sgen)
            self.n_agents = len( set( self.base_powergrid.bus["zone"].to_numpy(copy=True) ) ) - 1 # exclude the main zone
        elif self.args.mode == 'centralised':
            self.n_actions = len(self.base_powergrid.sgen)
            self.n_agents = 1

        self.region = np.unique(self.base_powergrid.bus['zone'].to_numpy(copy=True))
        self.region = np.append(self.region, 'all')
        self._cal_mask()
        agents_obs, state = self.reset()
        self._cal_adj_matrix()

        self.obs_size = agents_obs[0].shape[0]
        self.state_size = state.shape[0]
        self.last_v = self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)
        self.last_q = self.powergrid.sgen["q_mvar"].to_numpy(copy=True)

        # initialise voltage barrier function
        self.voltage_barrier = VoltageBarrier(self.voltage_loss_type)
        self._rendering_initialized = False
        self._critic_graph_cache = None
        self._critic_graph_signature = None

    def seed(self, seed=None):
        self._seed = None if seed is None else int(seed)
        if self._seed is None:
            self.np_random = np.random.RandomState()
        else:
            self.np_random = np.random.RandomState(self._seed)
        if hasattr(self, "action_space") and self.action_space is not None:
            self.action_space.seed(self._seed)
        return self._seed




    def reset(self, reset_time=True):
        """reset the env
        """
        # reset the time step, cumulative rewards and obs history
        self.steps = 1
        if self.independ_reward:
            self.sum_rewards = np.zeros(self.n_agents)
        else:
            self.sum_rewards = 0
        if self.history > 1:
            self.obs_history = {i: [] for i in range(self.n_agents)}

        # reset the power grid
        self.powergrid = copy.deepcopy(self.base_powergrid)
        solvable = False
        while not solvable:
            # reset the time stamp
            if reset_time:
                self._episode_start_hour = self._select_start_hour()
                self._episode_start_day = self.start_day_func()
                self._episode_start_interval = self._select_start_interval()

            self.start_idx = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)

            # get one episode of data
            self.pv_histories = self._get_episode_pv_history()
            self.active_demand_histories = self._get_episode_active_demand_history()
            self.reactive_demand_histories = self._get_episode_reactive_demand_history()
            self._set_demand_and_pv()
            # random initialise action
            if self.args.reset_action:
                self.powergrid.sgen["q_mvar"] = self.get_action()
                self.powergrid.sgen["q_mvar"] = self._clip_reactive_power(self.powergrid.sgen["q_mvar"], self.powergrid.sgen["p_mw"])
            try:
                pp.runpp(self.powergrid)
                solvable = True
            except ppException:
                print ("The power flow for the initialisation of demand and PV cannot be solved.")
                print (f"This is the pv: \n{self.powergrid.sgen['p_mw']}")
                print (f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
                print (f"This is the active demand: \n{self.powergrid.load['p_mw']}")
                print (f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
                print (f"This is the res_bus: \n{self.powergrid.res_bus}")
                solvable = False

        return self.get_obs(), self.get_state()

    def manual_reset(self, day, hour, interval):
        """manual reset the initial date
        """
        # reset the time step, cumulative rewards and obs history
        self.steps = 1
        if self.independ_reward:
            self.sum_rewards = np.zeros(self.n_agents)
        else:
            self.sum_rewards = 0
        if self.history > 1:
            self.obs_history = {i: [] for i in range(self.n_agents)}

        # reset the power grid
        self.powergrid = copy.deepcopy(self.base_powergrid)

        # reset the time stamp
        self._episode_start_hour = hour
        self._episode_start_day = day
        self._episode_start_interval = interval
        self.start_idx = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)
        solvable = False
        while not solvable:
            # get one episode of data
            self.pv_histories = self._get_episode_pv_history()
            self.active_demand_histories = self._get_episode_active_demand_history()
            self.reactive_demand_histories = self._get_episode_reactive_demand_history()
            self._set_demand_and_pv(add_noise=False)
            # random initialise action
            if self.args.reset_action:
                self.powergrid.sgen["q_mvar"] = self.get_action()
                self.powergrid.sgen["q_mvar"] = self._clip_reactive_power(self.powergrid.sgen["q_mvar"], self.powergrid.sgen["p_mw"])
            try:
                pp.runpp(self.powergrid)
                solvable = True
            except ppException:
                print ("The power flow for the initialisation of demand and PV cannot be solved.")
                print (f"This is the pv: \n{self.powergrid.sgen['p_mw']}")
                print (f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
                print (f"This is the active demand: \n{self.powergrid.load['p_mw']}")
                print (f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
                print (f"This is the res_bus: \n{self.powergrid.res_bus}")
                solvable = False

        return self.get_obs(), self.get_state()

    def step(self, actions, add_noise=True):
        """function for the interaction between agent and the env each time step
        """
        last_powergrid = copy.deepcopy(self.powergrid)

        # check whether the power balance is unsolvable
        solvable = self._take_action(actions)
        if solvable:
            # get the reward of current actions
            reward, info = self._calc_reward()
        else:
            q_loss = np.mean( np.abs(self.powergrid.sgen["q_mvar"]) )
            self.powergrid = last_powergrid
            reward, info = self._calc_reward()
            reward -= 200.
            # keep q_loss
            info["destroy"] = 1.
            info["totally_controllable_ratio"] = 0.
            info["percentage_of_v_out_of_control"] = 1.
            info["percentage_of_v_out_of_control_region"] = np.ones(len(self.region))
            info["percentage_of_v_out_of_control_agent"] = np.ones(self.n_agents)
            info["q_loss"] = q_loss

        # set the pv and demand for the next time step
        self._set_demand_and_pv(add_noise=add_noise)

        # terminate if episode_limit is reached
        self.steps += 1
        self.sum_rewards += reward
        if self.steps >= self.episode_limit or not solvable:
            terminated = True
        else:
            terminated = False
        if terminated:
            print (f"Episode terminated at time: {self.steps} with return: {np.mean(self.sum_rewards):2.4f}.")

        return reward, terminated, info

    def set_episode_limit(self, max_steps):
        self.episode_limit = max_steps

    def get_state(self):
        """return the global state for the power system
           the default state: voltage, active power of generators, bus state, load active power, load reactive power
        """
        state = []
        if "date" in self.state_space:
            idx = self.start_idx + self.steps - 1
            state.append(self.pv_data.index[idx].month)
            # state.append(self.pv_data.index[idx].day)
            state.append(self.pv_data.index[idx].weekday())
            # state.append(self.pv_data.index[idx].hour)
            # state.append(self.pv_data.index[idx].minute)
        if "demand" in self.state_space:
            state += list(self.powergrid.res_bus["p_mw"].sort_index().to_numpy(copy=True))
            state += list(self.powergrid.res_bus["q_mvar"].sort_index().to_numpy(copy=True))
        if "pv" in self.state_space:
            state += list(self.powergrid.sgen["p_mw"].sort_index().to_numpy(copy=True))
        if "reactive" in self.state_space:
            state += list(self.powergrid.sgen["q_mvar"].sort_index().to_numpy(copy=True))
        if "vm_pu" in self.state_space:
            state += list(self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True))
        if "va_degree" in self.state_space:
            state += list(self.powergrid.res_bus["va_degree"].sort_index().to_numpy(copy=True))
        state = np.array(state)
        return state

    def get_obs(self):
        """return the obs for each agent in the power system
           the default obs: voltage, active power of generators, bus state, load active power, load reactive power
           each agent can only observe the state within the zone where it belongs
        """
        clusters = self._get_clusters_info()

        if self.args.mode == "distributed":
            obs_zone_dict = list()
            zone_list = list()
            self.obs_dim = 7
            obs_len_list = list()
            agent_index_in_obs = list()
            self.obs_bus_num = []
            for i in range(len(self.powergrid.sgen)):
                obs = list()
                zone_buses, zone, pv, q, sgen_bus, pv_flag = clusters[f"sgen{i}"]
                self.obs_bus_num.append(len(zone_buses))
                zone_list.append(zone)
                agent_index_in_obs.append(list(zone_buses.index).index(sgen_bus))

                if "date" in self.state_space:
                    idx = self.start_idx + self.steps - 1
                    obs.append(self.pv_data.index[idx].month)
                    # obs.append(self.pv_data.index[idx].day)
                    obs.append(self.pv_data.index[idx].weekday())
                    # obs.append(self.pv_data.index[idx].hour)
                    # obs.append(self.pv_data.index[idx].minute)

                if "demand" in self.state_space:
                    copy_zone_buses = copy.deepcopy(zone_buses)
                    copy_zone_buses.loc[sgen_bus, "p_mw"] -= pv
                    copy_zone_buses.loc[sgen_bus, "q_mvar"] -= q
                    obs += list(copy_zone_buses.loc[:, "p_mw"].to_numpy(copy=True))
                    obs += list(copy_zone_buses.loc[:, "q_mvar"].to_numpy(copy=True))
                if "vm_pu" in self.state_space:
                    obs += list(zone_buses.loc[:, "vm_pu"].to_numpy(copy=True))
                if "va_degree" in self.state_space:
                    # transform the voltage phase to radian
                    obs += list(zone_buses.loc[:, "va_degree"].to_numpy(copy=True) * np.pi / 180)
                pv_list = np.zeros(len(zone_buses))
                q_list = np.zeros(len(zone_buses))
                idx = list(zone_buses.index).index(sgen_bus)
                pv_list[idx] = pv
                q_list[idx] = q
                obs += list(pv_flag)
                obs += list(pv_list)
                obs += list(q_list)
                obs_zone_dict.append(np.array(obs).reshape(self.obs_dim, -1).transpose().reshape(-1))
                obs_len_list.append(len(obs))

            self.obs_bus_num = np.array(self.obs_bus_num)
            self.agent_index_in_obs = np.array(agent_index_in_obs)
            agents_obs = list()
            obs_max_len = max(obs_len_list)
            for obs in obs_zone_dict:
                pad_obs = np.concatenate( [obs, np.zeros(obs_max_len - obs.shape[0])], axis=0 )
                agents_obs.append(pad_obs)
        elif self.args.mode == "decentralised":
            obs_len_list = list()
            zone_obs_list = list()
            for i in range(self.n_agents):
                zone_buses, pv, q, sgen_buses = clusters[f"zone{i+1}"]
                obs = list()
                if "demand" in self.state_space:
                    copy_zone_buses = copy.deepcopy(zone_buses)
                    copy_zone_buses.loc[sgen_buses.to_numpy(copy=True), "p_mw"] -= pv.to_numpy(copy=True)
                    copy_zone_buses.loc[sgen_buses.to_numpy(copy=True), "q_mvar"] -= q.to_numpy(copy=True)
                    obs += list(copy_zone_buses.loc[:, "p_mw"].to_numpy(copy=True))
                    obs += list(copy_zone_buses.loc[:, "q_mvar"].to_numpy(copy=True))
                if "pv" in self.state_space:
                    obs += list(pv.to_numpy(copy=True))
                if "reactive" in self.state_space:
                    obs += list(q.to_numpy(copy=True))
                if "vm_pu" in self.state_space:
                    obs += list(zone_buses.loc[:, "vm_pu"].to_numpy(copy=True))
                if "va_degree" in self.state_space:
                    obs += list(zone_buses.loc[:, "va_degree"].to_numpy(copy=True) * np.pi / 180)
                obs = np.array(obs)
                zone_obs_list.append(obs)
                obs_len_list.append(obs.shape[0])
            agents_obs = []
            obs_max_len = max(obs_len_list)
            for obs_zone in zone_obs_list:
                pad_obs_zone = np.concatenate( [obs_zone, np.zeros(obs_max_len - obs_zone.shape[0])], axis=0 )
                agents_obs.append(pad_obs_zone)
        elif self.args.mode == 'centralised':
            agents_obs = [self.get_state()]
        if self.history > 1:
            agents_obs_ = []
            for i, obs in enumerate(agents_obs):
                if len(self.obs_history[i]) >= self.history - 1:
                    obs_ = np.concatenate(self.obs_history[i][-self.history+1:]+[obs], axis=0)
                else:
                    zeros = [np.zeros_like(obs)] * ( self.history - len(self.obs_history[i]) - 1 )
                    obs_ = self.obs_history[i] + [obs]
                    obs_ = zeros + obs_
                    obs_ = np.concatenate(obs_, axis=0)
                agents_obs_.append(copy.deepcopy(obs_))
                self.obs_history[i].append(copy.deepcopy(obs))
            agents_obs = agents_obs_

        return agents_obs

    def get_obs_agent(self, agent_id):
        """return observation for agent_id
        """
        agents_obs = self.get_obs()
        return agents_obs[agent_id]

    def get_obs_size(self):
        """return the observation size
        """
        return self.obs_size

    def get_obs_bus_num(self):
        return self.obs_bus_num

    def get_obs_dim(self):
        return self.obs_dim

    def get_state_size(self):
        """return the state size
        """
        return self.state_size

    def get_obs_position_list(self):
        return self.obs_position_list

    def get_action(self):
        """return the action according to a uniform distribution over [action_lower, action_upper)
        """
        rand_action = self.np_random.uniform(
            low=self.action_space.low,
            high=self.action_space.high,
            size=self.powergrid.sgen["q_mvar"].values.shape,
        )
        # rand_action = np.zeros(self.powergrid.sgen["q_mvar"].values.shape)
        return rand_action

    def get_total_actions(self):
        """return the total number of actions an agent could ever take
        """
        return self.n_actions

    def get_avail_actions(self):
        """return available actions for all agents
        """
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_actions.append(self.get_avail_agent_actions(agent_id))
        return np.expand_dims(np.array(avail_actions), axis=0)

    def get_avail_agent_actions(self, agent_id):
        """ return the available actions for agent_id
        """
        if self.args.mode == "distributed":
            return [1]
        elif self.args.mode == "decentralised":
            avail_actions = np.zeros(self.n_actions)
            zone_sgens = self.base_powergrid.sgen.loc[self.base_powergrid.sgen["name"] == f"zone{agent_id+1}"]
            avail_actions[zone_sgens.index] = 1
            return avail_actions
        elif self.args.mode == "centralised":
            return [1 for _ in range(self.n_actions)]

    def get_num_of_buses(self):
        return len(self.base_powergrid.bus)

    def get_num_of_agents(self):
        """return the number of agents
        """
        return self.n_agents

    def get_num_of_regions(self):
        return len(self.region)

    def _get_voltage(self):
        return self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)

    def _create_basenet(self, base_net):
        """initilization of power grid
        set the pandapower net to use
        """
        if base_net is None:
            raise Exception("Please provide a base_net configured as pandapower format.")
        else:
            return base_net

    def _select_start_hour(self):
        """select start hour for an episode
        """
        return self.np_random.choice(24)

    def _select_start_interval(self):
        """select start interval for an episode
        """
        return self.np_random.choice(60 // self.time_delta)

    def _select_start_day(self):
        """select start day (date) for an episode
        """
        pv_data = self.pv_data
        pv_days = (pv_data.index[-1] - pv_data.index[0]).days
        self.time_delta = (pv_data.index[1] - pv_data.index[0]).seconds // 60
        episode_days = ( self.episode_limit // (24 * (60 // self.time_delta) ) ) + 1  # margin
        return self.np_random.choice(pv_days - episode_days)

    def _select_summer_start_day(self):
        pv_data = self.pv_data
        self.time_delta = (pv_data.index[1] - pv_data.index[0]).seconds // 60
        year = self.np_random.randint(2012, 2015)
        month = self.np_random.randint(5, 9)
        day = self.np_random.randint(1, 31)
        idx = (datetime(year,month,day) - datetime(2012,1,1)).days
        return idx

    def _select_winter_start_day(self):
        pv_data = self.pv_data
        self.time_delta = (pv_data.index[1] - pv_data.index[0]).seconds // 60
        year = self.np_random.randint(2012, 2015)
        month = self.np_random.randint(10, 14) % 12 + 1
        max_day = {11: 30,
                   12: 30 if year==2014 else 31,
                   1: 31,
                   2: 29 if year==2012 else 28}
        day = self.np_random.randint(1, max_day[month] + 1)
        idx = (datetime(year,month,day) - datetime(2012,1,1)).days
        return idx

    def _load_network(self):
        """load network
        """
        network_path = os.path.join(self.data_path, 'model.p')
        try:
            base_net = pp.from_pickle(network_path)
        except KeyError as exc:
            # Older case322 pandapower pickle files miss the `sgen.type`
            # column required by newer pandapower convert_format().
            if exc.args != ("type",):
                raise
            base_net = pp.from_pickle(network_path, convert=False)
            base_net = self._patch_legacy_pandapower_net(base_net)
            convert_format(base_net)
        return self._create_basenet(base_net)

    def _patch_legacy_pandapower_net(self, net):
        if not hasattr(net, "sgen") or net.sgen is None:
            return net
        sgen = net.sgen
        if "type" not in sgen.columns:
            sgen.loc[:, "type"] = "sgen"
        else:
            sgen.loc[:, "type"] = sgen["type"].fillna("sgen")
        if "current_source" not in sgen.columns:
            sgen.loc[:, "current_source"] = sgen["type"].apply(
                lambda value: False if value == "motor" else True
            )
        return net

    def _load_pv_data(self):
        """load pv data
        the sensor frequency is set to 3 or 15 mins as default
        """
        pv_path = os.path.join(self.data_path, 'pv_active.csv')
        pv = pd.read_csv(pv_path, index_col=None)
        pv.index = pd.to_datetime(pv.iloc[:, 0])
        pv.index.name = 'time'
        pv = pv.iloc[::1, 1:] * self.args.pv_scale
        return pv

    def _load_active_demand_data(self):
        """load active demand data
        the sensor frequency is set to 3 or 15 mins as default
        """
        demand_path = os.path.join(self.data_path, 'load_active.csv')
        demand = pd.read_csv(demand_path, index_col=None)
        demand.index = pd.to_datetime(demand.iloc[:, 0])
        demand.index.name = 'time'
        demand = demand.iloc[::1, 1:] * self.args.demand_scale
        return demand

    def _load_reactive_demand_data(self):
        """load reactive demand data
        the sensor frequency is set to 3 min as default
        """
        demand_path = os.path.join(self.data_path, 'load_reactive.csv')
        demand = pd.read_csv(demand_path, index_col=None)
        demand.index = pd.to_datetime(demand.iloc[:, 0])
        demand.index.name = 'time'
        demand = demand.iloc[::1, 1:] * self.args.demand_scale
        return demand

    def _get_episode_pv_history(self):
        """return the pv history in an episode
        """
        episode_length = self.episode_limit
        history = self.history
        start = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)
        nr_intervals = episode_length + history + 1  # margin of 1
        episode_pv_history = self.pv_data[start:start + nr_intervals].values
        return episode_pv_history

    def _get_episode_active_demand_history(self):
        """return the active power histories for all loads in an episode
        """
        episode_length = self.episode_limit
        history = self.history
        start = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)
        nr_intervals = episode_length + history + 1  # margin of 1
        episode_demand_history = self.active_demand_data[start:start + nr_intervals].values
        return episode_demand_history

    def _get_episode_reactive_demand_history(self):
        """return the reactive power histories for all loads in an episode
        """
        episode_length = self.episode_limit
        history = self.history
        start = self._episode_start_interval + self._episode_start_hour * (60 // self.time_delta) + self._episode_start_day * 24 * (60 // self.time_delta)
        nr_intervals = episode_length + history + 1  # margin of 1
        episode_demand_history = self.reactive_demand_data[start:start + nr_intervals].values
        return episode_demand_history

    def _get_pv_history(self):
        """returns pv history
        """
        t = self.steps
        history = self.history
        return self.pv_histories[t:t+history, :]

    def _get_active_demand_history(self):
        """return the history demand
        """
        t = self.steps
        history = self.history
        return self.active_demand_histories[t:t+history, :]

    def _get_reactive_demand_history(self):
        """return the history demand
        """
        t = self.steps
        history = self.history
        return self.reactive_demand_histories[t:t+history, :]

    def _set_demand_and_pv(self, add_noise=True):
        """optionally update the demand and pv production according to the histories with some i.i.d. gaussian noise
        """
        pv = copy.copy(self._get_pv_history()[0, :])

        # add uncertainty to pv data with unit truncated gaussian (only positive accepted)
        if add_noise:
            pv += self.pv_std * np.abs(self.np_random.randn(*pv.shape))
        active_demand = copy.copy(self._get_active_demand_history()[0, :])

        # add uncertainty to active power of demand data with unit truncated gaussian (only positive accepted)
        if add_noise:
            active_demand += self.active_demand_std * np.abs(self.np_random.randn(*active_demand.shape))
        reactive_demand = copy.copy(self._get_reactive_demand_history()[0, :])

        # add uncertainty to reactive power of demand data with unit truncated gaussian (only positive accepted)
        if add_noise:
            reactive_demand += self.reactive_demand_std * np.abs(self.np_random.randn(*reactive_demand.shape))

        # update the record in the pandapower
        self.powergrid.sgen["p_mw"] = pv
        self.powergrid.load["p_mw"] = active_demand
        self.powergrid.load["q_mvar"] = reactive_demand

    def _set_reactive_power_boundary(self):
        """set the boundary of reactive power
        """
        self.factor = 1.2
        self.p_max = self.pv_data.to_numpy(copy=True).max(axis=0)
        self.s_max = self.factor * self.p_max
        print (f"This is the s_max: \n{self.s_max}")

    def _get_clusters_info(self):
        """return the clusters of info
        the clusters info is divided by predefined zone
        distributed: each zone is equipped with several PV generators and each PV generator is an agent
        decentralised: each zone is controlled by an agent and each agent may have variant number of actions
        """
        clusters = dict()
        if self.args.mode == "distributed":
            for i in range(len(self.powergrid.sgen)):
                zone = self.powergrid.sgen["name"][i]
                sgen_bus = self.powergrid.sgen["bus"][i]
                pv = self.powergrid.sgen["p_mw"][i]
                q = self.powergrid.sgen["q_mvar"][i]
                zone_res_buses = self.powergrid.res_bus.sort_index().loc[self.powergrid.bus["zone"]==zone]
                pv_flag = [idx in list(self.powergrid.sgen['bus']) for idx in zone_res_buses.index]
                clusters[f"sgen{i}"] = (zone_res_buses, zone, pv, q, sgen_bus, pv_flag)
        elif self.args.mode == "decentralised":
            for i in range(self.n_agents):
                zone_res_buses = self.powergrid.res_bus.sort_index().loc[self.powergrid.bus["zone"]==f"zone{i+1}"]
                sgen_res_buses = self.powergrid.sgen["bus"].loc[self.powergrid.sgen["name"] == f"zone{i+1}"]
                pv = self.powergrid.sgen["p_mw"].loc[self.powergrid.sgen["name"] == f"zone{i+1}"]
                q = self.powergrid.sgen["q_mvar"].loc[self.powergrid.sgen["name"] == f"zone{i+1}"]
                clusters[f"zone{i+1}"] = (zone_res_buses, pv, q, sgen_res_buses)
        elif self.args.mode == "centralised":
            pass
        return clusters

    def _take_action(self, actions):
        """take the control variables
        the control variables we consider are the exact reactive power
        of each distributed generator
        """
        self.now_q = self._clip_reactive_power(actions, self.powergrid.sgen["p_mw"])
        self.powergrid.sgen["q_mvar"] = self.now_q

        # solve power flow to get the latest voltage with new reactive power and old deamnd and PV active power
        try:
            pp.runpp(self.powergrid)
            return True
        except ppException:
            print ("The power flow for the reactive power penetration cannot be solved.")
            print (f"This is the pv: \n{self.powergrid.sgen['p_mw']}")
            print (f"This is the q: \n{self.powergrid.sgen['q_mvar']}")
            print (f"This is the active demand: \n{self.powergrid.load['p_mw']}")
            print (f"This is the reactive demand: \n{self.powergrid.load['q_mvar']}")
            print (f"This is the res_bus: \n{self.powergrid.res_bus}")
            return False

    def _clip_reactive_power(self, reactive_actions, active_power):
        """clip the reactive power to the hard safety range
        """
        reactive_power_constraint = np.sqrt(self.s_max**2 - active_power**2)
        return reactive_power_constraint * reactive_actions

    def get_q_divide_a_coff(self):
        active_power = self.powergrid.sgen["p_mw"]
        return np.sqrt(self.s_max**2 - active_power**2)

    def _calc_reward(self, info={}):
        """reward function
        consider 5 possible choices on voltage barrier functions:
            l1
            l2
            courant_beltrami
            bowl
            bump
        """
        # percentage of voltage out of control
        v = self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)
        percent_of_v_out_of_control = ( np.sum(v < self.v_lower) + np.sum(v > self.v_upper) ) / v.shape[0]
        info["percentage_of_v_out_of_control"] = percent_of_v_out_of_control
        info["percentage_of_lower_than_lower_v"] = np.sum(v < self.v_lower) / v.shape[0]
        info["percentage_of_higher_than_upper_v"] = np.sum(v > self.v_upper) / v.shape[0]
        info["totally_controllable_ratio"] = 0. if percent_of_v_out_of_control > 1e-3 else 1.

        out_of_control = []
        for zone in self.region:
            if zone == 'all':
                out_of_control.append(percent_of_v_out_of_control)
            else:
                zone_v = self.powergrid.res_bus["vm_pu"][self.powergrid.bus['zone'] == zone].to_numpy(copy=True)
                out_of_control.append(( np.sum(zone_v < self.v_lower) + np.sum(zone_v > self.v_upper) ) / zone_v.shape[0])

        info["percentage_of_v_out_of_control_region"] = np.array(out_of_control)

        out_of_control = []
        for i in range(self.n_agents):
            zone = self.base_powergrid.sgen['name'][i]
            zone_v = self.powergrid.res_bus["vm_pu"][self.powergrid.bus['zone'] == zone].to_numpy(copy=True)
            out_of_control.append(( np.sum(zone_v < self.v_lower) + np.sum(zone_v > self.v_upper) ) / zone_v.shape[0])
        info["percentage_of_v_out_of_control_agent"] = np.array(out_of_control)

        # voltage violation
        v_ref = 0.5 * (self.v_lower + self.v_upper)
        info["average_voltage_deviation"] = np.mean( np.abs( v - v_ref ) )
        info["average_voltage"] = np.mean(v)
        info["max_voltage_drop_deviation"] = np.max( (v < self.v_lower) * (self.v_lower - v) )
        info["max_voltage_rise_deviation"] = np.max( (v > self.v_upper) * (v - self.v_upper) )

        # line loss
        line_loss = np.sum(self.powergrid.res_line["pl_mw"])
        avg_line_loss = np.mean(self.powergrid.res_line["pl_mw"])
        info["total_line_loss"] = line_loss

        # reactive power (q) loss
        q = self.powergrid.res_sgen["q_mvar"].sort_index().to_numpy(copy=True)
        if self.independ_reward:
            q_loss = np.abs(q)
        else:
            q_loss = np.mean(np.abs(q))
        info["q_loss"] = np.mean(q_loss)

        # reward function
        ## voltage barrier function
        if self.independ_reward:
            v_loss = self.voltage_barrier.step(v)[self.pv_index] * self.voltage_weight
        else:
            v_loss = np.mean(self.voltage_barrier.step(v)) * self.voltage_weight
        ## add soft constraint for line or q
        if self.line_weight != None:
            loss = avg_line_loss * self.line_weight + v_loss
        elif self.q_weight != None:
            loss = q_loss * self.q_weight + v_loss
        else:
            raise NotImplementedError("Please at least give one weight, either q_weight or line_weight.")
        reward = -loss
        if self.total_voltage_weight != None:
            reward += self.total_voltage_weight * info["totally_controllable_ratio"]
        # record destroy
        info["destroy"] = 0.0

        return reward, info
    def _get_res_bus_v(self):
        v = self.powergrid.res_bus["vm_pu"].sort_index().to_numpy(copy=True)
        return v

    def _get_res_bus_active(self):
        active = self.powergrid.res_bus["p_mw"].sort_index().to_numpy(copy=True)
        return active

    def _get_res_bus_reactive(self):
        reactive = self.powergrid.res_bus["q_mvar"].sort_index().to_numpy(copy=True)
        return reactive

    def _get_res_line_loss(self):
        line_loss = self.powergrid.res_line["pl_mw"].sort_index().to_numpy(copy=True)
        return line_loss

    def _get_sgen_active(self):
        active = self.powergrid.sgen["p_mw"].to_numpy(copy=True)
        return active

    def _get_sgen_reactive(self):
        reactive = self.powergrid.sgen["q_mvar"].to_numpy(copy=True)
        return reactive

    def _init_render(self):
        from .rendering_voltage_control_env import Viewer
        self.viewer = Viewer()
        self._rendering_initialized = True

    def render(self, mode="human"):
        if not self._rendering_initialized:
            self._init_render()
        return self.viewer.render(self, return_rgb_array=(mode == "rgb_array"))

    def res_pf_plot(self):
        if not os.path.exists("environments/var_voltage_control/plot_save"):
            os.mkdir("environments/var_voltage_control/plot_save")

        fig = pf_res_plotly(self.powergrid,
                            aspectratio=(1.0, 1.0),
                            filename="environments/var_voltage_control/plot_save/pf_res_plot.html",
                            auto_open=False,
                            climits_volt=(0.9, 1.1),
                            line_width=5,
                            bus_size=12,
                            climits_load=(0, 100),
                            cpos_load=1.1,
                            cpos_volt=1.0
                        )
        fig.write_image("environments/var_voltage_control/plot_save/pf_res_plot.jpeg")

    # for cost (not used)
    def _cal_mask(self):
        common = ['all','main']
        block = []
        block.append(common+['zone'+str(i) for i in range(1,10)])
        block.append(common+['zone'+str(i) for i in range(10,16)])
        block.append(common+['zone'+str(i) for i in range(16,23)])
        if len(self.base_powergrid.bus) == 322:
            self.mask = np.zeros((self.n_agents,len(self.region)))
            for i in range(self.n_agents):
                zone = self.base_powergrid.sgen['name'][i]
                for name in block:
                    if zone in name:
                        idx = [self.region[i] in name for i in range(len(self.region))]
                        # idx = [self.region[i] == 'all' for i in range(len(self.region))]
                        self.mask[i] = np.logical_or(self.mask[i], idx)
        else:
            self.mask = np.ones((self.n_agents,len(self.region)))
        self.mask = np.ones((self.n_agents,len(self.region)))

    def _cal_adj_matrix(self):
        obs_bus_num = np.max(self.obs_bus_num)
        self.adj = list()
        for region in self.region:
            if region == 'main' or region == 'all':
                continue
            adj = np.zeros((obs_bus_num,obs_bus_num))
            region_index = self.base_powergrid.bus.index[self.base_powergrid.bus.zone == region]
            for i,start_index in enumerate(region_index):
                dist = top.calc_distance_to_bus(self.base_powergrid, start_index, weight=None)
                dist_index = dist.index[dist <= self.args.dis_threshold]
                for j,end_index in enumerate(region_index):
                    if end_index in dist_index:
                        adj[i][j]=1
            self.adj.append(adj)


    def get_constraint_mask(self):
        return self.mask

    def get_agent2region(self):
        region = list(self.region)
        return np.array([region.index(zone_name)-1 for zone_name in self.base_powergrid.sgen['name']])

    def get_agent_index_in_obs(self):
        return self.agent_index_in_obs

    def get_region_adj(self):
        return self.adj

    def _get_agent_buses(self):
        return self.base_powergrid.sgen["bus"].sort_index().to_numpy(copy=True)

    def _apply_snapshot_to_powergrid(self, powergrid, snapshot_index, reactive_reference="zero"):
        powergrid.sgen["p_mw"] = self.pv_data.iloc[snapshot_index].to_numpy(copy=True)
        powergrid.load["p_mw"] = self.active_demand_data.iloc[snapshot_index].to_numpy(copy=True)
        powergrid.load["q_mvar"] = self.reactive_demand_data.iloc[snapshot_index].to_numpy(copy=True)
        if reactive_reference == "zero":
            powergrid.sgen["q_mvar"] = np.zeros(len(powergrid.sgen), dtype=np.float32)
        elif reactive_reference == "base":
            powergrid.sgen["q_mvar"] = self.base_powergrid.sgen["q_mvar"].to_numpy(copy=True)
        else:
            raise ValueError(f"Unsupported reactive_reference: {reactive_reference}")

    def _compute_agent_sensitivity_matrix(self, powergrid):
        try:
            pp.runpp(powergrid)
        except ppException as exc:
            raise RuntimeError("Power flow failed while building GAMARL sensitivity graph.") from exc

        internal = powergrid._ppc["internal"]
        jacobian = internal["J"]
        jacobian = jacobian.toarray() if hasattr(jacobian, "toarray") else np.asarray(jacobian)
        pq_buses = np.asarray(internal["pq"], dtype=np.int64)
        pv_buses = np.asarray(internal["pv"], dtype=np.int64)
        theta_dim = len(pq_buses) + len(pv_buses)
        jacobian_inv = np.linalg.inv(jacobian)
        vm_q_sensitivity = jacobian_inv[theta_dim:, theta_dim:]

        bus_lookup = powergrid._pd2ppc_lookups["bus"]
        agent_buses = self._get_agent_buses()
        agent_ppc_buses = np.asarray(bus_lookup[agent_buses], dtype=np.int64)
        agent_positions = [int(np.where(pq_buses == bus)[0][0]) for bus in agent_ppc_buses]
        sensitivity = np.abs(vm_q_sensitivity[np.ix_(agent_positions, agent_positions)])
        return sensitivity.astype(np.float32)

    def _build_agent_electrical_distance_matrix(self, distance_metric="z_pu_magnitude"):
        graph = nx.Graph()
        base_mva = float(self.base_powergrid.sn_mva)
        for bus_idx in self.base_powergrid.bus.index.to_numpy(copy=True):
            graph.add_node(int(bus_idx))

        for _, line in self.base_powergrid.line.iterrows():
            from_bus = int(line["from_bus"])
            to_bus = int(line["to_bus"])
            length_km = float(line["length_km"])
            resistance = float(line["r_ohm_per_km"])
            reactance = float(line["x_ohm_per_km"])
            impedance_ohm = length_km * math.hypot(resistance, reactance)
            if distance_metric == "z_ohm_magnitude":
                weight = impedance_ohm
            elif distance_metric == "z_pu_magnitude":
                vn_kv = float(self.base_powergrid.bus.loc[from_bus, "vn_kv"])
                z_base = (vn_kv ** 2) / base_mva
                weight = impedance_ohm / z_base
            else:
                raise ValueError(f"Unsupported distance_metric: {distance_metric}")
            graph.add_edge(from_bus, to_bus, weight=weight)

        agent_buses = self._get_agent_buses()
        num_agents = len(agent_buses)
        electrical_distance = np.zeros((num_agents, num_agents), dtype=np.float32)
        for i, src_bus in enumerate(agent_buses):
            for j, dst_bus in enumerate(agent_buses):
                if i == j:
                    continue
                electrical_distance[i, j] = nx.shortest_path_length(
                    graph, source=int(src_bus), target=int(dst_bus), weight="weight"
                )
        return electrical_distance

    def build_critic_graph(self, config, recompute=False):
        if isinstance(config, dict):
            config = convert(config)

        tau = float(getattr(config, "sensitivity_tau", 0.01))
        num_samples = int(getattr(config, "critic_graph_num_samples", 1))
        graph_method = getattr(config, "critic_graph_method", "jacobian")
        reactive_reference = getattr(config, "critic_graph_q_reference", "zero")
        distance_metric = getattr(config, "electrical_distance_metric", "z_pu_magnitude")
        use_cache = bool(getattr(config, "critic_graph_use_cache", True))
        signature = (tau, num_samples, graph_method, reactive_reference, distance_metric)
        if use_cache and (not recompute) and self._critic_graph_cache is not None and signature == self._critic_graph_signature:
            return self._critic_graph_cache

        if graph_method != "jacobian":
            raise ValueError(f"Unsupported critic_graph_method: {graph_method}")

        sensitivities = []
        if num_samples <= 1:
            powergrid = copy.deepcopy(self.base_powergrid)
            sensitivities.append(self._compute_agent_sensitivity_matrix(powergrid))
        else:
            sample_indices = np.linspace(0, len(self.pv_data) - 1, num_samples, dtype=np.int64)
            for snapshot_index in sample_indices:
                powergrid = copy.deepcopy(self.base_powergrid)
                self._apply_snapshot_to_powergrid(powergrid, int(snapshot_index), reactive_reference=reactive_reference)
                try:
                    sensitivities.append(self._compute_agent_sensitivity_matrix(powergrid))
                except RuntimeError:
                    continue
        if not sensitivities:
            raise RuntimeError("Failed to build GAMARL sensitivity graph from any valid power-flow snapshot.")

        sensitivity_matrix = np.mean(np.stack(sensitivities, axis=0), axis=0).astype(np.float32)
        electrical_distance = self._build_agent_electrical_distance_matrix(distance_metric=distance_metric)
        graph = build_sensitivity_graph(sensitivity_matrix, electrical_distance, tau)
        graph.update(
            {
                "sensitivity_matrix": sensitivity_matrix,
                "electrical_distance_matrix": electrical_distance.astype(np.float32),
                "agent_buses": self._get_agent_buses().astype(np.int64),
                "sensitivity_tau": tau,
                "critic_graph_source": "jacobian_sensitivity_topology",
                "critic_graph_method": graph_method,
                "critic_graph_num_samples": num_samples,
                "electrical_distance_metric": distance_metric,
            }
        )
        self._critic_graph_cache = graph
        self._critic_graph_signature = signature
        return graph
