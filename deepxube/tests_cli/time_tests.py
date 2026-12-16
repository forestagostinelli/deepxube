from typing import List, Tuple, Optional, cast

import torch
from torch import Tensor
import torch.nn as nn
from torch.multiprocessing import Queue, get_context

from deepxube.base.domain import (Domain, ActsEnum, StartGoalWalkable, State, Goal, Action, NodesLabelsSampleable, EdgesLabelsSampleable,
                                  EdgesLabelsSampleableAll, NodesLabelable, EdgesLabelable)
from deepxube.pytorch.nnet_utils import NNetPar
from deepxube.base.nnet import PolicyNNet
from deepxube.base.pathfind_fns import PolicyFn, HeurNNetPar, HeurVNNetPar, HeurQNNetPar, PolicyNNetPar, DeepXubeNNetPar
from deepxube.pytorch.nnet_utils import NNetCallable
from deepxube.pytorch import nnet_utils
from deepxube.utils.misc_utils import flatten
from deepxube.utils.timing_utils import Times
import numpy as np
from numpy.typing import NDArray

import time


def data_runner(queue1: Queue, queue2: Queue) -> None:
    while True:
        the = queue1.get()
        if the is None:
            break
        queue2.put(the)


def test_env(env: Domain, num_states: int, step_min: int, step_max: int) -> Tuple[List[State], List[Goal], List[Action]]:
    print("---Testing basic environment methods---")
    # get data
    start_time = time.time()
    sg_times: Times = Times()
    num_steps_l: List[int] = np.asarray(np.random.randint(step_min, step_max + 1, size=num_states)).tolist()
    states, goals = env.sample_problem_instances(num_steps_l, times=sg_times)
    assert len(states) == len(goals), f"state({len(states)}) and goal({len(goals)}) pairs not same length"

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(sg_times.get_time_str(decplace=16))
    print("Generated %i start/goal states in %s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))

    # get state action
    start_time = time.time()
    actions: List[Action] = env.sample_state_action(states)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print("Got %i random actions in %s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))

    # next state
    start_time = time.time()
    env.next_state(states, actions)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print("Got %i next states in %s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))

    # is_solved
    start_time = time.time()
    is_solved_l: List[bool] = env.is_solved(states, goals)
    per_solved: float = 100.0 * float(np.mean(is_solved_l))
    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(f"Computed is_solved for {len(states)} states ({per_solved:.2f}% solved) in {elapsed_time} seconds "
          f"({states_per_sec:.2f}/second)")

    # next state
    start_time = time.time()
    states_next: List[State] = env.sample_next_state(states)[0]

    elapsed_time = time.time() - start_time
    states_per_sec = len(states_next) / elapsed_time
    print("Got %i random next states in %s seconds (%.2f/second)" % (len(states_next), elapsed_time, states_per_sec))

    # multiprocessing
    print("\n---Testing Multiprocessing---")
    start_time = time.time()
    ctx = get_context("spawn")
    queue1: Queue = ctx.Queue()
    queue2: Queue = ctx.Queue()
    proc = ctx.Process(target=data_runner, args=(queue1, queue2))
    proc.daemon = True
    proc.start()
    print("Process start time: %.2f" % (time.time() - start_time))

    start_time = time.time()
    queue1.put(env)
    print("Environment send time: %s" % (time.time() - start_time))

    start_time = time.time()
    queue2.get()
    print("Environment get time: %s" % (time.time() - start_time))

    start_time = time.time()
    queue1.put(None)
    proc.join()
    print("Process join time: %.2f" % (time.time() - start_time))

    return states, goals, actions


def test_envstartgoalrw(env: StartGoalWalkable, num_states: int) -> None:
    print("\n---Testing StartGoalWalkable---")
    # generate start/goal states
    start_time = time.time()
    states: List[State] = env.sample_start_states(num_states)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print("Generated %i start states in %s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))


def test_envenumerableacts(env: ActsEnum, states: List[State]) -> None:
    print("\n---Testing ActsEnum---")
    torch.set_num_threads(1)

    # expand
    start_time = time.time()
    states_exp, _, tcs = env.expand(states)
    ave_next_states: float = float(np.mean([len(x) for x in states_exp]))
    ave_tc: float = float(np.mean(flatten(tcs)[0]))

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(f"Expanded %i states, mean #next/tc: ({ave_next_states:.2f}/{ave_tc:.2f}), "
          f"in %s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))


def test_nodeslabelssampleable(domain: NodesLabelsSampleable, num_states: int, step_min: int, step_max: int) -> None:
    print("\n---Testing NodesLabelsSampleable---")
    torch.set_num_threads(1)

    # expand
    start_time = time.time()
    steps: List[int] = np.asarray(np.random.randint(step_min, step_max + 1, size=num_states)).tolist()
    states, goals, ctxs, labels = domain.samp_nodes_and_labels(steps)
    assert len(states) == len(goals) == len(ctxs) == len(labels)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(f"Sampled {len(states)} labeled nodes in %s seconds (%.2f/second)" % (elapsed_time, states_per_sec))


def test_edgeslabelssampleable(domain: EdgesLabelsSampleable, num_states: int, step_min: int, step_max: int) -> None:
    print("\n---Testing EdgesLabelsSampleable---")
    torch.set_num_threads(1)

    # expand
    start_time = time.time()
    steps: List[int] = np.asarray(np.random.randint(step_min, step_max + 1, size=num_states)).tolist()
    states, goals, actions, ctxs, labels = domain.samp_edges_and_labels(steps)
    assert len(states) == len(goals) == len(actions) == len(ctxs) == len(labels)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(f"Sampled {len(states)} labeled edges in %s seconds (%.2f/second)" % (elapsed_time, states_per_sec))


def test_edgeslabelssampleable_all(domain: EdgesLabelsSampleableAll, num_states: int, step_min: int, step_max: int) -> None:
    print("\n---Testing EdgesLabelsSampleableAll---")
    torch.set_num_threads(1)

    # expand
    start_time = time.time()
    steps: List[int] = np.asarray(np.random.randint(step_min, step_max + 1, size=num_states)).tolist()
    states, goals, ctxs, labels = domain.samp_edges_and_labels_all(steps)
    assert len(states) == len(goals) == len(ctxs) == len(labels)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(f"Sampled {len(states)} sets of labeled edges in %s seconds (%.2f/second)" % (elapsed_time, states_per_sec))


def test_nodeslabelable(domain: NodesLabelable, states: List[State], goals: List[Goal]) -> None:
    print("\n---Testing NodesLabelable---")
    torch.set_num_threads(1)

    # expand
    start_time = time.time()
    labels: List[float] = domain.label_nodes(states, goals, [None] * len(states))
    assert len(states) == len(goals) == len(labels)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(f"Labeled {len(states)} nodes, mean/min/max(std): {np.mean(labels):.2f}/{np.min(labels):.2f}/{np.max(labels):.2f}({np.std(labels):.2f}), "
          f"in %s seconds (%.2f/second)" % (elapsed_time, states_per_sec))


def test_edgeslabelable(domain: EdgesLabelable, states: List[State], goals: List[Goal], actions: List[Action]) -> None:
    print("\n---Testing EdgesLabelable---")
    torch.set_num_threads(1)

    # expand
    start_time = time.time()
    labels: List[float] = domain.label_edges(states, goals, actions, [None] * len(states))
    assert len(states) == len(goals) == len(actions) == len(labels)

    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print(f"Labeled {len(states)} edges, mean/min/max(std): {np.mean(labels):.2f}/{np.min(labels):.2f}/{np.max(labels):.2f}({np.std(labels):.2f}), "
          f"in %s seconds (%.2f/second)" % (elapsed_time, states_per_sec))


def init_nnet(nnet_par: NNetPar) -> Tuple[nn.Module, torch.device]:
    on_gpu: bool
    device: torch.device
    device, devices, on_gpu = nnet_utils.get_device()
    print("device: %s, devices: %s, on_gpu: %s" % (device, devices, on_gpu))

    nnet: nn.Module = nnet_par.get_nnet()
    nnet.to(device)
    if on_gpu:
        nnet = nn.DataParallel(nnet)

    num_trainable = sum(p.numel() for p in nnet.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {format(num_trainable, ',')}")

    return nnet, device


def heur_fn_out(heur_nnet: HeurNNetPar, heur_fn: NNetCallable, states: List[State], goals: List[Goal],
                actions: List[Action]) -> None:
    if isinstance(heur_nnet, HeurVNNetPar):
        heur_fn(states, goals, [None for _ in states])
    elif isinstance(heur_nnet, HeurQNNetPar):
        heur_fn(states, goals, [[action] for action in actions], [None for _ in states])
    else:
        raise ValueError(f"Unknown heur fn class {heur_fn}")


def test_heur_nnet_par(heur_nnet_par: HeurNNetPar, states: List[State], goals: List[Goal], actions: List[Action]) -> None:
    # nnet format
    start_time = time.time()
    if isinstance(heur_nnet_par, HeurVNNetPar):
        heur_nnet_par.process_inputs(states, goals, [None for _ in states])
    elif isinstance(heur_nnet_par, HeurQNNetPar):
        heur_nnet_par.process_inputs(states, goals, [[action] for action in actions], [None for _ in states])
    else:
        raise ValueError(f"Unknown heur nnet class {heur_nnet_par}")
    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print("Converted %i states and goals to nnet format in "
          "%s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))

    # initialize nnet
    nnet, device = init_nnet(heur_nnet_par)
    print("")
    heur_fn: NNetCallable = heur_nnet_par.get_nnet_fn(nnet, None, device)
    heur_fn_out(heur_nnet_par, heur_fn, states, goals, actions)

    # nnet heuristic
    start_time = time.time()
    heur_fn_out(heur_nnet_par, heur_fn, states, goals, actions)

    nnet_time = time.time() - start_time
    states_per_sec = len(states) / nnet_time
    print("Computed heuristic for %i states in %s seconds (%.2f/second)" % (len(states), nnet_time, states_per_sec))

    # if heur_nnet_par.get_nnet_input().uses_context():
    #    print("")


def test_policy_nnet_par(policy_nnet_par: PolicyNNetPar, states: List[State], goals: List[Goal], actions: List[Action]) -> None:
    # nnet format
    start_time = time.time()
    train_data_np: List[NDArray] = policy_nnet_par.to_np_train(states, goals, actions, [None for _ in states])
    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print("Converted %i states, goals, actions for training to nnet format in "
          "%s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))

    # initialize nnet
    nnet_ret, device = init_nnet(policy_nnet_par)
    nnet: PolicyNNet = cast(PolicyNNet, nnet_ret)
    print("")

    # train fprop
    train_data: List[Tensor] = nnet_utils.to_pytorch_input(train_data_np, device)
    nnet.train()
    nnet(train_data)

    start_time = time.time()
    nnet(train_data)
    nnet_train_out_time = time.time() - start_time
    states_per_sec = len(states) / nnet_train_out_time
    print("Computed policy output for training for %i states in %s seconds (%.2f/second)" % (len(states), nnet_train_out_time, states_per_sec))

    start_time = time.time()
    nnet.eval()
    policy_nnet_par.process_inputs(states, goals, [None for _ in states])
    elapsed_time = time.time() - start_time
    states_per_sec = len(states) / elapsed_time
    print("Converted %i states, goals for sampling to nnet format in "
          "%s seconds (%.2f/second)" % (len(states), elapsed_time, states_per_sec))

    policy_fn: PolicyFn = policy_nnet_par.get_nnet_fn(nnet, None, device)

    policy_fn(states, goals, [None for _ in states])

    # nnet heuristic
    start_time = time.time()
    policy_fn(states, goals, [None for _ in states])

    nnet_time = time.time() - start_time
    states_per_sec = len(states) / nnet_time
    print("Computed policy for %i states in %s seconds (%.2f/second)" % (len(states), nnet_time, states_per_sec))


def time_test(domain: Domain, dx_nnet_par_l: Optional[List[DeepXubeNNetPar]], num_states: int, step_min: int, step_max: int) -> None:
    states, goals, actions = test_env(domain, num_states, step_min, step_max)
    if isinstance(domain, StartGoalWalkable):
        test_envstartgoalrw(domain, num_states)
    if isinstance(domain, ActsEnum):
        test_envenumerableacts(domain, states)
    if isinstance(domain, NodesLabelsSampleable):
        test_nodeslabelssampleable(domain, num_states, step_min, step_max)
    if isinstance(domain, EdgesLabelsSampleable):
        test_edgeslabelssampleable(domain, num_states, step_min, step_max)
    if isinstance(domain, EdgesLabelsSampleableAll):
        test_edgeslabelssampleable_all(domain, num_states, step_min, step_max)
    if isinstance(domain, NodesLabelable):
        test_nodeslabelable(domain, states, goals)
    if isinstance(domain, EdgesLabelable):
        test_edgeslabelable(domain, states, goals, actions)

    if dx_nnet_par_l is not None:
        for dx_nnet_par in dx_nnet_par_l:
            if isinstance(dx_nnet_par, HeurNNetPar):
                test_heur_nnet_par(dx_nnet_par, states, goals, actions)
            elif isinstance(dx_nnet_par, PolicyNNetPar):
                test_policy_nnet_par(dx_nnet_par, states, goals, actions)
            else:
                raise ValueError(f"No test for function type {dx_nnet_par}")
