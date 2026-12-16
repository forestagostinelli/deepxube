from abc import ABC
from typing import List, Any, Type, Optional, TypeVar, Generic, Tuple, Dict
from deepxube.base.factory import DelimParser
from deepxube.base.domain import Domain, ActsEnum, State, Goal, Action
from deepxube.base.pathfinding import (Instance, InstanceNode, InstanceEdge, Node, EdgeQ, PFNsT, PFNsHV_T, PFNsHQ_T, PathFind,
                                       PathFindNodeStatic, PathFindEdgeStatic, PathFindActsPolicy, PathFindSetHeurV, PathFindSetHeurQ, PathFindActsEnum)
from deepxube.base.pathfind_fns import PFNsHeurV, PFNsHeurQ, PFNsHeurVPolicy, PFNsHeurQPolicy
from deepxube.factories.pathfinding_factory import pathfinding_factory
from deepxube.utils import misc_utils
from heapq import heappush, heappop, heapify
import numpy as np
from numpy.typing import NDArray
import random
import time


OpenElem = TypeVar("OpenElem")


class InstanceGraph(Instance, Generic[OpenElem]):
    def __init__(self, *args: Any, batch_size: int = 1, weight: float = 1.0, eps: float = 0.0, finished_heur_thresh: Optional[float] = None,
                 **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.open_set: List[Tuple[float, int, OpenElem]] = []
        self.heappush_count: int = 0
        self.closed_dict: Dict[State, float] = {}
        self.ub: float = np.inf
        self.lb: float = self.root_node.heuristic
        self.batch_size: int = batch_size
        self.weight: float = weight
        self.eps: float = eps
        self.finished_heur_thresh: Optional[float] = finished_heur_thresh

    def frontier_size(self) -> int:
        return len(self.open_set)

    def record_goal(self, nodes: List[Node]) -> None:
        # keep solved nodes for training
        for node in nodes:
            assert node.is_solved is not None
            if node.is_solved and (self.ub > node.path_cost):
                self.goal_node = node
                self.ub = node.path_cost

    def finished(self) -> bool:
        case1: bool = (self.goal_node is not None) and (self.lb >= (self.weight * self.ub))
        case2: bool = (self.itr > 0) and (len(self._nodes_curr) == 0)
        if case1 or case2:
            return True

        if (self.finished_heur_thresh is not None) and (len(self._nodes_popped) > 1):
            # check len nodes_popped > 1 to avoid false positive case where init heur is not computed
            return any(node.heuristic < self.finished_heur_thresh for node in self._nodes_popped)
        else:
            return False

    def _push_to_open(self, open_elem: OpenElem, cost: float) -> None:
        heappush(self.open_set, (cost, self.heappush_count, open_elem))
        self.heappush_count += 1

    def _pop_from_open(self) -> Tuple[float, int, OpenElem]:
        elem_popped: Tuple[float, int, OpenElem]
        if random.random() < self.eps:
            pop_idx: int = random.randrange(0, len(self.open_set))
            elem_popped = self.open_set.pop(pop_idx)
            heapify(self.open_set)
        else:
            elem_popped = heappop(self.open_set)

        return elem_popped

    def _check_closed(self, nodes: List[Node]) -> List[Node]:
        nodes_ret: List[Node] = []
        for node in nodes:
            path_cost_prev: Optional[float] = self.closed_dict.get(node.state)
            if (path_cost_prev is None) or (path_cost_prev > node.path_cost):
                self.closed_dict[node.state] = node.path_cost
                nodes_ret.append(node)
        return nodes_ret


D = TypeVar('D', bound=Domain)
IGraph = TypeVar('IGraph', bound=InstanceGraph)


class GraphSearch(PathFind[D, PFNsT, IGraph], ABC):
    def __init__(self, *args: Any, batch_size: int = 1, weight: float = 1.0, eps: float = 0.0, finished_heur_thresh: Optional[float] = None, **kwargs: Any):
        self.batch_size_default: int = batch_size
        self.weight_default: float = weight
        self.eps_default: float = eps
        self.finished_heur_thresh: Optional[float] = finished_heur_thresh
        super().__init__(*args, **kwargs)

    def _construct_instances(self, inst_cls: type[IGraph], nodes_root: List[Node], inst_infos: Optional[List[Any]], batch_size: Optional[int],
                             weight: Optional[float], eps: Optional[float], compute_root_vals: bool) -> List[IGraph]:
        if inst_infos is None:
            inst_infos = [None for _ in nodes_root]

        batch_size_inst: int = batch_size if batch_size is not None else self.batch_size_default
        weight_inst: float = weight if weight is not None else self.weight_default
        eps_inst: float = eps if eps is not None else self.eps_default

        instances: List[IGraph] = [inst_cls(node_root, inst_info, batch_size=batch_size_inst, weight=weight_inst, eps=eps_inst,
                                            finished_heur_thresh=self.finished_heur_thresh)
                                   for node_root, inst_info in zip(nodes_root, inst_infos, strict=True)]

        if compute_root_vals:
            self._set_node_vals([[node] for node in nodes_root], instances)

        return instances

    def _set_node_contexts(self, nodes_by_inst: List[List[Node]], instances: List[IGraph]) -> None:
        pass

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(batch_size={self.batch_size_default}, weight={self.weight_default}, eps={self.eps_default}, "
                f"finished_heur_thresh={self.finished_heur_thresh})")


class InstanceNodeGraph(InstanceNode, InstanceGraph[Node]):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.closed_dict[self.root_node.state] = 0.0

    def filter_expanded_nodes(self, nodes: List[Node]) -> List[Node]:
        return self._check_closed(nodes)

    def push_pop_nodes(self, nodes: List[Node], costs: List[float]) -> List[Node]:
        # push
        for node, cost in zip(nodes, costs, strict=True):
            self._push_to_open(node, cost)

        # pop
        num_to_pop: int = min(self.batch_size, len(self.open_set))
        popped: List[Tuple[float, int, Node]] = [self._pop_from_open() for _ in range(num_to_pop)]

        # lb
        if len(popped) > 0:
            cost_first: float = popped[0][0]
            self.lb = max(cost_first, self.lb)

        nodes_popped: List[Node] = [popped_i[2] for popped_i in popped]
        return nodes_popped


NodeQA = Tuple[Node, Tuple[NDArray, List[Action], int], float]


class InstanceEdgeGraph(InstanceEdge, InstanceGraph[NodeQA]):
    def filter_popped_nodes(self, nodes: List[Node]) -> List[Node]:
        return self._check_closed(nodes)

    def push_pop_edges(self, nodes: List[Node]) -> List[EdgeQ]:
        # push init
        for node in nodes:
            assert node.q_values is not None
            actions: List[Action] = node.q_values[0]
            qvals: List[float] = node.q_values[1]
            qvals_np: NDArray = np.array(qvals).astype(np.float64)

            # qvals_acts_heap: List[Tuple[float, int, Action]] = [(qval, i, act) for i, (qval, act) in enumerate(zip(qvals, actions, strict=True))]
            # heapify(qvals_acts_heap)

            path_cost_weighted: float = self.weight * node.path_cost
            self._push_elem_to_open(node, qvals_np, actions, path_cost_weighted)
            # self._push_to_open((node, (qvals_np, actions, qvals_argmin), path_cost_weighted), path_cost_weighted + qval_min)

        # pop edges
        num_to_pop: int = min(self.batch_size, len(self.open_set))
        popped: List[Tuple[float, EdgeQ]] = []
        for _ in range(num_to_pop):
            # pop
            elem_popped: Tuple[float, int, NodeQA] = self._pop_from_open()
            node_popped: Node = elem_popped[2][0]
            qvals_np, actions, qval_argmin = elem_popped[2][1]

            act_next: Action = actions[qval_argmin]
            qval_next: float = float(qvals_np[qval_argmin])
            qvals_np[qval_argmin] = np.inf

            # qvals_act_next: Tuple[float, int, Action] = heappop(qvals_acts_heap_popped)

            assert node_popped.q_values is not None
            edge_popped: EdgeQ = EdgeQ(node_popped, act_next, qval_next)

            popped.append((elem_popped[0], edge_popped))

            # push
            self._push_elem_to_open(node_popped, qvals_np, actions, elem_popped[2][2])
            # if len(qvals_acts_heap_popped) > 0:
            #    path_cost_weighted = elem_popped[2][2]
            #    self._push_to_open((node_popped, qvals_acts_heap_popped, path_cost_weighted), path_cost_weighted + qvals_acts_heap_popped[0][0])

        # lb
        if len(popped) > 0:
            cost_first: float = popped[0][0]
            self.lb = max(cost_first, self.lb)

        edges_popped: List[EdgeQ] = [popped_i[1] for popped_i in popped]
        return edges_popped

    def _push_elem_to_open(self, node: Node, qvals_np: NDArray, actions: List[Action], path_cost_weighted: float) -> None:
        qvals_argmin: int = int(np.argmin(qvals_np))
        qval_min: float = float(qvals_np[qvals_argmin])

        if qval_min < np.inf:
            self._push_to_open((node, (qvals_np, actions, qvals_argmin), path_cost_weighted), path_cost_weighted + qval_min)


class GraphSearchHeurNode(GraphSearch[D, PFNsHV_T, InstanceNodeGraph], PathFindNodeStatic[D, PFNsHV_T, InstanceNodeGraph],
                          PathFindSetHeurV[D, PFNsHV_T, InstanceNodeGraph], ABC):
    def make_instances(self, states: List[State], goals: List[Goal], inst_infos: Optional[List[Any]] = None, compute_root_vals: bool = True,
                       beam_size: Optional[int] = None, weight: Optional[float] = None, eps: Optional[float] = None) -> List[InstanceNodeGraph]:
        nodes_root: List[Node] = self._create_root_nodes(states, goals)
        return self._construct_instances(InstanceNodeGraph, nodes_root, inst_infos, beam_size, weight, eps, compute_root_vals)

    def _compute_costs(self, instances: List[InstanceNodeGraph], nodes_by_inst: List[List[Node]]) -> List[List[float]]:
        start_time = time.time()
        nodes_c_flat: List[Node] = misc_utils.flatten(nodes_by_inst)[0]
        weights, split_idxs = misc_utils.flatten([[instance.weight] * len(nodes_c) for instance, nodes_c in zip(instances, nodes_by_inst, strict=True)])
        path_costs: List[float] = [node.path_cost for node in nodes_c_flat]
        heuristics: List[float] = [node.heuristic for node in nodes_c_flat]
        costs_flat: List[float] = ((np.array(weights) * np.array(path_costs)) + np.array(heuristics)).tolist()
        costs_by_inst: List[List[float]] = misc_utils.unflatten(costs_flat, split_idxs)

        self.times.record_time("cost", time.time() - start_time)

        return costs_by_inst


class GraphSearchHeurEdge(GraphSearch[D, PFNsHQ_T, InstanceEdgeGraph], PathFindEdgeStatic[D, PFNsHQ_T, InstanceEdgeGraph],
                          PathFindSetHeurQ[D, PFNsHQ_T, InstanceEdgeGraph], ABC):
    def make_instances(self, states: List[State], goals: List[Goal], inst_infos: Optional[List[Any]] = None, compute_root_vals: bool = True,
                       batch_size: Optional[int] = None, weight: Optional[float] = None, eps: Optional[float] = None) -> List[InstanceEdgeGraph]:
        nodes_root: List[Node] = self._create_root_nodes(states, goals)
        return self._construct_instances(InstanceEdgeGraph, nodes_root, inst_infos, batch_size, weight, eps, True)


@pathfinding_factory.register_class("graph_v")
class GraphSearchHeurNodeActsEnum(GraphSearchHeurNode[ActsEnum, PFNsHeurV], PathFindActsEnum[ActsEnum, PFNsHeurV, InstanceNodeGraph]):
    @staticmethod
    def domain_type() -> Type[ActsEnum]:
        return ActsEnum

    @staticmethod
    def pathfind_functions_type() -> Type[PFNsHeurV]:
        return PFNsHeurV

    @staticmethod
    def description() -> str:
        return "Graph search with heuristic that prioritizes nodes"


@pathfinding_factory.register_class("graph_q")
class GraphSearchHeurEdgeActsEnum(GraphSearchHeurEdge[ActsEnum, PFNsHeurQ], PathFindActsEnum[ActsEnum, PFNsHeurQ, InstanceEdgeGraph]):
    @staticmethod
    def domain_type() -> Type[ActsEnum]:
        return ActsEnum

    @staticmethod
    def pathfind_functions_type() -> Type[PFNsHeurQ]:
        return PFNsHeurQ

    @staticmethod
    def description() -> str:
        return "Graph search with heuristic that prioritizes edges"


@pathfinding_factory.register_class("graph_v_p")
class GraphSearchHeurNodeActsPolicy(GraphSearchHeurNode[Domain, PFNsHeurVPolicy], PathFindActsPolicy[Domain, PFNsHeurVPolicy, InstanceNodeGraph]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_functions_type() -> Type[PFNsHeurVPolicy]:
        return PFNsHeurVPolicy

    @staticmethod
    def description() -> str:
        return "Graph search with heuristic that prioritizes nodes and policy that samples edges"

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(batch_size={self.batch_size_default}, weight={self.weight_default}, eps={self.eps_default}, "
                f"finished_heur_thresh={self.finished_heur_thresh}, num_rand_edges={self.num_rand_edges})")


@pathfinding_factory.register_class("graph_q_p")
class GraphSearchHeurEdgeActsPolicy(GraphSearchHeurEdge[Domain, PFNsHeurQPolicy], PathFindActsPolicy[Domain, PFNsHeurQPolicy, InstanceEdgeGraph]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_functions_type() -> Type[PFNsHeurQPolicy]:
        return PFNsHeurQPolicy

    @staticmethod
    def description() -> str:
        return "Graph search with heuristic that prioritizes edges and policy that samples edges"

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(batch_size={self.batch_size_default}, weight={self.weight_default}, eps={self.eps_default}, "
                f"finished_heur_thresh={self.finished_heur_thresh}, num_rand_edges={self.num_rand_edges})")


class GraphSearchParser(DelimParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("B", "batch_size", int, "Batch size")
        self.add_argument("W", "weight", float, "Weight on path cost")
        self.add_argument("E", "eps", float, "Probability of randomly popping an element from open")
        self.add_argument("F", "finished_heur_thresh", float, "Heuristic value threshold for popped nodes (excluding root) below which search finishes, "
                                                              "even if not solved.")

    @property
    def delim(self) -> str:
        return "_"


@pathfinding_factory.register_parser("graph_v")
class GraphSearchNodeParser(GraphSearchParser):
    pass


@pathfinding_factory.register_parser("graph_q")
class GraphSearchEdgeParser(GraphSearchParser):
    pass


class GraphSearchHasPolicyParser(GraphSearchParser):
    def __init__(self) -> None:
        super().__init__()
        self.add_argument("R", "num_rand_edges", int, "Number of random edges to add to actions")


@pathfinding_factory.register_parser("graph_v_p")
class GraphSearchNodeHasPolicyParser(GraphSearchHasPolicyParser):
    pass


@pathfinding_factory.register_parser("graph_q_p")
class GraphSearchEdgeHasPolicyParser(GraphSearchHasPolicyParser):
    pass
