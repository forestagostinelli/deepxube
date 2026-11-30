from typing import List, Type, Any

from numpy.typing import NDArray

from deepxube.base.domain import Domain, State, Action, Goal, ActsEnumFixed
from deepxube.base.pathfind_fns import UFNsHeurV, UFNsHeurQ, UFNsPolicy
from deepxube.base.pathfinding import Node, EdgeQ, Instance
from deepxube.base.updater import UpdatePolicy, UpdateHeurV, UpdateHeurQ, UpdateHeurQAll, UpdateSup, UpdateParser
from deepxube.factories.updater_factory import updater_factory
from deepxube.utils.timing_utils import Times
from deepxube.pathfinding.supervised import PathFindNodeSup, PathFindEdgeSup, PathFindEdgeSupAll, PathFindEdgeSamp, InstanceEdgeSupAll

import numpy as np


@updater_factory.register_class("sup_v")
class UpdateHeurVSup(UpdateHeurV[Domain, PathFindNodeSup, Instance, UFNsHeurV], UpdateSup[Domain, PathFindNodeSup, Instance, UFNsHeurV]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_type() -> Type[PathFindNodeSup]:
        return PathFindNodeSup

    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurV]:
        return UFNsHeurV

    def _get_instance_data_norb(self, instances: List[Instance], times: Times) -> List[NDArray]:
        nodes_popped: List[Node] = []
        for instance in instances:
            nodes_popped.extend(instance.get_nodes_popped())

        states: List[State] = [node.state for node in nodes_popped]
        goals: List[Goal] = [node.goal for node in nodes_popped]
        contexts: List[Any] = [node.context for node in nodes_popped]

        ctgs_backup: List[float] = [node.heuristic for node in nodes_popped]
        inputs_np: List[NDArray] = self.get_heurv_nnet_par().process_inputs(states, goals, contexts).inputs_nnet
        return inputs_np + [np.array(ctgs_backup)]


@updater_factory.register_class("sup_q")
class UpdateHeurQSup(UpdateHeurQ[Domain, PathFindEdgeSup, Instance, UFNsHeurQ], UpdateSup[Domain, PathFindEdgeSup, Instance, UFNsHeurQ]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_type() -> Type[PathFindEdgeSup]:
        return PathFindEdgeSup

    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurQ]:
        return UFNsHeurQ

    def _get_instance_data_norb(self, instances: List[Instance], times: Times) -> List[NDArray]:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        nodes: List[Node] = [edge.node for edge in edges_popped]
        states: List[State] = [node.state for node in nodes]
        goals: List[Goal] = [node.goal for node in nodes]
        contexts: List[Any] = [node.context for node in nodes]
        actions: List[Action] = [edge.action for edge in edges_popped]

        ctgs_backup: List[float] = [edge.q_val for edge in edges_popped]
        inputs_np: List[NDArray] = self.get_heurq_nnet_par().process_inputs(states, goals, [[action] for action in actions], contexts).inputs_nnet
        return inputs_np + [np.array(ctgs_backup)]


@updater_factory.register_class("qall_sup")
class UpdateHeurQAllSup(UpdateHeurQAll[PathFindEdgeSupAll, InstanceEdgeSupAll, UFNsHeurQ],
                        UpdateSup[ActsEnumFixed, PathFindEdgeSupAll, InstanceEdgeSupAll, UFNsHeurQ]):
    @staticmethod
    def domain_type() -> Type[ActsEnumFixed]:
        return ActsEnumFixed

    @staticmethod
    def pathfind_type() -> Type[PathFindEdgeSupAll]:
        return PathFindEdgeSupAll

    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurQ]:
        return UFNsHeurQ

    def _get_instance_data_norb(self, instances: List[InstanceEdgeSupAll], times: Times) -> List[NDArray]:
        actions_fixed: List[Action] = self.domain.get_actions_fixed()

        nodes_root: List[Node] = []
        labels_all_l: List[List[float]] = []
        for instance in instances:
            nodes_root.append(instance.root_node)
            labels_all_l.append(instance.path_costs_sup)

        states: List[State] = [node.state for node in nodes_root]
        goals: List[Goal] = [node.goal for node in nodes_root]
        contexts: List[Any] = [node.context for node in nodes_root]

        inputs_np: List[NDArray] = self.get_heurq_nnet_par().process_inputs(states, goals, [actions_fixed for _ in states], contexts).inputs_nnet
        return inputs_np + [np.array(labels_all_l)]


@updater_factory.register_class("sup_p")
class UpdatePolicySup(UpdatePolicy[Domain, PathFindEdgeSamp, Instance, UFNsPolicy],
                      UpdateSup[Domain, PathFindEdgeSamp, Instance, UFNsPolicy]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_type() -> Type[PathFindEdgeSamp]:
        return PathFindEdgeSamp

    @staticmethod
    def updater_functions_type() -> Type[UFNsPolicy]:
        return UFNsPolicy

    def _get_instance_data_norb(self, instances: List[Instance], times: Times) -> List[NDArray]:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        nodes: List[Node] = [edge.node for edge in edges_popped]
        states: List[State] = [node.state for node in nodes]
        goals: List[Goal] = [node.goal for node in nodes]
        actions: List[Action] = [edge.action for edge in edges_popped]
        contexts: List[Any] = [node.context for node in nodes]

        inputs_np: List[NDArray] = self.get_policy_nnet_par().to_np_train(states, goals, actions, contexts)
        return inputs_np


@updater_factory.register_parser("sup_v")
class UpdateVSup(UpdateParser):
    pass


@updater_factory.register_parser("sup_q")
class UpdateQSup(UpdateParser):
    pass


@updater_factory.register_parser("qall_sup")
class UpdateQAllSup(UpdateParser):
    pass


@updater_factory.register_parser("sup_p")
class UpdatePSup(UpdateParser):
    pass
