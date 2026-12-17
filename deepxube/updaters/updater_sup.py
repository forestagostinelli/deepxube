from typing import List, Type, Any

from numpy.typing import NDArray

from deepxube.base.domain import Domain, State, Action, Goal, ActsEnumFixed
from deepxube.base.pathfind_fns import UFNsHeurV, UFNsHeurQ, UFNsPolicy
from deepxube.base.pathfinding import Node, EdgeQ, Instance
from deepxube.base.updater import UpdatePolicy, UpdateHeurV, UpdateHeurQ, UpdateHeurQAll, UpdateSup, UpdateParser, OutOne, OutQAll
from deepxube.factories.updater_factory import updater_factory
from deepxube.utils.timing_utils import Times
from deepxube.pathfinding.supervised import PathFindNodeSup, PathFindEdgeSup, PathFindEdgeSupAll, PathFindEdgeSamp, InstanceEdgeSupAll
from deepxube.utils.replay_buffer_utils import (InputV, InputQ, InputQAll, InputP, ReplayBufferVLab, ReplayBufferQLab, ReplayBufferQAllLab, ReplayBufferP,
                                                ReplayVLab, ReplayQLab, ReplayQAllLab, ReplayP)

import numpy as np


@updater_factory.register_class("sup_v")
class UpdateHeurVSup(UpdateHeurV[Domain, PathFindNodeSup, Instance, UFNsHeurV, InputV, OutOne, ReplayBufferVLab, ReplayVLab],
                     UpdateSup[Domain, PathFindNodeSup, Instance, UFNsHeurV, InputV, OutOne, ReplayBufferVLab, ReplayVLab]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_type() -> Type[PathFindNodeSup]:
        return PathFindNodeSup

    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurV]:
        return UFNsHeurV

    def _get_rb(self, max_size: int) -> ReplayBufferVLab:
        return ReplayBufferVLab(max_size)

    def _get_inputs(self, instances: List[Instance]) -> InputV:
        nodes_popped: List[Node] = []
        for instance in instances:
            nodes_popped.extend(instance.get_nodes_popped())

        states: List[State] = [node.state for node in nodes_popped]
        goals: List[Goal] = [node.goal for node in nodes_popped]
        contexts: List[Any] = [node.context for node in nodes_popped]

        return states, goals, contexts

    def _get_outputs_no_rb(self, instances: List[Instance]) -> OutOne:
        nodes_popped: List[Node] = []
        for instance in instances:
            nodes_popped.extend(instance.get_nodes_popped())

        return [node.heuristic for node in nodes_popped]

    def _get_rb_data(self, instances: List[Instance]) -> ReplayVLab:
        return self._get_outputs_no_rb(instances)

    def _get_outputs_rb(self, input_data: InputV, replay_data: ReplayVLab) -> OutOne:
        return replay_data

    def _inputs_outputs_to_np(self, inputs: InputV, outputs: OutOne) -> List[NDArray]:
        inputs_np: List[NDArray] = self.get_heurv_nnet_par().process_inputs(inputs[0], inputs[1], inputs[2]).inputs_nnet
        return inputs_np + [np.array(outputs)]


@updater_factory.register_class("sup_q")
class UpdateHeurQSup(UpdateHeurQ[Domain, PathFindEdgeSup, Instance, UFNsHeurQ, InputQ, OutOne, ReplayBufferQLab, ReplayQLab],
                     UpdateSup[Domain, PathFindEdgeSup, Instance, UFNsHeurQ, InputQ, OutOne, ReplayBufferQLab, ReplayQLab]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_type() -> Type[PathFindEdgeSup]:
        return PathFindEdgeSup

    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurQ]:
        return UFNsHeurQ

    def _get_rb(self, max_size: int) -> ReplayBufferQLab:
        return ReplayBufferQLab(max_size)

    def _get_inputs(self, instances: List[Instance]) -> InputQ:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        nodes: List[Node] = [edge.node for edge in edges_popped]
        states: List[State] = [node.state for node in nodes]
        goals: List[Goal] = [node.goal for node in nodes]
        actions: List[Action] = [edge.action for edge in edges_popped]
        contexts: List[Any] = [node.context for node in nodes]

        return states, goals, actions, contexts

    def _get_outputs_no_rb(self, instances: List[Instance]) -> OutOne:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        return [edge.q_val for edge in edges_popped]

    def _get_rb_data(self, instances: List[Instance]) -> ReplayQLab:
        return self._get_outputs_no_rb(instances)

    def _get_outputs_rb(self, input_data: InputQ, replay_data: ReplayQLab) -> OutOne:
        return replay_data

    def _inputs_outputs_to_np(self, inputs: InputQ, outputs: OutOne) -> List[NDArray]:
        inputs_np: List[NDArray] = self.get_heurq_nnet_par().process_inputs(inputs[0], inputs[1], [[action] for action in inputs[2]], inputs[3]).inputs_nnet
        return inputs_np + [np.array(outputs)]


@updater_factory.register_class("qall_sup")
class UpdateHeurQAllSup(UpdateHeurQAll[PathFindEdgeSupAll, InstanceEdgeSupAll, UFNsHeurQ, ReplayBufferQAllLab, ReplayQAllLab],
                        UpdateSup[ActsEnumFixed, PathFindEdgeSupAll, InstanceEdgeSupAll, UFNsHeurQ, InputQAll, OutQAll, ReplayBufferQAllLab, ReplayQAllLab]):
    @staticmethod
    def domain_type() -> Type[ActsEnumFixed]:
        return ActsEnumFixed

    @staticmethod
    def pathfind_type() -> Type[PathFindEdgeSupAll]:
        return PathFindEdgeSupAll

    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurQ]:
        return UFNsHeurQ

    def _get_rb(self, max_size: int) -> ReplayBufferQAllLab:
        return ReplayBufferQAllLab(max_size)

    def _get_inputs(self, instances: List[InstanceEdgeSupAll]) -> InputQAll:
        nodes_root: List[Node] = [instance.root_node for instance in instances]

        states: List[State] = [node.state for node in nodes_root]
        goals: List[Goal] = [node.goal for node in nodes_root]
        contexts: List[Any] = [node.context for node in nodes_root]

        return states, goals, contexts

    def _get_outputs_no_rb(self, instances: List[InstanceEdgeSupAll]) -> OutQAll:
        return [instance.path_costs_sup for instance in instances]

    def _get_rb_data(self, instances: List[InstanceEdgeSupAll]) -> ReplayQAllLab:
        return self._get_outputs_no_rb(instances)

    def _get_outputs_rb(self, input_data: InputQAll, replay_data: ReplayQAllLab) -> OutQAll:
        return replay_data

    def _inputs_outputs_to_np(self, inputs: InputQAll, outputs: OutQAll) -> List[NDArray]:
        actions_fixed: List[Action] = self.domain.get_actions_fixed()

        states: List[State] = inputs[0]
        inputs_np: List[NDArray] = self.get_heurq_nnet_par().process_inputs(states, inputs[1], [actions_fixed for _ in states], inputs[2]).inputs_nnet

        return inputs_np + [np.array(outputs)]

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
class UpdatePolicySup(UpdatePolicy[Domain, PathFindEdgeSamp, Instance, UFNsPolicy, InputP, OutOne, ReplayBufferP, ReplayP],
                      UpdateSup[Domain, PathFindEdgeSamp, Instance, UFNsPolicy, InputP, OutOne, ReplayBufferP, ReplayP]):
    @staticmethod
    def domain_type() -> Type[Domain]:
        return Domain

    @staticmethod
    def pathfind_type() -> Type[PathFindEdgeSamp]:
        return PathFindEdgeSamp

    @staticmethod
    def updater_functions_type() -> Type[UFNsPolicy]:
        return UFNsPolicy

    def _get_rb(self, max_size: int) -> ReplayBufferP:
        return ReplayBufferP(max_size)

    def _get_inputs(self, instances: List[Instance]) -> InputP:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        nodes: List[Node] = [edge.node for edge in edges_popped]
        states: List[State] = [node.state for node in nodes]
        goals: List[Goal] = [node.goal for node in nodes]
        actions: List[Action] = [edge.action for edge in edges_popped]
        contexts: List[Any] = [node.context for node in nodes]

        return states, goals, actions, contexts

    def _get_outputs_no_rb(self, instances: List[Instance]) -> OutOne:
        return []

    def _get_rb_data(self, instances: List[Instance]) -> ReplayP:
        return None

    def _get_outputs_rb(self, input_data: InputQ, replay_data: ReplayP) -> OutOne:
        return []  # TODO make policy OutNone

    def _inputs_outputs_to_np(self, inputs: InputQ, outputs: OutOne) -> List[NDArray]:
        return self.get_policy_nnet_par().to_np_train(inputs[0], inputs[1], inputs[2], inputs[3])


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
