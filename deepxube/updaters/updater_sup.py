from typing import List, Type, Any, Tuple

from deepxube.base.domain import Domain, State, Action, Goal, ActsEnumFixed
from deepxube.base.pathfind_fns import UFNsHeurV, UFNsHeurQ, UFNsPolicy
from deepxube.base.pathfinding import Node, EdgeQ, Instance
from deepxube.base.updater import UpdateKeepGoal, UpdatePolicy, UpdateHeurV, UpdateHeurQOne, UpdateHeurQAll, UpdateSup, UpdateParser, OutQOne, OutQAll
from deepxube.factories.updater_factory import updater_factory
from deepxube.pathfinding.supervised import PathFindNodeSup, PathFindEdgeSup, PathFindEdgeSupAll, PathFindEdgeSamp, InstanceEdgeSupAll
from deepxube.utils.replay_buffer_utils import (InputNode, InputEdge, ReplayBufferVLab, ReplayBufferQLab, ReplayBufferQAllLab, ReplayBufferP, ReplayVLab,
                                                ReplayQLab, ReplayQAllLab, ReplayP)


@updater_factory.register_class("sup_v")
class UpdateHeurVSup(UpdateHeurV[Domain, PathFindNodeSup, Instance, UFNsHeurV, ReplayBufferVLab, ReplayVLab],
                     UpdateKeepGoal[Domain, PathFindNodeSup, Instance, UFNsHeurV, InputNode, OutQOne, ReplayBufferVLab, ReplayVLab],
                     UpdateSup[Domain, PathFindNodeSup, Instance, UFNsHeurV, InputNode, OutQOne, ReplayBufferVLab, ReplayVLab]):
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

    def _get_inputs(self, instances: List[Instance]) -> Tuple[InputNode, int]:
        nodes_popped: List[Node] = []
        for instance in instances:
            nodes_popped.extend(instance.get_nodes_popped())

        states: List[State] = [node.state for node in nodes_popped]
        goals: List[Goal] = [node.goal for node in nodes_popped]
        contexts: List[Any] = [node.context for node in nodes_popped]

        return (states, goals, contexts), len(states)

    def _get_outputs_no_rb(self, instances: List[Instance]) -> OutQOne:
        nodes_popped: List[Node] = []
        for instance in instances:
            nodes_popped.extend(instance.get_nodes_popped())

        return [node.heuristic for node in nodes_popped]

    def _get_rb_data(self, instances: List[Instance]) -> ReplayVLab:
        return self._get_outputs_no_rb(instances)

    def _get_outputs_rb(self, input_data: InputNode, replay_data: ReplayVLab) -> OutQOne:
        return replay_data


@updater_factory.register_class("sup_q")
class UpdateHeurQSup(UpdateHeurQOne[Domain, PathFindEdgeSup, Instance, UFNsHeurQ, ReplayBufferQLab, ReplayQLab],
                     UpdateKeepGoal[Domain, PathFindEdgeSup, Instance, UFNsHeurQ, InputEdge, OutQOne, ReplayBufferQLab, ReplayQLab],
                     UpdateSup[Domain, PathFindEdgeSup, Instance, UFNsHeurQ, InputEdge, OutQOne, ReplayBufferQLab, ReplayQLab]):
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

    def _get_inputs(self, instances: List[Instance]) -> Tuple[InputEdge, int]:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        nodes: List[Node] = [edge.node for edge in edges_popped]
        states: List[State] = [node.state for node in nodes]
        goals: List[Goal] = [node.goal for node in nodes]
        actions: List[Action] = [edge.action for edge in edges_popped]
        contexts: List[Any] = [node.context for node in nodes]

        return (states, goals, actions, contexts), len(states)

    def _get_outputs_no_rb(self, instances: List[Instance]) -> OutQOne:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        return [edge.q_val for edge in edges_popped]

    def _get_rb_data(self, instances: List[Instance]) -> ReplayQLab:
        return self._get_outputs_no_rb(instances)

    def _get_outputs_rb(self, input_data: InputEdge, replay_data: ReplayQLab) -> OutQOne:
        return replay_data


@updater_factory.register_class("qall_sup")
class UpdateHeurQAllSup(UpdateHeurQAll[ActsEnumFixed, PathFindEdgeSupAll, InstanceEdgeSupAll, UFNsHeurQ, ReplayBufferQAllLab, ReplayQAllLab],
                        UpdateKeepGoal[ActsEnumFixed, PathFindEdgeSupAll, InstanceEdgeSupAll, UFNsHeurQ, InputNode, OutQAll, ReplayBufferQAllLab,
                        ReplayQAllLab],
                        UpdateSup[ActsEnumFixed, PathFindEdgeSupAll, InstanceEdgeSupAll, UFNsHeurQ, InputNode, OutQAll, ReplayBufferQAllLab, ReplayQAllLab]):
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

    def _get_inputs(self, instances: List[InstanceEdgeSupAll]) -> Tuple[InputNode, int]:
        nodes_root: List[Node] = [instance.root_node for instance in instances]

        states: List[State] = [node.state for node in nodes_root]
        goals: List[Goal] = [node.goal for node in nodes_root]
        contexts: List[Any] = [node.context for node in nodes_root]

        return (states, goals, contexts), len(states)

    def _get_outputs_no_rb(self, instances: List[InstanceEdgeSupAll]) -> OutQAll:
        return [instance.path_costs_sup for instance in instances]

    def _get_rb_data(self, instances: List[InstanceEdgeSupAll]) -> ReplayQAllLab:
        return None

    def _get_outputs_rb(self, input_data: InputNode, replay_data: ReplayQAllLab) -> OutQAll:
        raise NotImplementedError("Replay buffer not yet implemented for updater QAll supervised (qall_sup)")


@updater_factory.register_class("sup_p")
class UpdatePolicySup(UpdatePolicy[Domain, PathFindEdgeSamp, Instance, UFNsPolicy, ReplayBufferP, ReplayP],
                      UpdateKeepGoal[Domain, PathFindEdgeSamp, Instance, UFNsPolicy, InputEdge, OutQOne, ReplayBufferP, ReplayP],
                      UpdateSup[Domain, PathFindEdgeSamp, Instance, UFNsPolicy, InputEdge, OutQOne, ReplayBufferP, ReplayP]):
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

    def _get_inputs(self, instances: List[Instance]) -> Tuple[InputEdge, int]:
        edges_popped: List[EdgeQ] = []
        for instance in instances:
            edges_popped.extend(instance.get_edges_popped())

        nodes: List[Node] = [edge.node for edge in edges_popped]
        states: List[State] = [node.state for node in nodes]
        goals: List[Goal] = [node.goal for node in nodes]
        actions: List[Action] = [edge.action for edge in edges_popped]
        contexts: List[Any] = [node.context for node in nodes]

        return (states, goals, actions, contexts), len(states)

    def _get_outputs_no_rb(self, instances: List[Instance]) -> OutQOne:
        return []

    def _get_rb_data(self, instances: List[Instance]) -> ReplayP:
        return None

    def _get_outputs_rb(self, input_data: InputEdge, replay_data: ReplayP) -> OutQOne:
        return []  # TODO make policy OutNone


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
