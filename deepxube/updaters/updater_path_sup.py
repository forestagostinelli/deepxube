from abc import ABC
from typing import List, Type, Any

from deepxube.base.domain import NodesLabelable, EdgesLabelable, EdgesLabelableAll, State, Action, Goal
from deepxube.base.pathfinding import PathFindSetHeurV, PathFindSetHeurQ, Node, EdgeQ, Instance
from deepxube.base.pathfind_fns import UFNsHeurV, UFNsHeurQ
from deepxube.base.updater import (UpdateHeurVPathFind, UpdateHeurQOnePathFind, UpdateHeurQAllPathFind, UpdatePathFindKeepGoal, UpdateLabel, UFNsHV_T, UFNsHQ_T,
                                   UpdateParser, OutQOne, OutQAll)
from deepxube.factories.updater_factory import updater_factory
from deepxube.utils.replay_buffer_utils import (ReplayBufferVLab, ReplayVLab, ReplayBufferQLab, ReplayBufferQAllLab, ReplayQLab, ReplayQAllLab, InputNode,
                                                InputEdge)


class UpdateHeurVPathSup(UpdateHeurVPathFind[NodesLabelable, PathFindSetHeurV, Instance, UFNsHV_T, ReplayBufferVLab, ReplayVLab],
                         UpdateLabel[NodesLabelable, PathFindSetHeurV, Instance, UFNsHV_T, InputNode, OutQOne, ReplayBufferVLab, ReplayVLab], ABC):
    @staticmethod
    def pathfind_type() -> Type[PathFindSetHeurV]:
        return PathFindSetHeurV

    def _get_rb(self, max_size: int) -> ReplayBufferVLab:
        return ReplayBufferVLab(max_size)

    def _get_rb_data_popped(self, popped: List[Node]) -> ReplayVLab:
        states: List[State] = [node.state for node in popped]
        goals: List[Goal] = [node.goal for node in popped]
        contexts: List[Any] = [node.context for node in popped]

        labels: List[float] = self.domain.label_nodes(states, goals, contexts)

        return labels

    def _get_outputs_rb(self, input_data: InputNode, replay_data: ReplayVLab) -> List[float]:
        return replay_data


class UpdateHeurQOnePathSup(UpdateHeurQOnePathFind[EdgesLabelable, PathFindSetHeurQ, Instance, UFNsHQ_T, ReplayBufferQLab, ReplayQLab],
                            UpdateLabel[EdgesLabelable, PathFindSetHeurQ, Instance, UFNsHQ_T, InputEdge, OutQOne, ReplayBufferQLab, ReplayQLab], ABC):
    @staticmethod
    def pathfind_type() -> Type[PathFindSetHeurQ]:
        return PathFindSetHeurQ

    def _get_rb(self, max_size: int) -> ReplayBufferQLab:
        return ReplayBufferQLab(max_size)

    def _get_rb_data_popped(self, popped: List[EdgeQ]) -> ReplayQLab:
        nodes: List[Node] = [edge.node for edge in popped]

        states: List[State] = [node.state for node in nodes]
        goals: List[Goal] = [node.goal for node in nodes]
        actions: List[Action] = [edge.action for edge in popped]
        contexts: List[Any] = [node.context for node in nodes]

        labels: List[float] = self.domain.label_edges(states, goals, actions, contexts)

        return labels

    def _get_outputs_rb(self, input_data: InputEdge, replay_data: ReplayQLab) -> List[float]:
        return replay_data


class UpdateHeurQAllPathSup(UpdateHeurQAllPathFind[EdgesLabelableAll, PathFindSetHeurQ, Instance, UFNsHQ_T, ReplayBufferQAllLab, ReplayQAllLab],
                            UpdateLabel[EdgesLabelableAll, PathFindSetHeurQ, Instance, UFNsHQ_T, InputNode, OutQAll, ReplayBufferQAllLab, ReplayQAllLab], ABC):
    @staticmethod
    def pathfind_type() -> Type[PathFindSetHeurQ]:
        return PathFindSetHeurQ

    def _get_rb(self, max_size: int) -> ReplayBufferQAllLab:
        return ReplayBufferQAllLab(max_size)

    def _get_rb_data_popped(self, popped: List[Node]) -> ReplayQAllLab:
        states: List[State] = [node.state for node in popped]
        goals: List[Goal] = [node.goal for node in popped]
        contexts: List[Any] = [node.context for node in popped]

        labels: List[List[float]] = self.domain.label_edges_all(states, goals, contexts)

        return labels

    def _get_outputs_rb(self, input_data: InputNode, replay_data: ReplayQAllLab) -> List[List[float]]:
        return replay_data


class UpdateHeurVPathSupKeepGoalABC(UpdateHeurVPathSup[UFNsHV_T],
                                    UpdatePathFindKeepGoal[NodesLabelable, PathFindSetHeurV, Instance, UFNsHV_T, InputNode, OutQOne, ReplayBufferVLab,
                                    ReplayVLab, Node], ABC):
    @staticmethod
    def domain_type() -> Type[NodesLabelable]:
        return NodesLabelable

    def _get_outputs_no_rb(self, instances: List[Instance]) -> List[float]:
        popped: List[Node] = self._get_instance_schover(instances)
        return self._get_rb_data_popped(popped)


class UpdateHeurQOnePathSupKeepGoalABC(UpdateHeurQOnePathSup[UFNsHQ_T],
                                       UpdatePathFindKeepGoal[EdgesLabelable, PathFindSetHeurQ, Instance, UFNsHQ_T, InputEdge, OutQOne, ReplayBufferQLab,
                                       ReplayQLab, EdgeQ], ABC):
    @staticmethod
    def domain_type() -> Type[EdgesLabelable]:
        return EdgesLabelable

    def _get_outputs_no_rb(self, instances: List[Instance]) -> List[float]:
        popped: List[EdgeQ] = self._get_instance_schover(instances)
        return self._get_rb_data_popped(popped)


class UpdateHeurQAllPathSupKeepGoalABC(UpdateHeurQAllPathSup[UFNsHQ_T],
                                       UpdatePathFindKeepGoal[EdgesLabelableAll, PathFindSetHeurQ, Instance, UFNsHQ_T, InputNode, OutQAll, ReplayBufferQAllLab,
                                       ReplayQAllLab, Node], ABC):
    @staticmethod
    def domain_type() -> Type[EdgesLabelableAll]:
        return EdgesLabelableAll

    def _get_outputs_no_rb(self, instances: List[Instance]) -> List[List[float]]:
        popped: List[Node] = self._get_instance_schover(instances)
        return self._get_rb_data_popped(popped)


@updater_factory.register_class("path_sup_v")
class UpdateHeurVPathSupKeepGoal(UpdateHeurVPathSupKeepGoalABC[UFNsHeurV]):
    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurV]:
        return UFNsHeurV


@updater_factory.register_class("path_sup_q")
class UpdateHeurQPathSupKeepGoal(UpdateHeurQOnePathSupKeepGoalABC[UFNsHeurQ]):
    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurQ]:
        return UFNsHeurQ


@updater_factory.register_class("qall_path_sup")
class UpdateHeurQAllPathSupKeepGoal(UpdateHeurQAllPathSupKeepGoalABC[UFNsHeurQ]):
    @staticmethod
    def updater_functions_type() -> Type[UFNsHeurQ]:
        return UFNsHeurQ


@updater_factory.register_parser("path_sup_v")
class UpdateVPathSupParser(UpdateParser):
    pass


@updater_factory.register_parser("path_sup_q")
class UpdateQPathSupParser(UpdateParser):
    pass


@updater_factory.register_parser("qall_path_sup")
class UpdateQAllPathSupParser(UpdateParser):
    pass
