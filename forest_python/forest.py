from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Tuple


@dataclass
class INode:
    carrier: Any
    left: Optional["INode"] = None
    right: Optional["INode"] = None

    @staticmethod
    def from_data(data: Any, split_data_fun: Callable[[Any], Tuple]) -> "INode":
        res = split_data_fun(data)
        if len(res) == 3:
            carrier, left_data, right_data = res
            return INode(
                carrier=carrier,
                left=INode.from_data(left_data, split_data_fun),
                right=INode.from_data(right_data, split_data_fun),
            )
        if len(res) == 1:
            (carrier,) = res
            if (
                isinstance(carrier, dict)
                and "ranges" in carrier
                and isinstance(carrier.get("data"), list)
                and len(carrier["data"]) == 1
            ):
                carrier = dict(carrier)
                carrier["data"] = carrier["data"][0]
            return INode(carrier=carrier)
        raise ValueError(f"Unexpected split_data_fun result: {res}")

    @staticmethod
    def inorder(node: Optional["INode"]) -> List[Any]:
        if node is None:
            return []
        return INode.inorder(node.left) + [node.carrier] + INode.inorder(node.right)

    @staticmethod
    def leaves(node: Optional["INode"]) -> List[Any]:
        if node is None:
            return []
        if node.left is None and node.right is None:
            return [node.carrier]
        return INode.leaves(node.left) + INode.leaves(node.right)

    @staticmethod
    def find(element: Any, node: "INode", decisionfun: Callable[[Any, Any], bool]) -> Any:
        if node.left is None and node.right is None:
            return node.carrier
        if decisionfun(element, node.carrier):
            return INode.find(element, node.left, decisionfun)
        return INode.find(element, node.right, decisionfun)


class Forest:
    @staticmethod
    def init(
        n: int,
        data: Any,
        splitfun: Callable[[Any], Tuple],
        batchfun: Optional[Callable[[Any, int], Any]] = None,
    ) -> List[INode]:
        if batchfun is None:
            batchfun = lambda x, _i: x
        return [INode.from_data(batchfun(data, i), splitfun) for i in range(1, n + 1)]

    @staticmethod
    def evaluate(
        forest: Iterable[INode],
        item: Any,
        decisionfun: Callable[[Any, Any], bool],
    ) -> List[Any]:
        return [INode.find(item, tree, decisionfun) for tree in forest]
