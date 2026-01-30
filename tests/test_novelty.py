import random

from forest_python.forest import Forest, INode
from forest_python.service import novelty, outlier


def test_make_split_singleton():
    split = novelty.make_split(5)
    carrier, left, right = split({"data": [[5]], "ranges": [(-10, 10)]})
    assert carrier == (0, 0.0)
    assert left["data"] == []
    assert right["data"] == [[5]]
    assert left["depth"] == 1
    assert right["depth"] == 1


def test_from_data_novelty_structure():
    random.seed(0)
    tree = INode.from_data({"data": [[1], [2], [3]], "ranges": [(1, 3)]}, novelty.make_split(50))
    # root carrier is (dimension, midpoint)
    assert tree.carrier[0] == 0
    assert tree.carrier[1] == 2.0
    leaves = INode.leaves(tree)
    points = [point[0] for leaf in leaves for point in leaf["data"]]
    assert sorted(points) == [1, 2, 3]


def test_clanek_data_scores_ordering():
    random.seed(123)
    data = [
        [25, 100],
        [30, 90],
        [20, 90],
        [35, 85],
        [25, 85],
        [15, 85],
        [105, 20],
        [95, 25],
        [95, 15],
        [90, 30],
        [90, 20],
        [90, 10],
    ]

    batch_size = len(data)
    forest = Forest.init(
        50,
        {"data": data, "ranges": [(0, 110), (-5, 105)], "batch_size": batch_size},
        novelty.make_split(50),
        novelty.batch,
    )

    inlier_depths = [leaf["depth"] for leaf in Forest.evaluate(forest, [105, 20], outlier.decision)]
    novelty_depths = [leaf["depth"] for leaf in Forest.evaluate(forest, [25, 20], outlier.decision)]
    assert novelty.anomaly_score(inlier_depths, batch_size) < novelty.anomaly_score(novelty_depths, batch_size)
