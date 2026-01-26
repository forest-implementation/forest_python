import random

from forest_python.forest import Forest, INode
from forest_python.service import outlier


def test_split_data_one_element():
    random.seed(1234)
    split = outlier.make_split(5)
    carrier, left, right = split([[5], [6]])
    assert carrier[0] == 0
    assert 5.0 <= carrier[1] <= 6.0
    assert left["data"] == [[5]]
    assert right["data"] == [[6]]
    assert left["depth"] == 1
    assert right["depth"] == 1

    assert split([[5]]) == ({"data": [5], "depth": 0},)


def test_from_data_outlier_and_find():
    random.seed(111)
    tree = INode.from_data([[1], [2], [3]], outlier.make_split(20))
    leaf = INode.find([1], tree, outlier.decision)
    assert leaf["data"] == [1]


def test_sort_init():
    random.seed(222)
    tree = INode.from_data({"data": [[7], [2], [4], [1]], "max_depth": 10}, outlier.make_split(20))
    leaves = INode.leaves(tree)
    assert [leaf["data"] for leaf in leaves] == [[1], [2], [4], [7]]


def test_outlier_forest_depths_shape():
    random.seed(333)
    forest = Forest.init(
        5,
        {"data": [[7], [2], [4], [1], [8], [9]], "max_depth": 100},
        outlier.make_split(20),
    )
    depths = [leaf["depth"] for leaf in Forest.evaluate(forest, [7], outlier.decision)]
    assert len(depths) == 5
    assert all(isinstance(d, int) for d in depths)


def test_outlier_anomaly_score_ordering():
    random.seed(444)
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
        {"data": data, "batch_size": batch_size},
        outlier.make_split(20),
        outlier.batch,
    )
    inlier_depths = [leaf["depth"] for leaf in Forest.evaluate(forest, [105, 20], outlier.decision)]
    novelty_depths = [leaf["depth"] for leaf in Forest.evaluate(forest, [25, 20], outlier.decision)]
    assert outlier.anomaly_score(inlier_depths, batch_size) > outlier.anomaly_score(novelty_depths, batch_size)
