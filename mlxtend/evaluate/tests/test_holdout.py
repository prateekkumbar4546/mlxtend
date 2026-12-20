# Sebastian Raschka 2014-2026
# mlxtend Machine Learning Library Extensions
# Author: Sebastian Raschka <sebastianraschka.com>
#
# License: BSD 3 clause

import numpy as np
import pytest
from packaging.version import Version
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

from mlxtend.data import iris_data
from mlxtend.evaluate import PredefinedHoldoutSplit, RandomHoldoutSplit
from mlxtend.feature_selection import SequentialFeatureSelector as SFS

X, y = iris_data()


def test_randomholdoutsplit_default_iter():
    h_iter = RandomHoldoutSplit(valid_size=0.3, random_seed=123)

    cnt = 0
    for train_ind, valid_ind in h_iter.split(X, y):
        cnt += 1

    assert cnt == 1

    expect_train_ind = np.array(
        [
            114, 136, 53, 19, 38, 110, 23, 9, 86, 91,
            89, 79, 101, 65, 115, 41, 124, 95, 21, 11,
            103, 74, 122, 118, 44, 51, 81, 149, 12, 129,
            56, 50, 25, 128, 146, 43, 1, 71, 54, 100,
            14, 6, 80, 26, 70, 139, 30, 108, 15, 18,
            77, 22, 10, 58, 107, 75, 64, 69, 3, 40,
            76, 134, 34, 27, 94, 85, 97, 102, 52, 92,
            99, 105, 7, 48, 61, 120, 137, 125, 147, 39,
            84, 2, 67, 55, 49, 68, 140, 78, 144, 111,
            32, 73, 47, 148, 113, 96, 57, 123, 106, 83,
            17, 98, 66, 126, 109,
        ]
    )
    expect_valid_ind = np.array(
        [
            72, 112, 132, 88, 37, 138, 87, 42, 8, 90,
            141, 33, 59, 116, 135, 104, 36, 13, 63, 45,
            28, 133, 24, 127, 46, 20, 31, 121, 117, 4,
            130, 119, 29, 0, 62, 93, 131, 5, 16, 82,
            60, 35, 143, 145, 142,
        ]
    )
    assert (train_ind == expect_train_ind).all()
    assert (valid_ind == expect_valid_ind).all()


def test_randomholdoutsplit_stratify_false_continuous_target():
    X_reg = np.zeros((40, 4))
    y_reg = np.arange(40, dtype=float) + 0.1
    splitter = RandomHoldoutSplit(
        valid_size=0.25, random_seed=0, stratify=False
    )
    train_ind, valid_ind = next(splitter.split(X_reg, y_reg))
    assert len(train_ind) == 30
    assert len(valid_ind) == 10
    assert sorted(np.concatenate([train_ind, valid_ind])) == list(range(40))


def test_randomholdoutsplit_stratify_true():
    splitter = RandomHoldoutSplit(
        valid_size=0.3, random_seed=123, stratify=True
    )
    _, valid_ind = next(splitter.split(X, y))
    # Iris has 50 samples per class, so a stratified 30% split
    # holds out 15 samples from each class.
    assert [int((y[valid_ind] == label).sum()) for label in (0, 1, 2)] == [
        15,
        15,
        15,
    ]


def test_randomholdoutsplit_stratify_true_requires_y():
    splitter = RandomHoldoutSplit(valid_size=0.25, stratify=True)
    with pytest.raises(ValueError, match="stratify=True requires y"):
        next(splitter.split(X, None))


def test_randomholdoutsplit_in_sfs():
    h_iter = RandomHoldoutSplit(valid_size=0.3, random_seed=123)
    knn = KNeighborsClassifier(n_neighbors=4)

    sfs1 = SFS(
        knn,
        k_features=3,
        forward=True,
        floating=False,
        verbose=2,
        scoring="accuracy",
        cv=h_iter,
    )

    sfs1 = sfs1.fit(X, y)
    d = sfs1.get_metric_dict()
    assert d[1]["cv_scores"].shape[0] == 1


def test_randomholdoutsplit_in_grid():
    params = {"n_neighbors": [1, 2, 3, 4, 5]}

    if Version(sklearn_version) < Version("0.24.1"):
        grid = GridSearchCV(
            KNeighborsClassifier(),
            iid=False,
            param_grid=params,
            cv=RandomHoldoutSplit(valid_size=0.3, random_seed=123),
        )
    else:
        grid = GridSearchCV(
            KNeighborsClassifier(),
            param_grid=params,
            cv=RandomHoldoutSplit(valid_size=0.3, random_seed=123),
        )

    grid.fit(X, y)
    assert grid.n_splits_ == 1


def test_predefinedholdoutsplit_default_iter():
    h_iter = PredefinedHoldoutSplit(valid_indices=[0, 1, 99])

    cnt = 0
    for train_ind, valid_ind in h_iter.split(X, y):
        cnt += 1

    assert cnt == 1

    expect_train_ind = np.array(
        [
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            30,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
            40,
            41,
            42,
            43,
            44,
            45,
            46,
            47,
            48,
            49,
            50,
            51,
            52,
            53,
            54,
            55,
            56,
            57,
            58,
            59,
            60,
            61,
            62,
            63,
            64,
            65,
            66,
            67,
            68,
            69,
            70,
            71,
            72,
            73,
            74,
            75,
            76,
            77,
            78,
            79,
            80,
            81,
            82,
            83,
            84,
            85,
            86,
            87,
            88,
            89,
            90,
            91,
            92,
            93,
            94,
            95,
            96,
            97,
            98,
            100,
            101,
            102,
            103,
            104,
            105,
            106,
            107,
            108,
            109,
            110,
            111,
            112,
            113,
            114,
            115,
            116,
            117,
            118,
            119,
            120,
            121,
            122,
            123,
            124,
            125,
            126,
            127,
            128,
            129,
            130,
            131,
            132,
            133,
            134,
            135,
            136,
            137,
            138,
            139,
            140,
            141,
            142,
            143,
            144,
            145,
            146,
            147,
            148,
            149,
        ]
    )
    expect_valid_ind = np.array([0, 1, 99])
    np.testing.assert_equal(train_ind, expect_train_ind)
    assert (valid_ind == expect_valid_ind).all()


def test_predefinedholdoutsplit_in_sfs():
    h_iter = PredefinedHoldoutSplit(valid_indices=[0, 1, 99])
    knn = KNeighborsClassifier(n_neighbors=4)

    sfs1 = SFS(
        knn,
        k_features=3,
        forward=True,
        floating=False,
        verbose=2,
        scoring="accuracy",
        cv=h_iter,
    )

    sfs1 = sfs1.fit(X, y)
    d = sfs1.get_metric_dict()
    assert d[1]["cv_scores"].shape[0] == 1


def test_predefinedholdoutsplit_in_grid():
    params = {"n_neighbors": [1, 3, 5]}

    if Version(sklearn_version) < Version("0.24.1"):
        grid = GridSearchCV(
            KNeighborsClassifier(),
            param_grid=params,
            iid=False,
            cv=PredefinedHoldoutSplit(valid_indices=[0, 1, 99]),
        )
    else:
        grid = GridSearchCV(
            KNeighborsClassifier(),
            param_grid=params,
            cv=PredefinedHoldoutSplit(valid_indices=[0, 1, 99]),
        )
    grid.fit(X, y)
    assert grid.n_splits_ == 1
