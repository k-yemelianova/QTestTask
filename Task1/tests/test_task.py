from tools import get_islands_number


def test_many_islands_performance():
    width = 1000
    height = 1000
    matrix = [
        [1 if i % 2 == 0 and j % 2 == 0 else 0 for j in range(width)]
        for i in range(height)
    ]

    assert get_islands_number(matrix) == (height // 2) * (width // 2)


def test_large_island_performance():
    width = 1000
    height = 1000
    matrix = [[1 for _ in range(width)] for _ in range(height)]

    assert get_islands_number(matrix) == 1


def test_a():
    matrix = [
        [0, 1, 0],
        [0, 0, 0],
        [0, 1, 1],
    ]

    assert get_islands_number(matrix) == 2


def test_b():
    matrix = [
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
    ]

    assert get_islands_number(matrix) == 3


def test_c():
    matrix = [
        [0, 0, 0, 1],
        [0, 0, 1, 1],
        [0, 1, 0, 1],
    ]

    assert get_islands_number(matrix) == 2
