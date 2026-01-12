def _is_land(value: int) -> bool:
    return value == 1


def _dfs(field: list[list[int]], x: int, y: int, width: int, height: int) -> None:
    stack = [(x, y)]
    while stack:
        cx, cy = stack.pop()
        if not _is_land(field[cy][cx]):
            continue

        field[cy][cx] = 0

        if cx + 1 < width:
            stack.append((cx + 1, cy))
        if cx - 1 >= 0:
            stack.append((cx - 1, cy))
        if cy + 1 < height:
            stack.append((cx, cy + 1))
        if cy - 1 >= 0:
            stack.append((cx, cy - 1))


def get_islands_number(field: list[list[int]]) -> int:
    if not field:
        return 0

    height = len(field)
    width = len(field[0])

    islands = 0
    for y in range(height):
        for x in range(width):
            if _is_land(field[y][x]):
                islands += 1
                _dfs(field, x, y, width, height)

    return islands
