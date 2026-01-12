from tools.core import get_islands_number


def main() -> None:
    height, _ = map(int, input().split())
    field = [list(map(int, input().split())) for _ in range(height)]
    islands = get_islands_number(field)
    print(islands)

if __name__ == '__main__':
    main()
