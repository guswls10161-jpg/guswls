"""Isolated solver process. Only the trusted launcher supplies an entry point."""

import json
import sys
from config.plugins import get_solver


def main():
    request = json.load(sys.stdin)
    solver = get_solver(sys.argv[1])
    result = solver(**request)
    print(json.dumps(result, allow_nan=False, ensure_ascii=True))


if __name__ == "__main__":
    main()
