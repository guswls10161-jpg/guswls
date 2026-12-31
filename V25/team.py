"""Run from the extracted V25 folder with Python 3.12 x64."""
import sys
from pathlib import Path

if __name__ == "__main__":
    if sys.version_info < (3, 11) or not __debug__:
        sys.exit("Python 3.12 x64로 -O 옵션 없이 실행하세요.")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'app'))
    from launcher import cli
    cli()
