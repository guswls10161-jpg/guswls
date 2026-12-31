"""Download or check only the seven files used by this Qwen3-8B CPU policy."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / 'weights/base_manifest.json').read_bytes())


def main():
    p = argparse.ArgumentParser(description='Qwen3-8B 사전학습 가중치 준비')
    p.add_argument('--verify-only', action='store_true', help='기존 모델 폴더를 검사하고 다운로드하지 않습니다.')
    args = p.parse_args()
    base = Path(os.environ.get('RDL_QWEN_BASE') or ROOT/'weights/Qwen3-8B').expanduser().resolve()
    if not args.verify_only and os.environ.get('RDL_QWEN_BASE'):
        p.error('RDL_QWEN_BASE 사용 시 --verify-only로 검사하세요. 외부 모델은 변경하지 않습니다.')
    if not args.verify_only:
        from huggingface_hub import hf_hub_download
        base.mkdir(parents=True, exist_ok=True)
        needed = sum(info['bytes'] for name,info in META['files'].items() if not (base/name).is_file())
        if needed > shutil.disk_usage(base).free:
            raise SystemExit('남은 디스크 용량이 부족합니다. 모델용 여유 공간을 20GB 이상 확보하세요.')
    for name, info in META['files'].items():
        path = base / name
        if not path.is_file() and not args.verify_only:
            print('가져오는 중', name, flush=True)
            hf_hub_download(repo_id=META['repo_id'], revision=META['revision'], filename=name, local_dir=base, token=False)
        if not path.is_file() or path.stat().st_size != info['bytes']:
            raise SystemExit(f'{name} 파일이 없거나 크기가 다릅니다. 모델 폴더를 확인하세요.')
        with path.open('rb') as fp:
            if hashlib.file_digest(fp,'sha256').hexdigest() != info['sha256']:
                raise SystemExit(f'{name} SHA-256 불일치. 해당 파일을 별도로 옮긴 뒤 다시 받으세요.')
        print('확인', name, flush=True)
    print('원본 파일 모두 일치. python team.py f007 both 3 으로 실행하세요.')


if __name__ == '__main__':
    main()
