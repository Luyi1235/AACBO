"""Extend every N24 arm without altering frozen paths or replacing decisions."""
from research_v2 import confirm
from research_v2.flight import C10, read
from pathlib import Path
import sys

SEEDS=(831000,832000)
ARMS=('R1','P1','Network','ARD','Features')


def prepare(source,root):
    if root.resolve().is_relative_to(C10) or root.resolve().is_relative_to(source.resolve()):
        raise ValueError('Use a separate output tree')
    for seed in SEEDS:
        dst=root/'750'/str(seed)
        dst.mkdir(exist_ok=True,parents=True)
        for group in ('controls','extension'):
            src=source/group/str(seed)
            for m in ['init']+list(read(source/group/'manifest.json')['methods']):
                for i in (range(1,13) if m=='init' else range(13,25)):
                    p=f'{m}_{i:02d}.json'
                    content=(src/p).read_bytes()
                    if (dst/p).exists():
                        if (dst/p).read_bytes()!=content:
                            raise ValueError(p)
                    else:
                        (dst/p).write_bytes(content)


if __name__=='__main__':
    _,solver,source,root,workers=sys.argv
    prepare(Path(source),Path(root))
    sys.argv=[sys.argv[0],solver,root,'--seeds',*map(str,SEEDS),'--heights','750',
              '--methods',*ARMS,'--workers',workers,'--until','48']
    confirm.main()
