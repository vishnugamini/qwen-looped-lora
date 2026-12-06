"""Train each loop count from scratch, then evaluate its final adapter."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--loops', type=int, nargs='+', default=list(range(1, 11)))
    p.add_argument('--model-path', default='model')
    p.add_argument('--data', default='data')
    p.add_argument('--out', type=Path, default=Path('runs/comparison'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-new-tokens', type=int, default=8)
    p.add_argument('--grad-checkpoint', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    runner = str(Path(__file__).with_name('run.py'))
    for loops in args.loops:
        folder = args.out / f'loops-{loops}'
        common = [sys.executable, runner, '--loops', str(loops),
                  '--model-path', args.model_path, '--data', args.data,
                  '--batch-size', str(args.batch_size), '--device', args.device]
        subprocess.run(common + ['--mode', 'epoch', '--out', str(folder)] +
                       (['--grad-checkpoint'] if args.grad_checkpoint else []), check=True)
        subprocess.run(common + ['--mode', 'eval', '--adapter', str(folder / 'last-adapters.pt'),
                                '--out', str(folder / 'validation.json'),
                                '--max-new-tokens', str(args.max_new_tokens)], check=True)


if __name__ == '__main__':
    main()
