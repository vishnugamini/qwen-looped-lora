"""Plot the training loss and final validation accuracy from a comparison."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    folders = sorted(args.directory.glob('loops-*'), key=lambda x: int(x.name.split('-')[1]))
    if not folders:
        p.error('No loops-* run directories found.')
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(10, 6))
    scores = []
    for folder in folders:
        loops = int(folder.name.split('-')[1])
        records = [json.loads(x) for x in (folder / 'steps.jsonl').read_text().splitlines()]
        loss = [r['loss'] for r in records]
        smooth = [sum(loss[max(0, i-19):i+1]) / len(loss[max(0, i-19):i+1]) for i in range(len(loss))]
        ax.plot([r['step'] for r in records], smooth, label=f'{loops} loop' + ('s' if loops != 1 else ''))
        result = json.loads((folder / 'validation.json').read_text())
        scores.append((loops, result['accuracy'] * 100))
    ax.set(xlabel='Training step', ylabel='Answer-token cross-entropy (20-step mean)')
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(args.directory / 'training-loss.png', dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(*zip(*scores), marker='o')
    ax.set(xlabel='Loops through layers 11–14', ylabel='Validation accuracy (%)')
    ax.set_xticks([x for x, _ in scores])
    for x, y in scores:
        ax.annotate(f'{y:.1f}%', (x, y), xytext=(0, 8), textcoords='offset points', ha='center')
    ax.margins(y=.2)
    fig.tight_layout()
    fig.savefig(args.directory / 'validation-accuracy.png', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
