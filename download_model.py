"""Download the exact checkpoint used in the experiment."""
import argparse
from huggingface_hub import snapshot_download

MODEL = 'Qwen/Qwen3-0.6B'
REVISION = 'c1899de289a04d12100db370d81485cdf75e47ca'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='model')
    args = parser.parse_args()
    snapshot_download(MODEL, revision=REVISION, local_dir=args.out,
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', 'LICENSE*'])
