"""Download the paired GAMUS training files from Hugging Face using curl."""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse


REVISION = 'a3c0e2511f06d909612406f436cf8abb4da805f5'
HOST = 'https://huggingface.co'
REPO = 'earthflow/GAMUS'
TREE = f'{HOST}/api/datasets/{REPO}/tree/{REVISION}'
FILES = f'{HOST}/datasets/{REPO}/resolve/{REVISION}'


def curl(url, *options, capture=False):
    return subprocess.run(
        ['curl', '--fail', '--location', '--silent', '--show-error',
         '--retry', '4', '--connect-timeout', '20', *options, url],
        check=True, stdout=subprocess.PIPE if capture else None,
    )


def training_files():
    pairs = {}
    with tempfile.TemporaryDirectory(prefix='gamus-manifest-') as tmp:
        headers = Path(tmp) / 'headers'
        for folder, suffix in (('images', 'RGB|IMG'), ('heights', 'AGL')):
            url = f'{TREE}/{folder}/train?limit=1000'
            pairs[folder] = {}
            while url:
                listing = curl(url, '--dump-header', str(headers), capture=True)
                for entry in json.loads(listing.stdout):
                    path = entry['path']
                    match = re.fullmatch(rf'{folder}/train/([A-Za-z0-9_-]+)_(?:{suffix})\.h5', path)
                    if entry['type'] == 'file' and match:
                        if match[1] in pairs[folder]:
                            raise ValueError(f'Multiple GAMUS {folder} files for tile {match[1]}')
                        pairs[folder][match[1]] = (path, entry['size'])
                next_page = re.search(
                    r'^link:\s*<([^>]+)>;\s*rel="next"',
                    headers.read_text(encoding='latin-1'), flags=re.I | re.M,
                )
                url = next_page[1] if next_page else None
                if url:
                    parsed = urlparse(url)
                    if parsed.scheme != 'https' or parsed.netloc != 'huggingface.co':
                        raise ValueError(f'Unexpected Hugging Face pagination link: {url}')
    image_ids = pairs['images'].keys()
    height_ids = pairs['heights'].keys()
    if not image_ids or image_ids != height_ids:
        raise ValueError(
            f'GAMUS manifest has {len(image_ids - height_ids)} RGB files without AGL '
            f'and {len(height_ids - image_ids)} AGL files without RGB'
        )
    return [pairs[folder][name] for name in sorted(image_ids) for folder in ('images', 'heights')]


def download(root, path, size):
    destination = root / path
    if destination.is_file() and destination.stat().st_size == size:
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.part', delete=False) as file:
        temporary = Path(file.name)
    try:
        curl(f'{FILES}/{path}', '--output', str(temporary))
        if temporary.stat().st_size != size:
            raise OSError(f'Unexpected file size for {path}: expected {size} bytes')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--jobs', type=int, default=4, help='Concurrent curl downloads')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if shutil.which('curl') is None:
        parser.error('curl must be installed')
    try:
        files = training_files()
        for folder in ('images', 'heights'):
            (args.destination / folder / 'train').mkdir(parents=True, exist_ok=True)
        total_size = sum(size for _, size in files)
        print(f'{len(files) // 2} training pairs, {total_size / 10**9:.2f} GB total', flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            for start in range(0, len(files), args.jobs):
                group = files[start:start + args.jobs]
                futures = [executor.submit(download, args.destination, path, size) for path, size in group]
                for future in futures:
                    future.result()
                done = start + len(group)
                if done // 100 > start // 100 or done == len(files):
                    print(f'{done}/{len(files)} training files ready', flush=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'GAMUS download failed: {exc}\n')


if __name__ == '__main__':
    main()
