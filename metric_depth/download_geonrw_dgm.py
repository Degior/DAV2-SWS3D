"""Download the official DGM1 terrain tiles matching the local GeoNRW training split."""

import argparse
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataset.surface_height import dgm_tile_id, geonrw_training_images


CATALOG = 'https://www.opengeodata.nrw.de/produkte/geobasis/hm/dgm1_tiff/dgm1_tiff/'
CURL = ['curl', '--fail', '--location', '--silent', '--show-error',
        '--retry', '4', '--connect-timeout', '20', '--max-time', '120']


def download(root, entry):
    name, size = entry['name'], int(entry['size'])
    destination = root / name
    if destination.is_file() and destination.stat().st_size == size:
        return
    with tempfile.NamedTemporaryFile(dir=root, suffix='.part', delete=False) as file:
        temporary = Path(file.name)
    try:
        subprocess.run([*CURL, '-o', str(temporary), CATALOG + name], check=True)
        if temporary.stat().st_size != size:
            raise OSError(f'Unexpected file size for {name}: expected {size} bytes')
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('geonrw_root', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--jobs', type=int, default=4, help='Concurrent curl downloads')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if shutil.which('curl') is None:
        parser.error('curl must be installed')
    tiles = {path.stem.removesuffix('_rgb') for path in geonrw_training_images(args.geonrw_root)}
    if not tiles:
        parser.error(f'No GeoNRW training RGB tiles found under {args.geonrw_root}/<city>/')
    try:
        index = subprocess.check_output([*CURL, CATALOG + 'index.json'])
        entries = {}
        for dataset in json.loads(index)['datasets']:
            for entry in dataset['files']:
                tile = dgm_tile_id(entry['name'])
                if tile in tiles:
                    if tile in entries:
                        raise ValueError(f'Multiple DGM1 entries for {tile} in the catalog')
                    entries[tile] = entry
        if missing := tiles - entries.keys():
            raise ValueError(f'{len(missing)} tiles are absent from DGM1, including {", ".join(sorted(missing)[:5])}')
        args.destination.mkdir(parents=True, exist_ok=True)
        files = [entries[tile] for tile in sorted(tiles)]
        print(f'{len(files)} DGM1 tiles, {sum(int(entry["size"]) for entry in files) / 10**9:.2f} GB total',
              flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            for start in range(0, len(files), args.jobs):
                group = files[start:start + args.jobs]
                futures = [executor.submit(download, args.destination, entry) for entry in group]
                for future in futures:
                    future.result()
                done = start + len(group)
                if done // 100 > start // 100 or done == len(files):
                    print(f'{done}/{len(files)} terrain tiles ready', flush=True)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'DGM1 download failed: {exc}\n')


if __name__ == '__main__':
    main()
