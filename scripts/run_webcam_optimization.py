"""Reproduce Track 1 recorded replay optimization; not a live FPS benchmark."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODES = {
    'baseline': ('settle', []),
    'hand_v4': ('v4', []),
    'parallel': ('settle', ['--parallel-hands']),
    'resize640': ('settle', ['--hand-max-side', '640']),
    'parallel_resize640': ('settle', ['--parallel-hands', '--hand-max-side', '640']),
}
ASSETS = {
    'runs/heads/resnet18_webmix_r3_s0_261210_0426.pt': 'B26AFD72685EF4A6BBCAB9FDE29A780C2C04376BB6BDA54E139966A6B83839E4',
    'data/registry/base6_resnet18_webcam.npz': '6BEF022A75086E1722D2BD25740E658E01A55B711DE89D4527A15CFA7F5BA85E',
}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--video-dir', type=Path, default=Path('C:/AssembleGuide_data/raw/webcam'))
    p.add_argument('--hand-model', type=Path, default=Path('C:/AssembleGuide_data/models/hand_landmarker.task'))
    p.add_argument('--confirm-empty-start', action='store_true', help='Both source videos were visually verified to start with an empty board.')
    a = p.parse_args()
    if a.repeat < 1 or len(set(a.modes)) != len(a.modes):
        p.error('Repeat must be positive; modes must be unique.')
    if not a.confirm_empty_start:
        p.error('Visually verify both initial board frames, then pass --confirm-empty-start.')
    videos = a.video_dir.resolve()
    hand = a.hand_model.resolve()
    required = [ROOT / n for n in ASSETS] + [ROOT / 'data/d1_fixed/meta.csv', ROOT / 'configs/calibration/webcam.yaml', ROOT / 'configs/default.yaml', ROOT / 'configs/device_webcam.yaml', hand]
    required += [videos / f'{d}_P1_01W_{view}.mp4' for d in ('D01', 'D02') for view in ('TOP', 'SIDE')]
    for path in required:
        if not path.is_file():
            p.error(f'Missing file: {path}')
    for name, expected in ASSETS.items():
        if sha256(ROOT / name) != expected:
            p.error(f'Asset differs from reference experiment: {name}')
    dest = ROOT / 'runs' / 'optimization' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT / 'src') + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    (dest / 'commit.txt').write_text(commit.stdout.strip() + '\n' if commit.returncode == 0 else 'unknown\n', encoding='utf-8')
    (dest / 'asset_hashes.json').write_text(json.dumps({str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name: sha256(path) for path in required}, indent=2), encoding='utf-8')
    fields = ['repeat', 'condition', 'design', 'processed_pairs', 'elapsed_wall_s', 'pairs_per_second', 'accepted_steps', 'total_steps', 'counts', 'stop_reason', 'runtime_error', 'returncode']
    failed = False
    with (dest / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rep in range(a.repeat):
            # Rotate the condition order to reduce fixed ordering effects.
            modes = a.modes[rep % len(a.modes):] + a.modes[:rep % len(a.modes)]
            for mode in modes:
                version, flags = MODES[mode]
                for design in ('D01', 'D02'):
                    target = dest / f'rep{rep+1:02d}' / mode / design
                    target.parent.mkdir(parents=True, exist_ok=True)
                    cmd = [sys.executable, '-m', 'assembleguide.app', '--device', 'webcam', '--hand-version', version, '--design', design, '--top', str(videos / f'{design}_P1_01W_TOP.mp4'), '--side', str(videos / f'{design}_P1_01W_SIDE.mp4'), '--model', str(hand), '--side-offset', '0', '--max-skew-ms', '40', '--plate-surface-z-mm', '0', '--confirm-empty-start', '--output', str(target), *flags]
                    print(f'Run {rep+1}/{a.repeat}: {mode} {design}', flush=True)
                    with target.with_suffix('.log').open('wb') as log:
                        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    row = dict(repeat=rep+1, condition=mode, design=design, returncode=result.returncode)
                    try:
                        s = json.loads((target / 'realtime_summary.json').read_text(encoding='utf-8'))
                        row.update({k: s[k] for k in ('processed_pairs','elapsed_wall_s','pairs_per_second') if k in s})
                        row.update(pairs_per_second=s['processed_pairs_per_second'], accepted_steps=s['simulated_accepted_steps'], total_steps=s['total_steps'], counts=json.dumps(s['counts'], sort_keys=True), stop_reason=s['stop_reason'], runtime_error=s['error'] or '')
                        expected_pairs = {'D01':515,'D02':688}[design]
                        if (result.returncode or s['error'] or s['stop_reason'] != 'eof' or s['processed_pairs'] != expected_pairs or s['requests'] <= 0):
                            failed = True
                            print('  CHECK FAILED; inspect saved log and summary.', flush=True)
                        else:
                            print(f"  {s['processed_pairs_per_second']:.2f} pairs/s; {s['simulated_accepted_steps']}/{s['total_steps']} steps", flush=True)
                    except (OSError, ValueError, KeyError) as exc:
                        row['runtime_error'] = str(exc)
                        failed = True
                    writer.writerow(row)
                    f.flush()
    print(f'Results: {dest}\nIndependent accuracy: NOT EVALUATED')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
