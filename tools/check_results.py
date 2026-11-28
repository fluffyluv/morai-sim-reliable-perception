#!/usr/bin/env python3
"""Check companion tables and public payload boundaries, without running a stack."""
import csv
import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / 'results' / name).open(newline='') as f:
        return list(csv.DictReader(f))


def close(a, b, tolerance=1e-7):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=tolerance), (a, b)


def main():
    detection = {r['setting']: r for r in rows('detection_common30.csv')}
    for r in detection.values():
        close(sum(float(r[k]) for k in ['vehicle', 'pedestrian', 'obstacle']) / 3, r['mAP'])
    assert round(float(detection['E25_FP32']['mAP']), 2) == 76.62
    assert round(float(detection['E12_FP32']['mAP']), 2) == 96.39

    matched = rows('matched_data_composition.csv')
    assert len(matched) == 4
    for r in matched:
        close(sum(float(r[k]) for k in ['vehicle_AP_percent', 'pedestrian_AP_percent', 'obstacle_AP_percent']) / 3, r['mAP_percent'])
    assert [round(float(r['mAP_percent']), 2) for r in matched] == [83.47, 87.63, 89.93, 91.0]

    timing = {r['setting']: r for r in rows('inference_latency.csv')}
    assert all(int(r['measurements']) == 384 for r in timing.values())
    assert round(float(timing['parallel']['mean_ms']), 1) == 140.4
    assert round(float(timing['trt_head']['mean_ms']), 1) == 99.9

    acquisition = json.loads((ROOT / 'results/dataset_acquisition_time_audit.json').read_text())
    assert sum(r['scenes'] for r in acquisition['cohorts']) == acquisition['total_scenes'] == 30750
    close(sum(r['selected_scene_duration_sum_sec'] for r in acquisition['cohorts']), acquisition['sum_sec'], 1e-6)
    close(acquisition['sum_sec'] / 30750, acquisition['mean_scene_sec'])

    archive = rows('validator_archive_snapshot.csv')
    assert sum(int(r['playable_recordings']) for r in archive) == 75
    assert sum(int(r['playable_recordings']) for r in archive if r['recorded_verdict'] != 'SUCCESS') == 68
    assert len(rows('temporal_consistency.csv')) == 8

    # Audit what Git would include, not the deliberately ignored local MP4.
    public_names = subprocess.check_output([
        'git', '-C', str(ROOT), 'ls-files', '--cached', '--others',
        '--exclude-standard', '-z']).decode().split('\0')
    forbidden = {'.bag', '.pth', '.pt', '.ckpt', '.engine', '.onnx', '.plan', '.pkl', '.pcd', '.bin', '.mp4'}
    private = re.compile(r'(?i:/home/(?:luv|jihun)/)|drive\.google\.com/(?:drive/folders|file/d)/|ajou_drive_private\s*:|BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}')
    for name in filter(None, public_names):
        p = ROOT / name
        assert not p.is_symlink(), name
        assert p.suffix.lower() not in forbidden, name
        assert p.stat().st_size < 10 * 1024 * 1024, name
        if p.suffix in {'.md', '.csv', '.json', '.txt', '.yml', '.yaml'}:
            assert not private.search(p.read_text()), name
    print('PASS: detection/data-composition tables, timing, acquisition totals, temporal rows, archive counts, and selected Git payloads.')
    print('These checks validate the summaries, not raw-data reproduction, video privacy, or a driving safety guarantee.')


if __name__ == '__main__':
    main()
