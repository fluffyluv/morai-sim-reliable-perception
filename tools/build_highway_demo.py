#!/usr/bin/env python3
"""Create a cropped development demonstration without changing the source.

Requires ffmpeg/ffprobe on PATH. No simulator, model, or ROS process is started.
MP4 outputs and the source name/path manifest remain ignored by Git.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FILTER = (
    '[0:v]split=2[cam_src][bev_src];'
    '[cam_src]crop=1280:330:1280:120,setsar=1[cameras];'
    '[bev_src]crop=880:590:1670:460,'
    'scale=1280:858:flags=lanczos,setsar=1[bev];'
    '[cameras][bev]vstack=inputs=2,fps=24,format=yuv420p[v]'
)


def probe(path):
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_entries',
        'format=duration,size:stream=codec_type,codec_name,width,height,avg_frame_rate',
        '-of', 'json', str(path)], text=True))


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin',
                    '-n', *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'media')
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    info = probe(source)
    stream = next(s for s in info['streams'] if s['codec_type'] == 'video')
    if (stream['width'], stream['height']) != (2560, 1080):
        parser.error('This fixed crop was reviewed for a 2560x1080 recording only.')
    if float(info['format']['duration']) < 204:
        parser.error('The selected interval ends at 204 seconds.')
    source_sha = digest(source)
    clip = output / 'highway_highlight.mp4'
    gif = output / 'highway_preview.gif'
    poster = output / 'highway_poster.jpg'
    ffmpeg('-threads', 2, '-ss', 156, '-i', source, '-t', 48,
           '-filter_complex_threads', 2, '-filter_complex', FILTER,
           '-map', '[v]', '-an', '-c:v', 'libx264', '-threads', 2,
           '-preset', 'fast', '-crf', 20, '-pix_fmt', 'yuv420p',
           '-movflags', '+faststart', clip)
    ffmpeg('-threads', 2, '-ss', 22, '-i', clip, '-t', 8,
           '-filter_complex_threads', 2, '-filter_complex',
           'fps=6,scale=512:-2:flags=lanczos,split[g0][g1];'
           '[g0]palettegen=max_colors=64:stats_mode=diff[p];'
           '[g1][p]paletteuse=dither=bayer:bayer_scale=4',
           '-an', '-loop', 0, gif)
    ffmpeg('-threads', 2, '-ss', 26, '-i', clip,
           '-frames:v', 1, '-q:v', 2, poster)
    assert digest(source) == source_sha, 'Source recording changed.'
    result = {
        'source_filename': source.name,
        'source_sha256': source_sha,
        'recording_date': '2026-10-26',
        'source_interval_seconds': [156, 204],
        'preview_source_interval_seconds': [178, 186],
        'playback_speed': 1.0,
        'output_dimensions': [1280, 1188],
        'audio': 'No audio output; the source also has no audio stream.',
        'editing': 'Cropped and vertically stacked original camera and RViz panes. '
                   'Terminal windows, window titles, and the RViz sidebar are excluded. '
                   'No object, path, or camera output is added or removed within the panes.',
        'filter_complex': FILTER,
        'files': {p.name: {'sha256': digest(p), **probe(p)} for p in [clip, gif, poster]},
        'publication_status': 'Local review copy; no upload performed.',
    }
    (output / 'LOCAL_highway_build.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps({p.name: p.stat().st_size for p in [clip, gif, poster]}, indent=2))


if __name__ == '__main__':
    main()
