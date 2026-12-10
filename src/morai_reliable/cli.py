"""Command-line entry point; default commands never move a simulated vehicle."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

from . import __version__
from .config import load_config


def _print(value):
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def _json_arg(path):
    return json.loads(Path(path).read_text(encoding='utf-8')) if path else None


def parser():
    p = argparse.ArgumentParser(description='MRP dataset capture and closed-loop validation tools')
    p.add_argument('--version', action='version', version=__version__)
    sub = p.add_subparsers(dest='command', required=True)
    doctor = sub.add_parser('doctor', help='Inspect configuration; --live checks fresh MRP telemetry without control commands')
    doctor.add_argument('--config', required=True)
    doctor.add_argument('--live', action='store_true')
    network = sub.add_parser('prepare-network', help='Repoint capture topics in a same-build user-saved network, preserving other interfaces')
    network.add_argument('--template', required=True)
    network.add_argument('--output', required=True)
    network.add_argument('--host', default='127.0.0.1')
    network.add_argument('--port', type=int, default=9090)
    network.add_argument('--minimal', action='store_true',
                         help='Experimental sparse profile; removes other interfaces and Simulator rows (not validated in MRP 26.R1.H3)')
    sensors = sub.add_parser('prepare-sensors', help='Derive ROS1 streaming endpoints from a saved MRP four-camera/one-LiDAR profile')
    sensors.add_argument('--template', required=True)
    sensors.add_argument('--output', required=True)
    sensors.add_argument('--host', default='127.0.0.1')
    sensors.add_argument('--port', type=int, default=9090)
    dataset = sub.add_parser('dataset', help='Generate, capture and export native sensor scenes')
    ds = dataset.add_subparsers(dest='dataset_command', required=True)
    generate = ds.add_parser('generate')
    generate.add_argument('--config', required=True)
    generate.add_argument('--output', required=True)
    calibration = ds.add_parser('calibration', help='Derive matrices from your saved same-build MRP sensor configuration')
    calibration.add_argument('--sensor-config', required=True)
    calibration.add_argument('--output', required=True)
    calibration.add_argument('--camera-ids', help='Optional comma-separated native camera IDs, in model order')
    calibration.add_argument('--lidar-id', type=int)
    capture = ds.add_parser('capture')
    capture.add_argument('--config', required=True)
    capture.add_argument('--manifest', required=True)
    capture.add_argument('--output', required=True)
    capture.add_argument('--resume', action='store_true')
    capture.add_argument('--class-map')
    export = ds.add_parser('export')
    export.add_argument('--capture-root', required=True)
    export.add_argument('--output', required=True)
    export.add_argument('--calibration')
    export.add_argument('--point-intensity-scale', choices=('unit', 'ros255'))
    export.add_argument('--class-map')
    validate = sub.add_parser('validate', help='Replay telemetry, or explicitly arm live scenario driving')
    validate.add_argument('--config', required=True, help='Campaign configuration')
    validate.add_argument('--output', required=True)
    validate.add_argument('--live', action='store_true')
    validate.add_argument('--allow-motion', action='store_true')
    validate.add_argument('--simulator-config', help='MRP connection configuration (required for --live)')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == 'doctor':
            config = load_config(args.config)
            from .simulator.mrp import MRPBackend
            backend = MRPBackend(config)
            report = {'version': __version__, 'profile': 'MRP', 'config_valid': True,
                      'roslibpy_installed': importlib.util.find_spec('roslibpy') is not None,
                      'paths': {key: {'path': value, 'exists': Path(value).exists()}
                                for key, value in config.get('paths', {}).items()}}
            if args.live:
                with backend:
                    report['live'] = backend.doctor()
            else:
                report['note'] = 'Offline configuration inspection only; use --live for read-only simulator connectivity.'
            _print(report)
        elif args.command == 'prepare-network':
            from .simulator.network import prepare_network
            _print({'network': str(prepare_network(args.template, args.output, args.host, args.port,
                                                   minimal=args.minimal)),
                    'profile_mode': 'experimental_minimal' if args.minimal else 'preserve_vendor_layout',
                    'note': ('File preparation does not contact MORAI. Review before Load/Connect; '
                             'non-capture interfaces are preserved in the default mode.')})
        elif args.command == 'prepare-sensors':
            from .sensors import derive_ros_sensor_profile
            template, output = Path(args.template), Path(args.output)
            document = derive_ros_sensor_profile(json.loads(template.read_text(encoding='utf-8')),
                                                  args.host, args.port)
            # Complete validation/serialization before creating the destination.
            # A new name is mandatory, including when template==output.
            payload = (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('xb') as stream:
                stream.write(payload)
            _print({'sensors': str(output), 'profile': 'MRP_26.R1.H3_ROS1_streaming',
                    'note': ('Offline file preparation only. Geometry, sensor periods, capture choices '
                             'and other sensors are preserved; review before Load/Connect. '
                             'This command does not establish timestamp semantics or modify running MRP.')})
        elif args.command == 'dataset':
            from .dataset import generate_campaign, capture_campaign, export_frames, convert_sensor_config
            if args.dataset_command == 'generate':
                _print({'manifest': str(generate_campaign(args.config, args.output))})
            elif args.dataset_command == 'calibration':
                camera_ids = [int(value) for value in args.camera_ids.split(',')] if args.camera_ids else None
                _print({'calibration': str(convert_sensor_config(args.sensor_config, args.output,
                                                                camera_ids=camera_ids, lidar_id=args.lidar_id))})
            elif args.dataset_command == 'capture':
                from .simulator.mrp import MRPBackend
                config = load_config(args.config)
                paths = config.get('paths', {})
                with MRPBackend(config) as backend:
                    _print(capture_campaign(backend, args.manifest, paths['scenario_dir'],
                                            paths['sensor_data_dir'], args.output,
                                            resume=args.resume, class_map=_json_arg(args.class_map)))
            else:
                _print({'dataset': str(export_frames(args.capture_root, args.output,
                                                    calibration_path=args.calibration,
                                                    point_intensity_scale=args.point_intensity_scale,
                                                    class_map=_json_arg(args.class_map)))})
        elif args.command == 'validate':
            from .validation.runner import run_campaign
            if args.live:
                if not args.allow_motion or not args.simulator_config:
                    raise ValueError('--live requires --allow-motion and --simulator-config; it can start your configured controller')
                from .simulator.mrp import MRPBackend
                with MRPBackend(load_config(args.simulator_config)) as backend:
                    rows = run_campaign(args.config, args.output, live=True, allow_motion=True, adapter=backend)
            else:
                rows = run_campaign(args.config, args.output)
            _print(rows)
            if any(row.get('category') == 'SYSTEM_ERROR' or row.get('cleanup_status') == 'FAILED' for row in rows):
                return 2
            if any(row.get('verdict') != 'SUCCESS' for row in rows):
                return 1
        return 0
    except KeyboardInterrupt:
        print('Interrupted. Check simulator Park state before continuing.', file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print('{}: {}'.format(type(exc).__name__, exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
