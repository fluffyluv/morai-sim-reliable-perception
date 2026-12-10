"""Make the older Noetic rosbridge listener honor its configured address.

Some Autobahn-based builds use the address in the WebSocket URL but omit the
Twisted listener's interface argument. Preserve upstream code/notices and change
only that call. Unknown server layouts require review rather than a guessed fix.
"""
import argparse
from pathlib import Path

OLD = 'listenWS(factory, context_factory)'
NEW = 'listenWS(factory, context_factory, interface=address)'


def patch_text(text):
    if text.count(NEW) == 1 and OLD not in text:
        return text
    if text.count(OLD) != 1 or NEW in text:
        raise ValueError('Unrecognized rosbridge listener; inspect its binding before use')
    return text.replace(OLD, NEW)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument('--in-place', action='store_true')
    destination.add_argument('--output', type=Path)
    args = parser.parse_args()
    text = patch_text(args.source.read_text())
    target = args.source if args.in_place else args.output
    if not args.in_place and target.exists():
        raise FileExistsError('Refusing to overwrite ' + str(target))
    target.write_text(text)
    target.chmod(args.source.stat().st_mode & 0o777)
    print('Listener now passes configured address to Twisted:', target)


if __name__ == '__main__':
    main()
