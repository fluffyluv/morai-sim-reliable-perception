"""Commands are argument arrays; only child groups created here are terminated."""

import os
import signal
import subprocess
from pathlib import Path


class OwnedProcesses:
    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.children = []

    def start(self, name, argv, *, cwd=None, env=None):
        if not isinstance(argv, list) or not argv or not all(isinstance(v, str) for v in argv):
            raise ValueError("command must be a nonempty string argument array")
        log = (self.log_dir / (name + ".log")).open("ab")
        child_env = os.environ.copy()
        if env:
            child_env.update(env)
        try:
            child = subprocess.Popen(
                argv, cwd=cwd, env=child_env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        except BaseException:
            log.close()
            raise
        self.children.append((name, child, log))
        return child

    def run(self, name, argv, *, timeout_s, cwd=None, env=None):
        child = self.start(name, argv, cwd=cwd, env=env)
        try:
            code = child.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.terminate(child)
            raise RuntimeError("{} command timed out".format(name))
        if code != 0:
            raise RuntimeError("{} command exited with status {}".format(name, code))

    @staticmethod
    def terminate(child, grace_s=3.0):
        # A private session/group is created in start(). No pgrep/pkill/killall.
        try:
            os.killpg(child.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                child.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait(timeout=grace_s)

    def close(self):
        errors = []
        for name, child, log in reversed(self.children):
            try:
                self.terminate(child)
            except Exception as exc:
                errors.append("{}: {}".format(name, exc))
            finally:
                log.close()
        self.children.clear()
        return errors

    def check_running(self, prefix="start_"):
        for name, child, _log in self.children:
            if name.startswith(prefix):
                code = child.poll()
                if code is not None:
                    raise RuntimeError("owned live process {} exited with status {}".format(name, code))
