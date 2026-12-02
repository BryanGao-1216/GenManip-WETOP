"""Run generated PyRUA code in a separate, offline process and dispatch only public robot calls."""
import base64
import inspect
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import time

from pyrualean.arms import ArmToolkit


VLA = ("propose_pi05", "execute_prefix")
LOCATE_AND_MOTION = ("locate", "move_to", "set_gripper", "home")
GEOMETRY = ("camera_meta", "segment", "locate", "back_project", "track_rims", "move_to",
            "track_vessel", "approach_grasp", "align_openings", "place_stable", "tilt_step", "set_opening", "set_gripper", "home",
            "reobserve_part", "align_two_view", "track_held_part", "pour_relative")
CONSTANTS = ("task", "OPEN", "CLOSE", "KEEP", "LEFT", "RIGHT")


def methods(primitives):
    observation = ("state", "show", "image", "artifact")
    vla = () if primitives.endswith("-no-vla") else VLA
    primitives = primitives.removesuffix("-no-vla")
    if primitives == "observe":
        return observation
    if primitives == "locate-only":
        return observation + LOCATE_AND_MOTION + vla
    if primitives == "hybrid-direct":
        return observation + tuple(name for name in GEOMETRY if name != "approach_grasp") + vla
    if primitives not in ("pi05", "geometry", "hybrid"):
        raise ValueError(f"Unknown primitive set: {primitives}")
    return observation + (
        GEOMETRY if primitives != "pi05" else ()
    ) + (vla if primitives != "geometry" else ())


class WorkerProcess:
    def __init__(self, robot, allowed, deadline):
        self.robot, self.allowed = robot, allowed
        worker = Path(__file__).with_name("pyrua_program_worker.py").resolve()
        command = [
            "/usr/bin/bwrap", "--unshare-all", "--die-with-parent", "--new-session",
            "--cap-drop", "ALL", "--clearenv", "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "OMP_NUM_THREADS", "1", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64", "--ro-bind", "/etc/alternatives", "/etc/alternatives",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--dir", "/work", "--chdir", "/work", "--ro-bind", str(worker), "/worker.py",
            "--remount-ro", "/", "/usr/bin/python3", "-I", "-B", "-u", "/worker.py",
        ]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0, env={}, start_new_session=True)
        self.buffer = bytearray()
        for stream in (self.proc.stdin, self.proc.stdout):
            os.set_blocking(stream.fileno(), False)
        try:
            constants = {} if robot is None else {k: getattr(robot, k) for k in CONSTANTS}
            self.send({"methods": allowed, "constants": constants}, deadline)
            if self.read(deadline) != {"op": "ready"}:
                raise RuntimeError("The isolated Python interpreter did not acknowledge startup")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def send(self, data, deadline):
        body = memoryview((json.dumps(data, ensure_ascii=True, allow_nan=False) + "\n").encode())
        out = self.proc.stdin.fileno()
        while body:
            timeout = deadline - time.monotonic()
            if timeout <= 0 or not select.select([], [out], [], timeout)[1]:
                raise TimeoutError("Generated code exceeded its execution time")
            body = body[os.write(out, body[:65536]):]

    def read(self, deadline):
        fd = self.proc.stdout.fileno()
        while b"\n" not in self.buffer:
            timeout = deadline - time.monotonic()
            if timeout <= 0 or not select.select([fd], [], [], timeout)[0]:
                raise TimeoutError("Generated code exceeded its execution time")
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("Isolated Python exited. Check Bubblewrap/user namespaces and system Python.")
            self.buffer.extend(chunk)
            if len(self.buffer) > 128 * 1024:
                raise ValueError("Generated code exceeded the robot message limit")
        line, _, rest = self.buffer.partition(b"\n")
        self.buffer = rest
        return json.loads(line)

    def call(self, message):
        name, args, kwargs = message["name"], message["args"], message["kwargs"]
        if name not in self.allowed or not isinstance(args, list) or not isinstance(kwargs, dict):
            raise ValueError("Unknown robot call or invalid arguments")
        method = getattr(self.robot, name)
        if name == "image":
            bound = inspect.signature(method).bind(*args, **kwargs)
            bound.apply_defaults()
            key = self.robot._image_name(bound.arguments["camera"], bound.arguments["resolution"])
            value = self.robot.artifact(key, step=bound.arguments["step"])
        else:
            if name == "artifact":
                bound = inspect.signature(method).bind(*args, **kwargs)
                if bound.arguments["name"] not in self.robot.CAMERAS:
                    raise ValueError("Choose a current RGB camera artifact")
            value = method(*args, **kwargs)
        if name in ("image", "artifact"):
            return base64.b64encode(value).decode("ascii")
        return value

    def execute(self, source, mode, deadline):
        self.send({"code": source, "mode": mode}, deadline)
        for call_count in range(257):
            message = self.read(deadline)
            if message.get("op") == "result" and isinstance(message.get("result"), dict):
                keys = ("value", "exception", "stdout", "stderr")
                return {k: str(message["result"][k])[:8000] for k in keys if k in message["result"]}
            if message.get("op") != "call":
                raise ValueError("Invalid robot protocol message")
            if call_count == 256:
                raise ValueError("Split the program into shorter decisions (256 robot calls per decision)")
            if self.robot._backend.closed:
                raise RuntimeError("The worker episode ended or its last action lacks confirmation")
            try:
                answer = {"value": self.call(message)}
            except Exception as exc:
                if self.robot._backend.closed:
                    raise RuntimeError("Action status is unconfirmed. Further commands require a fresh worker readback.") from None
                answer = {"error": f"{type(exc).__name__}: {exc}"[:1000]}
            self.send(answer, deadline)


class IsolatedArm(ArmToolkit):
    """Use PyRUA's tool contracts, call ledger, image requests and finish semantics."""

    def __init__(self, robot, *, primitives, **options):
        super().__init__(robot, **options)
        self.allowed = methods(primitives)
        self.worker = None
        self.deadline = None

    @staticmethod
    def check_runtime():
        """Fail before reserving a platform worker if the isolated interpreter cannot start."""
        worker = WorkerProcess(None, (), time.monotonic() + 15)
        worker.close()

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None

    def _execute_source(self, source, mode):
        used = self._cell_index if mode == "cells" else self._program_index
        before = self._snapshot()
        if not self._budget_left(used):
            return self._feedback(before, {"error": "Decision budget exhausted"})
        if not isinstance(source, str) or not 0 < len(source) <= 65536:
            return self._feedback(before, {"error": "Supply Python source of up to 65536 characters"})
        lines = source.strip().splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in ("```", "```python", "```py") and lines[-1].strip() == "```":
            source = "\n".join(lines[1:-1])
        if mode == "cells":
            self._cell_index += 1
            index = self._cell_index
            path = self.workspace / f"cell_{index:03d}.py"
        else:
            self._program_index += 1
            index = self._program_index
            path = self.workspace / f"program_{index:02d}.py"
        path.write_text(source, encoding="utf-8")
        started = time.monotonic()
        deadline = started + self.program_timeout_s
        if self.deadline is not None:
            deadline = min(deadline, self.deadline)
        try:
            if self.worker is None:
                self.worker = WorkerProcess(self.robo, self.allowed, deadline)
            output = self.worker.execute(source, mode, deadline)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            self.close()
            output = {"exception": f"{type(exc).__name__}: {exc}. Interpreter reset; read current state."}
        finally:
            if mode == "program":
                self.close()
        output.update(file=path.name, elapsed_s=round(time.monotonic() - started, 3))
        return self._feedback(before, output)

    def _python(self, code):
        return self._execute_source(code, "cells")

    def _run_program(self, args):
        return self._execute_source(args.get("code"), "program")
