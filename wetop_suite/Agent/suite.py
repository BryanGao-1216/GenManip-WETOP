"""Connect the selected WET-OP scene to the vendored PyRUA controller."""

import os
import signal
import socket
import subprocess
from collections import deque
from contextlib import ExitStack
from multiprocessing.connection import Connection

import numpy as np

from .sensors import Sensors
from .settings import CARDS, ROOT, task_card
from .wire import receive_message, send_message, send_observation


class AgentError(RuntimeError):
    def __init__(self, message, *, account_error=False):
        super().__init__(message)
        self.account_error = account_error


class SuiteAgent:
    def __init__(self, metadata, seed, output, key, settings, sam3_url, *, smoke=False):
        self.output = output.resolve()
        self.key, self.settings, self.sam3_url, self.smoke = key, settings, sam3_url, smoke
        self.task = task_card(metadata["task"])
        self.episode = f"wetop_suite/{self.task}/{seed}"
        goals = ", ".join(f"{c['metric']} {c['range']}" for c in metadata["checks"])
        rubric = (CARDS / (self.task + ".md")).read_text()
        objective = next(
            line.removeprefix("**任务目标**").strip()
            for line in rubric.splitlines()
            if line.startswith("**任务目标**")
        )
        self.instruction = f"{metadata['title']}. {objective} WET-OP scene scoring targets: {goals}."
        self.seed = seed
        self.segment_prompt = (
            "graduated cylinder"
            if metadata["task"] == "01"
            else next(iter(metadata["assets"].values())).replace("_", " ")
        )
        self.pending = deque()
        self.awaiting_ack = False
        self.conn = self.proc = None

    def start(self, resources, stage, metadata, robot, joint_ids, render, horizon):
        self.sensors = Sensors(stage, metadata, robot, joint_ids, render)
        initial, images = self.sensors.read(0, self.episode, self.instruction)
        self._launch(resources)
        send_message(
            self.conn,
            {
                "task": self.task,
                "seed": self.seed,
                "output": str(self.output),
                "horizon": horizon,
                "profile": self.sensors.profile(images),
                "smoke": self.smoke,
                "segment_prompt": self.segment_prompt,
                "sam3_url": self.sam3_url,
                "key": self.key,
            },
        )
        send_observation(self.conn, initial, images)

    def _launch(self, resources):
        # Kit modifies PYTHONPATH and LD_LIBRARY_PATH. The reference controller has its own interpreter.
        env = {
            k: os.environ[k]
            for k in (
                "HOME",
                "PATH",
                "LANG",
                "LC_ALL",
                "TMPDIR",
                "WETOP_BUYCODE_PROXY",
                "SSL_CERT_FILE",
                "REQUESTS_CA_BUNDLE",
            )
            if k in os.environ
        }
        env.update(self.settings, PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1")
        if os.environ.get("WETOP_JPEG_LIB"):
            env["LD_LIBRARY_PATH"] = os.environ["WETOP_JPEG_LIB"]
        log = resources.enter_context((self.output / "agent.log").open("x"))
        with ExitStack() as sockets:
            host, child = socket.socketpair()
            sockets.enter_context(host)
            sockets.enter_context(child)
            self.conn = Connection(host.detach())
            resources.callback(self.conn.close)
            self.proc = subprocess.Popen(
                [self.settings["WETOP_AGENT_PYTHON"], "-B", "-m", "Agent.worker", str(child.fileno())],
                pass_fds=(child.fileno(),),
                env=env,
                cwd=ROOT.parent,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        resources.callback(self.close)

    def close(self):
        if self.proc and self.proc.poll() is None:
            # local_policy launches its OpenPI child in this process group.
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                self.proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()

    def _receive(self):
        try:
            message = receive_message(self.conn)
        except (EOFError, OSError) as exc:
            raise AgentError(f"PyRUA controller disconnected; see {self.output / 'agent.log'}") from exc
        if message.get("op") == "error":
            raise AgentError(message["message"], account_error=message.get("account_error", False))
        return message

    def action(self, tick):
        if not self.pending:
            if self.awaiting_ack:
                state, images = self.sensors.read(tick, self.episode, self.instruction)
                send_observation(self.conn, state, images)
            request = self._receive()
            if request.get("op") != "step" or request.get("start") != tick:
                raise AgentError(f"Expected a PyRUA action at tick {tick}")
            actions = np.asarray(request["targets"], dtype=float)
            if (
                actions.ndim != 2
                or not 1 <= len(actions) <= 5
                or actions.shape[1] != 16
                or not np.isfinite(actions).all()
            ):
                raise AgentError("Expected a chunk of 1–5 absolute 16-D joint targets")
            self.pending.extend(actions)
            self.awaiting_ack = True
        return self.pending.popleft()

    def finish(self, tick, passed, reason):
        if not self.awaiting_ack:
            raise AgentError("Episode ended before PyRUA issued a physics action")
        score = int(passed)
        result = {
            "task_name": self.task,
            "seed": self.seed,
            "episode_steps": tick,
            "termination_reason": reason,
            "score": None if self.smoke else score,
            "sr": None if self.smoke else score,
        }
        state, images = self.sensors.read(tick, self.episode, self.instruction)
        send_observation(self.conn, state, images, result)
        reply = self._receive()
        if reply.get("op") != "finished" or reply.get("tick") != tick or self.proc.wait(timeout=20) != 0:
            raise AgentError("Missing confirmation of PyRUA episode completion")
        return reply["report"]
