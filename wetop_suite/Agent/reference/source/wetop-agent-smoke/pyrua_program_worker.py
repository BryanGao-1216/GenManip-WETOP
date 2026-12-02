"""Python interpreter inside the isolated Lift2 policy process. Its only host I/O is JSON RPC."""
import ast
import base64
import contextlib
import io
import json
import math
import resource
import sys
import traceback


def set_limits():
    for name, limit in ((resource.RLIMIT_AS, 1024**3), (resource.RLIMIT_FSIZE, 8*1024**2),
                        (resource.RLIMIT_NOFILE, 48), (resource.RLIMIT_NPROC, 32),
                        (resource.RLIMIT_CORE, 0)):
        _, hard = resource.getrlimit(name)
        value = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
        resource.setrlimit(name, (value, value))


set_limits()
import numpy as np
from PIL import Image

reader, writer = sys.stdin, sys.stdout


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Expected JSON-compatible robot arguments, got {type(value).__name__}")


def send(item):
    writer.write(json.dumps(item, allow_nan=False, default=json_value) + "\n")
    writer.flush()


class Robot:
    def __init__(self, config):
        self.methods = frozenset(config["methods"])
        self.__dict__.update(config["constants"])

    def __getattr__(self, name):
        if name not in self.methods:
            raise AttributeError(f"{name} is unavailable in this run")

        def call(*args, **kwargs):
            send({"op": "call", "name": name, "args": args, "kwargs": kwargs})
            response = json.loads(reader.readline())
            if "error" in response:
                raise RuntimeError(response["error"])
            if name in ("image", "artifact"):
                data = base64.b64decode(response["value"])
                if name == "artifact":
                    return data
                with Image.open(io.BytesIO(data)) as img:
                    return np.asarray(img.convert("RGB"))
            return response["value"]

        return call


class Output(io.StringIO):
    def write(self, text):
        super().write(text[:max(0, 8000 - self.tell())])
        return len(text)


def execute(code, mode, scope):
    stdout, stderr = Output(), Output()
    result = {}
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            tree = ast.parse(code, filename="<robot program>")
            robot = scope["robo"]
            if mode == "program":
                entries = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
                if len(entries) != 1:
                    raise ValueError("A program must define one top-level run(robo) function")
                # Keep robot commands out of the module-loading phase of a submitted program.
                scope = {k: v for k, v in scope.items() if k != "robo"}
            tail = None
            if mode == "cells" and tree.body and isinstance(tree.body[-1], ast.Expr):
                tail = tree.body.pop().value
            exec(compile(tree, "<robot program>", "exec"), scope)
            if mode == "program":
                value = scope["run"](robot)
            elif tail is not None:
                value = eval(compile(ast.Expression(tail), "<robot expression>", "eval"), scope)
            else:
                value = None
            if value is not None:
                result["value"] = repr(value)[:4000]
    except BaseException as exc:
        result["exception"] = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
    result.update(stdout=stdout.getvalue(), stderr=stderr.getvalue())
    return result


def main():
    config = json.loads(reader.readline())
    scope = {"__name__": "__policy__", "robo": Robot(config), "np": np, "numpy": np,
             "math": math, "log": print}
    send({"op": "ready"})
    for line in reader:
        command = json.loads(line)
        result = execute(command["code"], command["mode"], scope)
        send({"op": "result", "result": result})


if __name__ == "__main__":
    main()
