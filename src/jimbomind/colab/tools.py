"""The external tools the controller drives: the colab CLI (runtimes and compute units), one OpenSSH connection to a
runtime, and rclone (Google Drive).

Adapted from NeowMind's Colab controller (MIT License, Copyright (c) 2026 qiyi71w): the single multiplexed SSH
connection through `colab ssh --proxy-mode`, listing sessions before every connection, and the staggered grab lanes.
"""
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

SSH_HOST = "root@colab-runtime"
AUTH_ERROR = re.compile(r"HTTP 40[13]|Enter the authorization code")
TOO_MANY = re.compile(r"HTTP 412|TooManyAssignments")
REFUSED = re.compile(r"^\[colab\] (?:Allocation refused \(precondition failed\)\.|Backend rejected accelerator ')", re.M)
SESSION_LINE = re.compile(r"^\[([^\]\s]+)\]", re.MULTILINE)
BALANCE = re.compile(r"Current balance\D*([0-9.]+)")
RATE = re.compile(r"Usage rate\D*([0-9.]+)")
ASSIGNMENTS = re.compile(r"Active assignments\D*([0-9]+)")


class ControlError(Exception):
    """Something the controller cannot get past by itself: it stops and waits for the developer."""


class AuthError(ControlError):
    pass


class RemoteError(Exception):
    """A command on the runtime, an rsync or an rclone call failed (the next turn may try again)."""


@dataclass(frozen=True)
class Usage:
    """`colab usage` of the account: balance (compute units), hourly rate of all its runtimes, and their number."""
    balance: float
    rate: float
    assignments: int
    time: float


def parse_usage(text: str, now: float) -> Usage | None:
    b, r, a = BALANCE.search(text), RATE.search(text), ASSIGNMENTS.search(text)
    if not (b and r and a):
        return None
    return Usage(float(b.group(1)), float(r.group(1)), int(a.group(1)), now)


class Colab:
    """The colab CLI of one account (a wrapper that points it at the account's own token)."""

    request_seconds = 120.0

    def __init__(self, binary: str):
        self.binary = binary

    def _run(self, *args: str, timeout: float = 120) -> subprocess.CompletedProcess:
        env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"}
        return subprocess.run([self.binary, *args], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout, env=env)

    def new(self, name: str, gpu: str | None, high_mem: bool = False) -> tuple[str, str]:
        """One request: ok, auth, too_many, refused, or busy (outcome unknown)."""
        args = ["new", "-s", name, *(["--gpu", gpu] if gpu else []), *(["--high-mem"] if high_mem else [])]
        try:
            done = self._run(*args, timeout=self.request_seconds)
        except subprocess.TimeoutExpired:
            return "busy", "timeout"
        out = done.stdout + done.stderr
        if done.returncode == 0:
            return "ok", out
        if AUTH_ERROR.search(out):
            return "auth", out
        if TOO_MANY.search(out):
            return "too_many", out
        if REFUSED.search(done.stderr):
            return "refused", out
        return "busy", out

    def sessions(self) -> list | None:
        """The account's sessions; None when they could not be listed (not the same as none). Raises AuthError."""
        try:
            done = self._run("sessions")
        except subprocess.TimeoutExpired:
            return None
        if done.returncode != 0:
            out = (done.stderr + done.stdout).strip()[-300:]
            if AUTH_ERROR.search(out):
                raise AuthError(f"Colab authorisation failed: {out}")
            return None
        return SESSION_LINE.findall(done.stdout)

    def stop(self, name: str) -> None:
        """Asks once; whether the session is gone is confirmed by listing."""
        try:
            self._run("stop", "-s", name)
        except subprocess.TimeoutExpired:
            pass

    def usage(self) -> Usage | None:
        try:
            done = self._run("usage", timeout=60)
        except subprocess.TimeoutExpired:
            return None
        return parse_usage(done.stdout, time.time())


class Connection:
    """The one SSH connection to a runtime (a runtime takes one `colab ssh` at a time): an OpenSSH master whose
    ProxyCommand is `colab ssh --proxy-mode`; commands and rsync go through it and fail when it is down. No agent, X11
    or port forwarding: other users of the Colab account can reach the runtime's root."""

    def __init__(self, colab: str, identity: str, session: str, socket: Path, log_path: Path):
        self.colab, self.identity, self.session = colab, identity, session
        self.socket, self.log_path = socket, log_path
        self.master = None

    def _base(self) -> list:
        return ["ssh", "-o", f"ControlPath={self.socket}", "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR", "-o", "ForwardAgent=no",
                "-o", "ForwardX11=no", "-o", "ClearAllForwardings=yes", "-o", "IdentitiesOnly=yes",
                "-i", self.identity]

    def client(self) -> list:
        return [*self._base(), "-o", "ControlMaster=no", "-o", "BatchMode=yes", "-o", "ProxyCommand=false"]

    def open(self, within: float, force: bool = False) -> bool:
        """Starts the master; False when it is not up within `within` seconds. `force` passes --force to colab ssh,
        dropping an SSH session the runtime still holds from a connection that broke."""
        self.close()
        self.socket.parent.mkdir(parents=True, exist_ok=True)
        self.socket.unlink(missing_ok=True)
        proxy = shlex.join([self.colab, "ssh", "--proxy-mode", *(["--force"] if force else []), "-s", self.session,
                            "-i", self.identity])
        cmd = [*self._base(), "-o", f"ProxyCommand={proxy}", "-o", "ControlMaster=yes",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "-N", SSH_HOST]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "ab") as err:
            self.master = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err)
        deadline = time.monotonic() + within
        while time.monotonic() < deadline:
            if self.master.poll() is not None:
                return False
            if self._check():
                return True
            time.sleep(0.5)
        self.close()
        return False

    def _check(self) -> bool:
        done = subprocess.run([*self._base(), "-O", "check", SSH_HOST], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=30)
        return done.returncode == 0

    def alive(self) -> bool:
        return self.master is not None and self.master.poll() is None and self._check()

    def close(self) -> None:
        if self.master is None:
            return
        if self.master.poll() is None:
            subprocess.run([*self._base(), "-O", "exit", SSH_HOST], stdin=subprocess.DEVNULL, capture_output=True,
                           timeout=30)
            try:
                self.master.wait(10)
            except subprocess.TimeoutExpired:
                self.master.kill()
                self.master.wait()
        self.master = None

    def run(self, command: str, *, input: str | None = None, timeout: float = 600) -> str:
        try:
            done = subprocess.run([*self.client(), "-T", SSH_HOST, command], input=input, capture_output=True,
                                  text=True, timeout=timeout,
                                  stdin=None if input is not None else subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            raise RemoteError(f"timed out on the runtime: {command[:80]}") from e
        if done.returncode != 0:
            raise RemoteError(f"failed on the runtime ({done.returncode}): {command[:80]}: "
                              f"{(done.stderr or done.stdout).strip()[-500:]}")
        return done.stdout

    def script(self, body: str, *args: str, timeout: float = 600) -> str:
        return self.run("bash -s -- " + shlex.join(args), input=body, timeout=timeout)

    def send(self, local: Path, remote: str, timeout: float = 3600) -> None:
        """Streams a file to the runtime (colab's upload cannot take large files)."""
        with open(local, "rb") as f:
            try:
                done = subprocess.run([*self.client(), "-T", SSH_HOST, f"cat > {shlex.quote(remote)}"], stdin=f,
                                      capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired as e:
                raise RemoteError(f"sending {local.name} timed out") from e
        if done.returncode != 0:
            raise RemoteError(f"sending {local.name} failed: {done.stderr.decode(errors='replace')[-300:]}")

    def rsync(self, *args: str, timeout: float = 3600) -> None:
        cmd = ["rsync", "-a", "--modify-window=-1", "--timeout=300", "-e", shlex.join(self.client()), *args]
        try:
            done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise RemoteError("rsync timed out") from e
        if done.returncode != 0:
            raise RemoteError(f"rsync failed ({done.returncode}): {done.stderr.strip()[-500:]}")

    def remote(self, path: str) -> str:
        return f"{SSH_HOST}:{path}"


RCLONE_FLAGS = ("--transfers", "4", "--checkers", "8", "--tpslimit", "8", "--drive-chunk-size", "64M",
                "--contimeout", "60s", "--timeout", "5m", "--retries", "5", "--low-level-retries", "20")


class Drive:
    """rclone on a Drive remote (`<remote>:<path>`)."""

    def __init__(self, binary: str, target: str):
        self.binary, self.target = binary, target.rstrip("/")

    def _run(self, *args: str, timeout: float = 6 * 3600) -> subprocess.CompletedProcess:
        cmd = [self.binary, *args[:1], *RCLONE_FLAGS, *args[1:]]
        try:
            return subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise RemoteError(f"rclone {args[0]} timed out") from e

    def _ok(self, done, what):
        if done.returncode != 0:
            raise RemoteError(f"rclone {what} failed ({done.returncode}): {done.stderr.strip()[-500:]}")
        return done.stdout

    def path(self, relative: str) -> str:
        return f"{self.target}/{relative}" if relative else self.target

    def copy_tree(self, local: Path, relative: str, excludes=()) -> None:
        """Copies a directory up (new and changed files) and checks sizes and hashes of everything it holds."""
        flags = [x for e in excludes for x in ("--exclude", e)]
        self._ok(self._run("copy", *flags, str(local), self.path(relative)), "copy")
        self._ok(self._run("check", "--one-way", *flags, str(local), self.path(relative)), "check")

    def copy_file(self, local: Path, relative: str) -> None:
        self._ok(self._run("copyto", str(local), self.path(relative)), "copyto")

    def fetch_file(self, relative: str, local: Path) -> None:
        self._ok(self._run("copyto", self.path(relative), str(local)), "copyto")

    def sha256(self, relative: str) -> dict:
        """{path below `relative`: SHA-256} as Drive reports them; a file whose hash Drive does not give is hashed
        by downloading it."""
        out = self._ok(self._run("hashsum", "sha256", self.path(relative), timeout=3600), "hashsum")
        sums = {}
        for line in out.splitlines():
            digest, _, name = line.partition("  ")
            sums[name] = digest.strip()
        missing = [n for n, d in sums.items() if len(d) != 64]
        if missing:
            out = self._ok(self._run("hashsum", "sha256", "--download", self.path(relative), timeout=6 * 3600),
                           "hashsum --download")
            for line in out.splitlines():
                digest, _, name = line.partition("  ")
                if name in missing:
                    sums[name] = digest.strip()
        return sums

    def read(self, relative: str) -> str | None:
        done = self._run("cat", self.path(relative), timeout=600)
        if done.returncode in (3, 4):
            return None
        return self._ok(done, "cat")

    def write_text(self, relative: str, text: str, scratch: Path) -> None:
        scratch.write_text(text)
        try:
            self.copy_file(scratch, relative)
        finally:
            scratch.unlink(missing_ok=True)

    def delete(self, relative: str) -> None:
        self._ok(self._run("deletefile", self.path(relative), timeout=600), "deletefile")

    def listing(self, relative: str) -> dict:
        """{path: size} of every file below `relative` (empty when it does not exist)."""
        done = self._run("lsjson", "--recursive", "--files-only", self.path(relative), timeout=3600)
        if done.returncode == 3:
            return {}
        return {i["Path"]: int(i["Size"]) for i in json.loads(self._ok(done, "lsjson"))}
