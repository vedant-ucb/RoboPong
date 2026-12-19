"""Direct Robotiq Hand-E control through the URCap socket (port 63352).

This is the same socket the course `enable_gripper` node uses, but it lets us set
POS/FOR/SPE and read back POS/OBJ, which /toggle_gripper cannot. One persistent
connection keeps the release command fast (no ROS service round trip).

Do not mix this with /toggle_gripper in the same run: that node tracks open/closed
in its own variable and would get out of sync. Every run here ends with the jaws open,
which matches that node's default state; call /reset_gripper if in doubt.
"""

import os
import socket
import time

from ur7e_throw.grip import grip_accepted, grip_target_count

URCAP_PORT = 63352
STALE_GUARD_SECONDS = 0.25


class GripperError(RuntimeError):
    pass


class HandE:
    def __init__(self, robot_ip=None, port=URCAP_PORT, timeout=1.0):
        robot_ip = robot_ip or os.environ.get("EE106_UR_ROBOT_IP")
        if not robot_ip:
            raise GripperError("Robot IP unknown: set EE106_UR_ROBOT_IP or pass --robot-ip")
        try:
            self._sock = socket.create_connection((robot_ip, port), timeout=timeout)
        except OSError as exc:
            raise GripperError(f"Cannot reach gripper URCap at {robot_ip}:{port}: {exc}") from exc
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._buffer = b""
        self._pending_acks = 0

    def close(self):
        try:
            self._drain_acks()
        except (OSError, GripperError):
            pass
        self._sock.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- low level ----

    # The URCap answers SET with a bare b"ack" (no newline) and GET with
    # b"VAR value\n", so replies are parsed from a byte buffer, not by lines.

    def _receive(self):
        try:
            data = self._sock.recv(1024)
        except OSError as exc:
            raise GripperError(f"Gripper socket read failed: {exc}") from exc
        if not data:
            raise GripperError("Gripper socket closed by the robot")
        self._buffer += data

    def _skip_whitespace(self):
        while not self._buffer.lstrip():
            self._buffer = b""
            self._receive()
        self._buffer = self._buffer.lstrip()

    def _read_ack(self):
        self._skip_whitespace()
        while len(self._buffer) < 3 and b"ack".startswith(self._buffer):
            self._receive()
        if not self._buffer.startswith(b"ack"):
            raise GripperError(f"Gripper rejected a command: {self._buffer!r}")
        self._buffer = self._buffer[3:]

    def _read_line(self):
        self._skip_whitespace()
        while b"\n" not in self._buffer:
            self._receive()
        line, self._buffer = self._buffer.split(b"\n", 1)
        return line.decode("ascii", errors="replace").strip()

    def _drain_acks(self):
        while self._pending_acks:
            self._pending_acks -= 1
            self._read_ack()

    def set(self, values, wait_ack=True):
        # One line, several variables: "SET SPE 255 FOR 0 POS 56". The URCap applies
        # them together and answers a single "ack".
        self._drain_acks()
        fields = " ".join(f"{key} {int(value)}" for key, value in values.items())
        self._sock.sendall(f"SET {fields}\n".encode("ascii"))
        self._pending_acks += 1
        if wait_ack:
            self._drain_acks()

    def get(self, variable):
        self._drain_acks()
        variable = variable.upper()
        self._sock.sendall(f"GET {variable}\n".encode("ascii"))
        reply = self._read_line().split()
        if len(reply) != 2 or reply[0] != variable:
            raise GripperError(f"Unexpected reply to GET {variable}: {' '.join(reply)!r}")
        return int(reply[1])

    # ---- high level ----

    def require_active(self):
        # STA 3 = activation complete. The course enable_gripper node activates it.
        status = self.get("STA")
        if status != 3:
            raise GripperError(
                f"Gripper is not activated (STA={status}); call /reset_gripper first"
            )
        if self.get("FLT") != 0:
            raise GripperError(f"Gripper reports fault FLT={self.get('FLT')}")

    def move(self, count, speed, force, timeout=3.0):
        """Command a position and wait for the motion to finish. Returns final OBJ status."""
        self.set({"SPE": speed, "FOR": force, "POS": count})
        start = time.monotonic()
        # OBJ keeps the previous motion's result until the new request is latched.
        # Wait for PRE to echo our request, then for the motion (OBJ 0) to end. If no
        # motion is ever seen (already there), trust OBJ after STALE_GUARD seconds.
        saw_motion = False
        while time.monotonic() - start < timeout:
            if self.get("PRE") == count:
                obj = self.get("OBJ")
                if obj == 0:
                    saw_motion = True
                elif saw_motion or time.monotonic() - start > STALE_GUARD_SECONDS:
                    return obj
            time.sleep(0.005)
        raise GripperError(f"Gripper did not finish moving to POS {count} within {timeout} s")

    def open(self, gc, wait=True):
        if wait:
            return self.move(gc.open_count, gc.speed, gc.force)
        # Release path: fire the command and return immediately; the ack is read later.
        self.set({"SPE": 255, "POS": gc.open_count}, wait_ack=False)
        return None

    def open_to(self, count):
        # Release path: fire the command and return immediately; the ack is read later.
        self.set({"SPE": 255, "POS": count}, wait_ack=False)

    def grip_ball(self, gc):
        """Close on the ball. Returns (accepted, width_mm, reason); opens again if rejected."""
        target = grip_target_count(gc)
        obj = self.move(target, gc.speed, gc.force)
        contact = self.get("POS")
        accepted, width, reason = grip_accepted(obj, contact, gc)
        reason += f" [OBJ {obj}, POS {contact}, request POS {target}]"
        if not accepted:
            self.open(gc)
        return accepted, width, reason
