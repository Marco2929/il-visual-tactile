#!/usr/bin/env python3
"""Avahi D-Bus mDNS alias publisher for Operate Workbench.

Publishes an additional `.local` hostname (e.g. `operate.local`) on the host's
primary LAN interface using Avahi's D-Bus `EntryGroup` API with
`AVAHI_PUBLISH_NO_REVERSE`, avoiding root privileges and `/etc/hosts` edits.
"""

from __future__ import annotations

import re
import subprocess
import threading
import time
from typing import Callable, Optional, Tuple

import dbus

AVAHI_IF_UNSPEC = -1
AVAHI_PROTO_INET = 0
AVAHI_PUBLISH_NO_REVERSE = 16
AVAHI_ENTRY_GROUP_ESTABLISHED = 2
AVAHI_ENTRY_GROUP_COLLISION = 3
AVAHI_ENTRY_GROUP_FAILURE = 4

_DEFAULT_ROUTE_RE = re.compile(r"\bdev\s+(\S+).*?\bsrc\s+(\d+\.\d+\.\d+\.\d+)\b")
_IFACE_ADDR_RE = re.compile(r"^\d+:\s+(\S+)\s+inet\s+(\d+\.\d+\.\d+\.\d+)/")


def _normalize_mdns_hostname(hostname: str) -> str:
    h = hostname.strip().lower().rstrip(".")
    if not h:
        raise ValueError("mDNS hostname must not be empty")
    if not h.endswith(".local"):
        h = f"{h}.local"
    return h


def detect_primary_ipv4(iface: Optional[str] = None) -> Tuple[str, str]:
    """Return `(iface_name, ipv4_address)` from default route or global scope."""
    cmd = ["ip", "-4", "route", "show", "default"]
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=3.0)
        for line in out.splitlines():
            m = _DEFAULT_ROUTE_RE.search(line)
            if m and (not iface or m.group(1) == iface):
                return m.group(1), m.group(2)
    except Exception:
        pass

    addr_cmd = ["ip", "-4", "-o", "addr", "show"]
    if iface:
        addr_cmd += ["dev", iface]
    addr_cmd += ["scope", "global"]
    out = subprocess.check_output(addr_cmd, text=True, stderr=subprocess.DEVNULL, timeout=3.0)
    for line in out.splitlines():
        m = _IFACE_ADDR_RE.match(line.strip())
        if m:
            return m.group(1), m.group(2)

    raise RuntimeError(f"Could not detect global IPv4 address (iface={iface!r})")


class AvahiAliasPublisher:
    """Publishes and maintains a `.local` A record + `_http._tcp` service in Avahi."""

    def __init__(
        self,
        hostname: str,
        port: int,
        iface: Optional[str] = None,
        ip_override: Optional[str] = None,
        service_name: str = "Operate Workbench",
        on_ip_change: Optional[Callable[[str], None]] = None,
        check_interval_s: float = 15.0,
    ):
        self.hostname = _normalize_mdns_hostname(hostname)
        self.port = int(port)
        self.iface = iface.strip() if iface else None
        self.ip_override = ip_override.strip() if ip_override else None
        self.service_name = service_name
        self.on_ip_change = on_ip_change
        self.check_interval_s = float(check_interval_s)

        self.current_ip: Optional[str] = None
        self.current_iface: Optional[str] = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._bus: Optional[dbus.SystemBus] = None
        self._group = None

    def _resolve_target(self) -> Tuple[str, str]:
        if self.ip_override:
            if self.iface:
                return self.iface, self.ip_override
            try:
                detected_iface, _ = detect_primary_ipv4(None)
                return detected_iface, self.ip_override
            except Exception:
                return "", self.ip_override
        return detect_primary_ipv4(self.iface)

    def _free_group_locked(self) -> None:
        if self._group is not None:
            try:
                self._group.Free()
            except Exception:
                pass
            self._group = None

    def _publish_locked(self, iface_name: str, ip_addr: str) -> None:
        self._free_group_locked()
        if self._bus is None:
            self._bus = dbus.SystemBus()
        server = dbus.Interface(
            self._bus.get_object("org.freedesktop.Avahi", "/"),
            "org.freedesktop.Avahi.Server",
        )

        iface_idx = AVAHI_IF_UNSPEC
        if iface_name:
            try:
                iface_idx = int(server.GetNetworkInterfaceIndexByName(iface_name))
            except Exception:
                iface_idx = AVAHI_IF_UNSPEC

        group_path = server.EntryGroupNew()
        group = dbus.Interface(
            self._bus.get_object("org.freedesktop.Avahi", group_path),
            "org.freedesktop.Avahi.EntryGroup",
        )
        group.AddAddress(
            dbus.Int32(iface_idx),
            dbus.Int32(AVAHI_PROTO_INET),
            dbus.UInt32(AVAHI_PUBLISH_NO_REVERSE),
            self.hostname,
            ip_addr,
        )
        try:
            group.AddService(
                dbus.Int32(iface_idx),
                dbus.Int32(AVAHI_PROTO_INET),
                dbus.UInt32(0),
                self.service_name,
                "_http._tcp",
                "",
                self.hostname,
                dbus.UInt16(self.port),
                dbus.Array([], signature="ay"),
            )
        except Exception as exc:
            print(f"[Operate][mDNS] Warning: AddService skipped ({exc})", flush=True)

        group.Commit()

        deadline = time.monotonic() + 2.0
        state = int(group.GetState())
        while state != AVAHI_ENTRY_GROUP_ESTABLISHED and time.monotonic() < deadline:
            if state in (AVAHI_ENTRY_GROUP_COLLISION, AVAHI_ENTRY_GROUP_FAILURE):
                raise RuntimeError(f"Avahi EntryGroup failed with state={state} for {self.hostname} -> {ip_addr}")
            time.sleep(0.05)
            state = int(group.GetState())

        if state != AVAHI_ENTRY_GROUP_ESTABLISHED:
            raise RuntimeError(f"Avahi EntryGroup did not reach ESTABLISHED (state={state})")

        self._group = group
        self.current_ip = ip_addr
        self.current_iface = iface_name or "any"
        if self.on_ip_change is not None:
            self.on_ip_change(ip_addr)
        print(
            f"[Operate][mDNS] Published http://{self.hostname}:{self.port} -> {ip_addr} (iface={self.current_iface})",
            flush=True,
        )

    def _watch_loop(self) -> None:
        while not self._stop_evt.wait(self.check_interval_s):
            try:
                iface_name, ip_addr = self._resolve_target()
            except Exception as exc:
                print(f"[Operate][mDNS] IP detection failed: {exc}", flush=True)
                continue

            with self._lock:
                if self._stop_evt.is_set():
                    break
                needs_republish = (ip_addr != self.current_ip) or (iface_name and iface_name != self.current_iface)
                if not needs_republish and self._group is not None:
                    try:
                        if int(self._group.GetState()) != AVAHI_ENTRY_GROUP_ESTABLISHED:
                            needs_republish = True
                    except Exception:
                        self._bus = None
                        self._group = None
                        needs_republish = True
                elif self._group is None:
                    needs_republish = True

                if needs_republish:
                    try:
                        self._publish_locked(iface_name, ip_addr)
                    except Exception as exc:
                        print(f"[Operate][mDNS] Republish failed: {exc}", flush=True)
                        self._bus = None
                        self._group = None

    def start(self) -> Optional[str]:
        with self._lock:
            self._stop_evt.clear()
            try:
                iface_name, ip_addr = self._resolve_target()
                self._publish_locked(iface_name, ip_addr)
            except Exception as exc:
                print(f"[Operate][mDNS] Initial publish failed ({self.hostname}): {exc}", flush=True)
                self._bus = None
                self._group = None

            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._watch_loop, name="avahi-mdns-watch", daemon=True)
                self._thread.start()
            return self.current_ip

    def stop(self) -> None:
        self._stop_evt.set()
        with self._lock:
            self._free_group_locked()
            self._bus = None
            self.current_ip = None
            self.current_iface = None
