"""Why the rig cannot connect, or why its process died: plain-language checks for the operator log.

``connection_report(cfg)`` runs after a failed connect (in the rig process, which is idle then): for a
network PoKeys it compares the PC's addresses with the device's, pings it and broadcasts the PoKeys
discovery datagram; for USB it lists the PoKeys devices the PC sees. ``exit_reason(code)`` names a
process exit code. Every check is best effort and never raises.
"""
from __future__ import annotations

import ipaddress
import socket
import subprocess
import sys
from typing import Any

# Windows NTSTATUS codes a crashed process commonly exits with (multiprocessing reports them unsigned).
_NTSTATUS = {
    0xC0000005: "access violation (a native library such as a USB/HID driver crashed)",
    0xC000001D: "illegal instruction",
    0xC00000FD: "stack overflow",
    0xC0000409: "stack buffer overrun / fail-fast (a native library aborted)",
    0xC0000142: "DLL initialisation failed",
    0xC0000135: "a required DLL was not found",
    0xC000013A: "terminated by Ctrl+C / console close",
}


def exit_reason(code: int | None) -> str:
    if code is None:
        return "still running"
    if code == 0:
        return "exit code 0 (it stopped normally)"
    text = _NTSTATUS.get(code & 0xFFFFFFFF)
    if text:
        return f"exit code 0x{code & 0xFFFFFFFF:08X}: {text}"
    if code < 0:
        return f"killed by signal {-code}"
    if code == 1:
        return "exit code 1 (an unhandled Python error)"
    return f"exit code {code}"


def _local_ipv4() -> list[str]:
    found: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip not in found and not ip.startswith("127."):
                found.append(ip)
    except OSError:
        pass
    return found


def _route_source(host: str, port: int) -> str | None:
    """The local address Windows would send from to reach ``host`` (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((host, port))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def _ping(host: str, timeout_ms: int = 700) -> bool | None:
    args = (["ping", "-n", "1", "-w", str(timeout_ms), host] if sys.platform == "win32"
            else ["ping", "-c", "1", "-W", str(max(1, timeout_ms // 1000)), host])
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout_ms / 1000 + 3, creationflags=flags)
    except (OSError, subprocess.SubprocessError):
        return None
    # Windows ping returns 0 also for "Destination host unreachable" sent by the local stack.
    return r.returncode == 0 and "TTL=" in r.stdout.upper()


def _network(cfg) -> list[str]:
    from cartpole_rl.hardware.pokeys import discover_network   # imported via crane_ident.hw's sys.path

    dev = cfg.device
    host, port = str(dev.address), int(dev.port)
    lines = [f"Configured: {dev.connection.upper()} {host}:{port}, serial {dev.serial}, "
             f"{dev.timeout_ms} ms x {dev.retries + 1} attempt(s) (hardware config, section 'device')."]
    try:
        target = ipaddress.ip_address(host)
    except ValueError:
        target = None
        try:
            resolved = socket.gethostbyname(host)
            lines.append(f"{host} resolves to {resolved}.")
            target = ipaddress.ip_address(resolved)
        except OSError as error:
            lines.append(f"The name {host} does not resolve: {error}.")
    local = _local_ipv4()
    lines.append("This PC's IPv4 addresses: " + (", ".join(local) if local else "none (no network connection?)"))
    if target is not None:
        same = [ip for ip in local if ipaddress.ip_address(ip) in ipaddress.ip_network(f"{target}/24", strict=False)]
        if same:
            lines.append(f"Same subnet ({ipaddress.ip_network(f'{target}/24', strict=False)}) as this PC's {same[0]}: OK.")
        else:
            net = ipaddress.ip_network(f"{target}/24", strict=False)
            lines.append(f"PROBLEM: this PC has no address on {net}, so it cannot reach {host} directly. "
                         f"Plug the PC into the rig's network/switch, or give its adapter a static address in "
                         f"{net} (e.g. {net.network_address + 100}, mask 255.255.255.0).")
        src = _route_source(str(target), port)
        if src:
            lines.append(f"Windows would send to it from {src}.")
        pinged = _ping(str(target))
        if pinged is True:
            lines.append(f"{target} answers ping: the network path works, but no PoKeys reply on {dev.connection.upper()} "
                         f"{port}. Check the protocol (udp/tcp), that it is the PoKeys and not another device, and "
                         "that no other program (PoKeys configuration utility, another GUI) holds it.")
        elif pinged is False:
            lines.append(f"{target} does not answer ping: the PoKeys is off, unplugged, on another subnet, or has "
                         "a different address (see the discovery below). A firewall may also block ping.")
    try:
        found = discover_network(0.8)
    except Exception as error:         # noqa: BLE001
        found = None
        lines.append(f"Discovery broadcast failed: {error}")
    if found is not None:
        if not found:
            lines.append("No PoKeys answered the discovery broadcast on this PC's networks.")
        for d in found:
            mark = ""
            if dev.serial is not None and d.get("serial") == dev.serial and d.get("ip") != host:
                mark = f"  <- your serial: set device.address to {d.get('ip')} in the hardware config"
            lines.append(f"Found {d.get('hw_name')} serial {d.get('serial')} at {d.get('ip')} "
                         f"(firmware {d.get('firmware')}, {'DHCP' if d.get('dhcp') else 'static'}){mark}")
    return lines


def _usb(cfg) -> list[str]:
    from cartpole_rl.hardware.pokeys import enumerate_pokeys

    try:
        found = enumerate_pokeys()
    except Exception as error:         # noqa: BLE001
        return [f"Cannot list USB devices: {error} (is the 'hidapi' package installed?)"]
    if not found:
        return ["No PoKeys on USB: check the cable and the device power, or switch device.connection to udp "
                "for a network PoKeys."]
    return [f"PoKeys on USB: {d.get('product_string') or 'PoKeys'} serial {d.get('serial_number') or '?'}"
            for d in found]


def connection_report(cfg: Any) -> list[str]:
    """Plain-language checks after a failed connect; empty for the simulator."""
    if getattr(cfg, "backend", "") != "pokeys":
        return []
    try:
        return _usb(cfg) if cfg.device.connection == "usb" else _network(cfg)
    except Exception as error:         # noqa: BLE001
        return [f"(diagnosis failed: {type(error).__name__}: {error})"]


__all__ = ["connection_report", "exit_reason"]
