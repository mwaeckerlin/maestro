#!/usr/bin/env python3
"""Prints two /24 subnets no Docker network of this machine uses, such as
`10.213.7.0/24 10.213.8.0/24`, for the networks proxy and agent of
tests/homes/docker-compose.yml, whose subnets Maestro is configured with
before the stack starts. The search starts at an offset taken from the process
id, so runs that start together try different subnets first.

Usage: tests/homes/free-subnets.py
"""
import ipaddress
import json
import os
import subprocess
import sys

POOL = ipaddress.ip_network("10.213.0.0/16")


def used_subnets():
    ids = subprocess.run(["docker", "network", "ls", "-q"], capture_output=True, text=True, check=True).stdout.split()
    if not ids:
        return []
    networks = json.loads(subprocess.run(["docker", "network", "inspect", *ids],
                                         capture_output=True, text=True, check=True).stdout)
    subnets = []
    for network in networks:
        for config in (network.get("IPAM") or {}).get("Config") or []:
            if config.get("Subnet"):
                subnets.append(ipaddress.ip_network(config["Subnet"], strict=False))
    return subnets


def main():
    try:
        used = used_subnets()
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        sys.exit(f"the subnets of the Docker networks could not be read: {error}")
    candidates = list(POOL.subnets(new_prefix=24))
    start = os.getpid() % len(candidates)
    free = [subnet for subnet in candidates[start:] + candidates[:start]
            if not any(subnet.version == other.version and subnet.overlaps(other) for other in used)]
    if len(free) < 2:
        sys.exit(f"{POOL} has no two free /24 subnets left")
    print(free[0], free[1])


if __name__ == "__main__":
    main()
