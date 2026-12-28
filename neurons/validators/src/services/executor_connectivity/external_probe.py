import logging

import aiohttp
from services.executor_connectivity.models import PortPair
from services.node_host import resolve_node_host

from core.config import settings
from services.node_host import trusted_session

logger = logging.getLogger(__name__)

PROBER_TIMEOUT = aiohttp.ClientTimeout(total=20)
# some home routers block an address that opens about 15 ports, for about an hour
ROUTER_SAFE_PORTS = 10
# that long after a larger request of ours, a sample that reaches nothing may be such a block, not the node. Shorter than
# the two hours between port tests: another node at the same address that is closed to renters is still caught
OWN_BLOCK_SECONDS = 90 * 60


class ExternalPortProbe:
    """Fetches test ports from outside the validator's network (DAH-4537).

    A host that admits only the validator's address passes our own probe while every renter times
    out (ticket-0491). The prober is an AWS Lambda behind a function URL, so its source address is
    AWS's shared egress, not one a host can allow alone. Source: `external_prober/lambda_function.py`.
    """

    def __init__(self, url: str, token: str, redis):
        self.url = url
        self.token = token
        self.redis = redis

    async def reached(self, host: str, ports: list[PortPair], token: str) -> list[PortPair] | None:
        """The ports whose listener answered the outside fetch; None when the prober itself failed
        or our own larger request may have got it blocked, which is never a verdict on the node."""
        address = await _address(host)
        if address is None:
            logger.warning("external port prober skipped: %s has no single public address", host)
            return None
        body = {"targets": [{"host": address, "port": p.external} for p in ports], "timeout": 3}
        own_block_key = f"external_probe_own_block:{address}"
        try:
            if len(ports) > ROUTER_SAFE_PORTS:
                await self.redis.set(own_block_key, "1", ex=OWN_BLOCK_SECONDS)
            async with trusted_session(timeout=PROBER_TIMEOUT) as session:
                async with session.post(
                    self.url, json=body, headers={"Authorization": f"Bearer {self.token}"}
                ) as resp:
                    if resp.status != 200:
                        logger.warning("external port prober answered %s", resp.status)
                        return None
                    results = (await resp.json(content_type=None))["results"]
            answered = [p for p, r in zip(ports, results) if (r.get("body") or "").strip() == f"{token}:{p.internal}"]
            if not answered and await self.redis.get(own_block_key):
                return None
        except Exception as e:
            logger.warning("external port prober failed: %s", e)
            return None
        return answered


async def _address(host: str) -> str | None:
    """The prober takes IP literals only. A node registered by DNS name is probed at its address only when the
    name resolves to exactly one public address: the validator's own test tries every address, so one sampled
    address of several could flag a node a renter still reaches."""
    try:
        infos = await resolve_node_host(host, 0)
    except OSError:
        return None
    if not infos:
        return host  # an IP literal
    addresses = {info[4][0] for info in infos}
    return addresses.pop() if len(addresses) == 1 else None


def external_port_probe(redis) -> ExternalPortProbe | None:
    if not settings.EXTERNAL_PORT_PROBE_URL:
        return None
    return ExternalPortProbe(settings.EXTERNAL_PORT_PROBE_URL, settings.EXTERNAL_PORT_PROBE_TOKEN, redis)
