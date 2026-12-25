"""A validator process that dies: it sends one recreate and is killed at one step of the exchange (test_recreate.py)."""

import asyncio
import os
import signal
import sys

import tests.conftest  # noqa: F401 - no chain, one event loop
from payload_models.payloads import ContainerCreateRequest
from services.ioc import ioc
from services.pod_layer_keep import LayerSession
from tests import lib

when, step, request = sys.argv[1:4]
ask = LayerSession.ask


def die():
    os.kill(os.getpid(), signal.SIGKILL)


async def ask_and_die(session, do, **arguments):
    if (when, do) == ("before", step):
        die()
    if (when, do) == ("during", step):
        asyncio.get_running_loop().call_later(0.05, die)  # the node has the command, its answer is not read
    answer = await ask(session, do, **arguments)
    if do == step:
        die()
    return answer


LayerSession.ask = ask_and_die
print(lib.run(ioc["ContainerService"].handle_container(ContainerCreateRequest.model_validate_json(request))))
