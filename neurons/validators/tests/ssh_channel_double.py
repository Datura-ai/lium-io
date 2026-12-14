from unittest.mock import AsyncMock, Mock


def create_process_answering_through(run):
    """`create_process` for an SSH double that answers through `run`: a bounded host command opens its channel with
    create_process and waits on it, as asyncssh's run() does inside."""

    async def create_process(command, *args, **kwargs):
        # input= (a command fed on stdin) reaches `run` as asyncssh's run(input=) would pass it
        result = await run(command, input=kwargs["input"]) if "input" in kwargs else await run(command)
        return Mock(wait=AsyncMock(return_value=result), wait_closed=AsyncMock(), close=Mock())

    return create_process
