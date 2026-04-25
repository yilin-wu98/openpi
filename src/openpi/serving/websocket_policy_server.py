import asyncio
import http
import logging
import time
import traceback

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy
import websockets.asyncio.server as _server
import websockets.frames

logger = logging.getLogger(__name__)


class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol. See websocket_client_policy.py for a client implementation.

    Currently only implements the `load` and `infer` methods.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
        default_num_samples: int = 1,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._default_num_samples = default_num_samples
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
            ping_interval=None,    # disable keepalive pings
            ping_timeout=None,     # disable ping timeouts
            close_timeout=30,      # graceful close
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()

        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                data = msgpack_numpy.unpackb(await websocket.recv())

                # Check if this is a reverse diffusion request
                if isinstance(data, dict) and data.get("request_type") == "reverse_diffusion":
                    obs = data["observation"]  # Extract the observation, not the entire data dict
                    clean_actions = data["clean_actions"]
                    num_steps = data.get("num_steps", 10)
                    
                    infer_time = time.monotonic()
                    result = self._policy.reverse_diffusion(obs, clean_actions, num_steps=num_steps)
                    infer_time = time.monotonic() - infer_time
                    
                    result["server_timing"] = {
                        "reverse_diffusion_ms": infer_time * 1000,
                    }
                    if prev_total_time is not None:
                        result["server_timing"]["prev_total_ms"] = prev_total_time * 1000
                    
                    await websocket.send(packer.pack(result))
                elif isinstance(data, dict) and data.get("request_type") == "infer_parallel":
                    obs = data["observation"]
                    num_samples = data.get("num_samples", self._default_num_samples)

                    infer_time = time.monotonic()
                    result = self._policy.infer_parallel(obs, num_samples=num_samples)
                    infer_time = time.monotonic() - infer_time

                    result["server_timing"] = {
                        "infer_ms": infer_time * 1000,
                    }
                    if prev_total_time is not None:
                        result["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                    await websocket.send(packer.pack(result))
                elif isinstance(data, dict) and data.get("request_type") == "infer_with_noise":
                    # Inference with specific noise
                    obs = data["observation"]
                    noise = data["noise"]
                    
                    infer_time = time.monotonic()
                    action = self._policy.infer(obs, noise=noise)
                    infer_time = time.monotonic() - infer_time
                    
                    action["server_timing"] = {
                        "infer_ms": infer_time * 1000,
                    }
                    if prev_total_time is not None:
                        action["server_timing"]["prev_total_ms"] = prev_total_time * 1000
                    
                    await websocket.send(packer.pack(action))
                elif isinstance(data, dict) and data.get("request_type") == "infer":
                    # Regular inference request
                    obs = data["observation"]
                    infer_time = time.monotonic()
                    action = self._policy.infer(obs)
                    infer_time = time.monotonic() - infer_time

                    action["server_timing"] = {
                        "infer_ms": infer_time * 1000,
                    }
                    if prev_total_time is not None:
                        action["server_timing"]["prev_total_ms"] = prev_total_time * 1000
                    
                    await websocket.send(packer.pack(action))
                else:
                    # Backward compatibility - assume data is the observation directly
                    obs = data
                    infer_time = time.monotonic()
                    action = self._policy.infer(obs)
                    infer_time = time.monotonic() - infer_time

                    action["server_timing"] = {
                        "infer_ms": infer_time * 1000,
                    }
                    if prev_total_time is not None:
                        # We can only record the last total time since we also want to include the send time.
                        action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                    await websocket.send(packer.pack(action))
                
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # Continue with the normal request handling.
    return None
