import logging
import time
from typing import Dict, Optional, Tuple, Union

import numpy as np
from typing_extensions import override
import websockets.sync.client

from openpi_client import base_policy as _base_policy
from openpi_client import msgpack_numpy


class WebsocketClientPolicy(_base_policy.BasePolicy):
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None, api_key: Optional[str] = None) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = msgpack_numpy.Packer()
        self._api_key = api_key
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri, compression=None, max_size=None, additional_headers=headers, open_timeout=60, close_timeout=30
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(5)

    @override
    def infer(self, obs: Dict, *, noise: Union[np.ndarray, None] = None, num_steps: int = 10, mode_sampling: bool = False) -> Dict:
        message = dict(obs)
        if noise is not None:
            message["noise"] = noise
        if mode_sampling:
            message["mode_sampling"] = True
        message["num_steps"] = num_steps
        
        packed_data = self._packer.pack(message)
        self._ws.send(packed_data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def infer_parallel(self, obs: Dict, num_samples: int = 8) -> Dict:
        """Request num_samples diverse action sequences from the server.

        The server computes the observation embeddings once and returns num_samples
        action trajectories produced with different noise draws.

        Args:
            obs: Observation dictionary (same format as infer).
            num_samples: Number of action samples to request from the server.

        Returns:
            Dictionary with:
              - "actions": np.ndarray of shape (num_samples, action_horizon, action_dim).
              - "actions_raw": same but before server-side output transforms.
              - "state": current robot state.
              - "server_timing" / "policy_timing": timing information.
        """
        message = {
            "request_type": "infer_parallel",
            "observation": dict(obs),
            "num_samples": num_samples,
        }
        packed_data = self._packer.pack(message)
        self._ws.send(packed_data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def reverse_diffusion(self, obs: Dict, raw_actions: np.ndarray, *, num_steps: int = 10) -> Dict:
        """Reverse the diffusion process via websocket.
        
        Args:
            obs: Observation dictionary containing images, state, and prompt
            raw_actions: Raw model-dimension action sequence to reverse (H, action_dim)
            num_steps: Number of integration steps for the reverse process
            
        Returns:
            Dictionary containing the recovered noise and timing information
        """
        message = dict(obs)
        message["raw_actions"] = raw_actions
        message["clean_actions"] = raw_actions
        message["num_steps"] = num_steps
        message["request_type"] = "reverse_diffusion"
        packed_data = self._packer.pack(message)
        self._ws.send(packed_data)
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in reverse diffusion server:\n{response}")
        return msgpack_numpy.unpackb(response)

    @override
    def reset(self) -> None:
        pass
