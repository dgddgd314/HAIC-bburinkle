"""Serve a trained M5 policy through the team's SSH tunnel."""

import argparse

from openpi.policies.policy_config import create_trained_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer
from openpi.training.config import get_config


def main():
    """Restore the requested checkpoint and serve requests on loopback."""
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--port", type=int, default=18055)
    args = parser.parse_args()
    policy = create_trained_policy(get_config("pi05_haic_m5_lora"), args.checkpoint)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port).serve_forever()


if __name__ == "__main__":
    main()
