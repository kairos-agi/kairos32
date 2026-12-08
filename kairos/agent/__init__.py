# SPDX-License-Identifier: Apache-2.0
"""Standard interface between an agent and a Kairos world-action model (docs/AGENT_API.md).

- ``kairos.agent.server``: HTTP model service (GET /health, POST /predict) for one post-trained checkpoint
- ``kairos.agent.client``: ``KairosClient`` (HTTP) and ``LocalWam`` (in-process), same interface
- ``kairos.agent.tools``:  ``KairosAgentTools``: get_wam_status / observe_robot / propose_wam_actions /
  execute_chunk, with JSON tool schemas for function calling
"""
from kairos.agent.protocol import PROTOCOL

__all__ = ['PROTOCOL']
