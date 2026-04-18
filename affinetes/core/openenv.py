"""OpenEnv shared protocol models.

This module is intended to be usable in two contexts:
1) Host-side Python (normal affinetes package).
2) Environment containers (via minimal package injection under /app/affinetes).
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class OpenEnvResponse:
    """OpenEnv unified response for reset/step/state.

    This is the standard return type for all OpenEnv methods.
    HTTP layer will automatically serialize to JSON.
    """
    observation: str
    reward: float = 0.0
    done: bool = False
    truncated: bool = False
    episode_id: Optional[str] = None
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for JSON serialization."""
        return {
            "observation": self.observation,
            "reward": self.reward,
            "done": self.done,
            "truncated": self.truncated,
            "episode_id": self.episode_id,
            "info": self.info,
        }


@dataclass
class OpenEnvCheckpointRef:
    """Metadata for a saved checkpoint."""

    checkpoint_id: str
    episode_id: str
    created_at: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "episode_id": self.episode_id,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


@dataclass
class OpenEnvStateResponse:
    """Read-only state summary for an active episode."""

    observation: str
    episode_id: Optional[str] = None
    done: bool = False
    truncated: bool = False
    checkpoint_capable: bool = False
    latest_checkpoint_id: str = ""
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation": self.observation,
            "episode_id": self.episode_id,
            "done": self.done,
            "truncated": self.truncated,
            "checkpoint_capable": self.checkpoint_capable,
            "latest_checkpoint_id": self.latest_checkpoint_id,
            "info": self.info,
        }


@dataclass
class OpenEnvCheckpointResponse:
    """Response for checkpoint creation."""

    episode_id: Optional[str] = None
    checkpoint_id: str = ""
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "checkpoint_id": self.checkpoint_id,
            "info": self.info,
        }


@dataclass
class OpenEnvRestoreResponse:
    """Response for restoring a checkpoint."""

    observation: str
    episode_id: Optional[str] = None
    checkpoint_id: str = ""
    done: bool = False
    truncated: bool = False
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation": self.observation,
            "episode_id": self.episode_id,
            "checkpoint_id": self.checkpoint_id,
            "done": self.done,
            "truncated": self.truncated,
            "info": self.info,
        }

