"""Public plug-and-play API for ReasonLab Universal."""

from abstractions import Abstraction, AbstractionLibrary
from copilot_adapter import CopilotCLI, ModelResponse
from providers import AgentProvider, CommandProvider, OpenAICompatibleProvider
from repository import FileRecord, RepositoryIndex
from repository_agent import RepositoryAgent, ValidationReport
from search_control import SearchController, StrategyStats

__version__ = "0.1.0"

__all__ = [
    "Abstraction",
    "AbstractionLibrary",
    "AgentProvider",
    "CommandProvider",
    "CopilotCLI",
    "FileRecord",
    "ModelResponse",
    "OpenAICompatibleProvider",
    "RepositoryAgent",
    "RepositoryIndex",
    "SearchController",
    "StrategyStats",
    "ValidationReport",
]
