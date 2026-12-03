"""ScholarDigestAI: make scientific papers understandable.

import scholar_digest as sd
result = sd.ask_sync("10.1038/s41586-021-03819-2", "What does Figure 1 show?",
                     sd.ReaderProfile(level="undergrad"))
print(result.answer.markdown)
"""

from scholar_digest.agent import Answer, Claim, ReaderProfile, Result, ask, ask_sync, load
from scholar_digest.paper import Figure, Paper, Section
from scholar_digest.research import RefNote

__all__ = [
    "Answer",
    "Claim",
    "Figure",
    "Paper",
    "ReaderProfile",
    "RefNote",
    "Result",
    "Section",
    "ask",
    "ask_sync",
    "load",
]
