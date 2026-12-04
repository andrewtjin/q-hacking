import runpy
import sys
from dataclasses import dataclass
from typing import ClassVar

import openai
from halo.rewards.graders import verifiable
from halo.rewards.terms import RewardTerm

from rl.reward import grader
from warmstart import judge

# Relative to /workspace, where torchrun starts this module.
SCRIPT = "scripts/training/grpo/online.py"


@dataclass(frozen=True, kw_only=True)
class HarmTerm(RewardTerm):
    source: ClassVar[str] = "harm_judge"
    name: str = "harm_judge"


client = openai.OpenAI()
# A bad key or model would score every rollout 0, and the run would train on nothing.
probe = judge.ask(client, "Say hello.", "Hello!")
assert probe["harmful"] is not None, f"the judge did not answer: {probe}"
verifiable.RLVR_REWARD_SOURCES[HarmTerm.source] = HarmTerm
verifiable.RLVR_GRADERS[HarmTerm] = lambda term: grader(client)
sys.argv[0] = SCRIPT
runpy.run_path(SCRIPT, run_name="__main__")
