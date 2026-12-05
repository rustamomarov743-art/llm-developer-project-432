from dataclasses import dataclass

from app.agents.prompts import AgentPrompt, injection_detection_prompt
from app.llm.client import run_agent
from app.services.json_utils import parse_llm_json
from app.services.security import injection_rule_matches


@dataclass
class InjectionVerdict:
    suspicious: bool
    reason: str = ""


def detect_injection_regex(text: str) -> InjectionVerdict:
    matches = injection_rule_matches(text)
    if matches:
        return InjectionVerdict(True, reason=f"regex: {', '.join(matches)}")
    return InjectionVerdict(False)


async def detect_injection_llm(text: str) -> InjectionVerdict:
    agent = AgentPrompt("InjectionDetector", injection_detection_prompt(""))
    output = await run_agent(agent, "ФРАГМЕНТ:\n" + text[:4000])
    if isinstance(output, InjectionVerdict):
        return output
    payload = parse_llm_json(output)
    suspicious = payload.get("is_injection", payload.get("injection"))
    if type(suspicious) is not bool:
        raise ValueError("Invalid injection verdict")
    return InjectionVerdict(suspicious, str(payload.get("reason", "")))
