"""Reply gate: heuristic by default, optional local llama.cpp classifier."""

import os
import re
import shutil
import subprocess


NOT_ANSWER = re.compile(
    r"sign in|sign up|log in|verify you|just a moment|checking your browser"
    r"|confirm your age|rate limit|too many requests|something went wrong"
    r"|unable to (?:respond|complete)|an error occurred|failed to (?:send|generate)"
    r"|please wait|loading",
    re.IGNORECASE,
)
BOILERPLATE = re.compile(
    r"can make mistakes|double-check|verify important information"
    r"|may produce inaccurate",
    re.IGNORECASE,
)


def looks_real(reply: str, message: str) -> bool:
    """A genuine model turn: prose, not a gate, an error page or an echo."""
    text = " ".join(reply.split())
    if len(text) < 12 or text.count(" ") < 3:
        return False
    if NOT_ANSWER.search(text):
        return False
    if BOILERPLATE.search(text) and text.count(" ") < 12:
        return False
    stripped = " ".join(message.lower().split()).strip(" .!?")
    if text.lower().strip(" .!?") == stripped:
        return False
    if text.lower().startswith(("you said", "i said")):
        return False
    return True


class HeuristicGate:
    """Fast structural gate: prose vs gate page, error text or echo."""

    def check(self, reply: str, message: str) -> bool:
        return looks_real(reply, message)


class LlamaGate(HeuristicGate):
    """Heuristic first, then a tiny local LLM judges replies that pass.

    Enabled when llama-completion (llama.cpp) is installed and
    GUEST_QA_MODEL points at a local GGUF model, per LOCAL.md.
    """

    def __init__(self, model_path: str):
        self.model = model_path
        self.bin = shutil.which("llama-completion")

    @property
    def available(self):
        return bool(self.bin and os.path.isfile(self.model))

    def check(self, reply: str, message: str) -> bool:
        if not self.available or not HeuristicGate().check(reply, message):
            return False
        prompt = (
            "<|im_start|>system\nYou judge chatbot replies. Answer YES if the "
            "reply is a genuine conversational answer to the question, NO if "
            "it is an error, a login or verification wall, or unrelated "
            "filler. Answer with one word.<|im_end|>\n"
            "<|im_start|>user\n"
            f"Question: {message[:400]}\nReply: {reply[:800]}\n"
            "Is this a genuine answer? <|im_end|>\n<|im_start|>assistant\n"
        )
        try:
            out = subprocess.run(
                [self.bin, "-m", self.model, "-p", prompt, "-n", "4"],
                capture_output=True,
                text=True,
                timeout=20,
            )
        except (OSError, subprocess.TimeoutExpired):
            return True
        verdict = out.stdout.strip().upper()
        return verdict.startswith("YES") or not verdict

    def rank(self, message: str, candidates: list[str]):
        """Return the index of the best answer, or None to defer to consensus."""
        if not self.available or len(candidates) < 2:
            return None
        listing = "\n".join(
            f"{i + 1}. {text[:500]}" for i, text in enumerate(candidates)
        )
        prompt = (
            "<|im_start|>system\nYou compare chatbot answers. Choose the most "
            "helpful, accurate and complete answer for the question. Reply with "
            "only the number of the best answer.<|im_end|>\n"
            "<|im_start|>user\n"
            f"Question: {message[:400]}\n\n{listing}\n\n"
            "Best answer number: <|im_end|>\n<|im_start|>assistant\n"
        )
        try:
            out = subprocess.run(
                [self.bin, "-m", self.model, "-p", prompt, "-n", "4"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        match = re.search(r"\d+", out.stdout)
        if not match:
            return None
        index = int(match.group()) - 1
        return index if 0 <= index < len(candidates) else None


def get_gate():
    model = os.environ.get("GUEST_QA_MODEL")
    if model:
        gate = LlamaGate(model)
        if gate.available:
            return gate
    return HeuristicGate()
