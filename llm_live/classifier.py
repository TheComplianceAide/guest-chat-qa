"""Reply gate & ranker: heuristic filter + optional fast local llama.cpp judge."""

import asyncio
import difflib
import os
import re
import shutil
import subprocess

PROBE_PROMPT = (
    "What is the capital of France and what is 17 plus 25? "
    "Answer in one short sentence."
)

NOT_ANSWER = re.compile(
    r"sign in|sign up|log in|verify you|just a moment|checking your browser"
    r"|confirm your age|rate limit|too many requests|something went wrong"
    r"|unable to (?:respond|complete)|an error occurred|failed to (?:send|generate)"
    r"|please wait|loading\.\.\.|api[\s_-]*key|paste your .*key|enter your .*key"
    r"|provide .*key|out of credits|get one at https?://|buy credits|upgrade to pro"
    r"|subscription required|create an? (?:free )?account|quota exceeded"
    r"|no gpu available|zero ?gpu.*quota|\(no reply\)|shortened your query"
    r"|more results from \d+ other publishers|generate answer$",
    re.IGNORECASE,
)
BOILERPLATE = re.compile(
    r"can make mistakes|double-check|verify important information"
    r"|may produce inaccurate|conversation encrypted",
    re.IGNORECASE,
)

CHROME_PREFIX = re.compile(
    r"^(?:thought this through and checked [^\n]+|"
    r"worked through your question[^\n]*|"
    r"gemini said|chatgpt said|assistant:?)\s*",
    re.IGNORECASE,
)
CHROME_SUFFIX = re.compile(
    r"\s*(?:conversation encrypted|lumo can make mistakes\.?[^\n]*)$",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def clean_reply(reply: str, message: str) -> str:
    """Strip echoed user prompt and known site chrome without losing newlines."""
    text = (reply or "").strip()
    if not text:
        return ""
    msg = (message or "").strip()
    if msg and text.lower().startswith(msg.lower()):
        text = text[len(msg):].lstrip(" \n.:;-")
    else:
        first_line = msg.splitlines()[0].strip() if msg else ""
        if len(first_line) >= 16 and text.lower().startswith(first_line.lower()):
            text = text[len(first_line):].lstrip(" \n.:;-")
    text = CHROME_PREFIX.sub("", text).strip()
    text = CHROME_SUFFIX.sub("", text).strip()
    return text


def is_echo(reply: str, message: str) -> bool:
    """Return True if reply is just echoing or truncating the user's prompt."""
    r_norm = _norm(reply)
    m_norm = _norm(message)
    if not r_norm or not m_norm:
        return False
    if r_norm == m_norm:
        return True
    if len(r_norm) >= 10 and r_norm in m_norm:
        return True
    prefix_len = min(len(m_norm), 40)
    if prefix_len >= 16 and r_norm.startswith(m_norm[:prefix_len]):
        remainder = r_norm[len(m_norm):].strip() if r_norm.startswith(m_norm) else ""
        if len(remainder) < 12:
            return True
    if difflib.SequenceMatcher(None, r_norm[:300], m_norm[:300]).ratio() > 0.78:
        return True
    return False


def looks_real(reply: str, message: str) -> bool:
    """A genuine model turn: prose, not a gate, an error page or an echo."""
    cleaned = clean_reply(reply, message)
    text = " ".join(cleaned.split())
    if len(text) < 12 or text.count(" ") < 2:
        return False
    if NOT_ANSWER.search(text):
        return False
    if BOILERPLATE.search(text) and text.count(" ") < 12:
        return False
    if is_echo(text, message):
        return False
    if text.lower().startswith(("you said", "i said")):
        return False
    return True


def verify_probe_reply(reply: str) -> bool:
    """Ground-truth check for PROBE_PROMPT: must mention Paris and 42."""
    cleaned = clean_reply(reply, PROBE_PROMPT)
    if not looks_real(cleaned, PROBE_PROMPT):
        return False
    low = cleaned.lower()
    return "paris" in low and ("42" in low or "forty-two" in low or "forty two" in low)


class HeuristicGate:
    """Fast structural gate: prose vs gate page, error text or echo."""

    available = False

    def check(self, reply: str, message: str) -> bool:
        return looks_real(reply, message)

    async def acheck(self, reply: str, message: str) -> bool:
        return self.check(reply, message)

    def rank(self, message: str, candidates: list[str]):
        return None

    async def arank(self, message: str, candidates: list[str]):
        return None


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

    def _cmd(self, prompt: str, n_predict: int = 8) -> list[str]:
        return [
            self.bin,
            "-m",
            self.model,
            "-c",
            "1536",
            "-t",
            "3",
            "-ngl",
            "0",
            "--no-warmup",
            "-n",
            str(n_predict),
            "--temp",
            "0",
            "--no-display-prompt",
            "--simple-io",
            "--no-conversation",
            "-p",
            prompt,
        ]

    def _check_prompt(self, reply: str, message: str) -> str:
        return (
            "<|im_start|>system\nYou judge chatbot replies. Answer YES if the "
            "reply directly answers the user's question. Answer NO if it is "
            "an error, asks for an API key or login, repeats the question, "
            "or is search-engine snippet junk. Reply with only YES or NO."
            "<|im_end|>\n<|im_start|>user\n"
            f"Question: {message[:350]}\nReply: {reply[:700]}\n"
            "Genuine answer (YES or NO)?<|im_end|>\n<|im_start|>assistant\n"
        )

    def _rank_prompt(self, message: str, candidates: list[str]) -> str:
        listing = "\n".join(
            f"{i + 1}. {text[:420]}" for i, text in enumerate(candidates)
        )
        return (
            "<|im_start|>system\nYou compare candidate AI responses (text answers "
            "or [TOOL] calls). Choose the single most accurate, complete, and "
            "actionable response to the request. Prefer valid tool calls when "
            "the user asks to create/edit/run files. Reply with ONLY the number "
            "of the best response.<|im_end|>\n"
            "<|im_start|>user\n"
            f"Request: {message[-400:]}\n\n{listing}\n\n"
            "Best response number:<|im_end|>\n<|im_start|>assistant\n"
        )

    @staticmethod
    def _clean_out(raw: str) -> str:
        return re.sub(r"\s*\[end of text\]\s*$", "", raw).strip()

    def check(self, reply: str, message: str) -> bool:
        cleaned = clean_reply(reply, message)
        if not looks_real(cleaned, message):
            return False
        if not self.available:
            return True
        try:
            out = subprocess.run(
                self._cmd(self._check_prompt(cleaned, message), n_predict=6),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=12,
            )
        except (OSError, subprocess.TimeoutExpired):
            return True
        verdict = self._clean_out(out.stdout).upper()
        return verdict.startswith("YES") or not verdict

    async def acheck(self, reply: str, message: str) -> bool:
        cleaned = clean_reply(reply, message)
        if not looks_real(cleaned, message):
            return False
        if not self.available:
            return True
        proc = await asyncio.create_subprocess_exec(
            *self._cmd(self._check_prompt(cleaned, message), n_predict=6),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=12)
        except (OSError, asyncio.TimeoutError):
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            return True
        verdict = self._clean_out(out.decode(errors="replace")).upper()
        return verdict.startswith("YES") or not verdict

    def rank(self, message: str, candidates: list[str]):
        """Return the index of the best answer, or None to defer to consensus."""
        if not self.available or len(candidates) < 2:
            return None
        try:
            out = subprocess.run(
                self._cmd(self._rank_prompt(message, candidates), n_predict=6),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        match = re.search(r"\d+", self._clean_out(out.stdout))
        if not match:
            return None
        index = int(match.group()) - 1
        return index if 0 <= index < len(candidates) else None

    async def arank(self, message: str, candidates: list[str]):
        if not self.available or len(candidates) < 2:
            return None
        proc = await asyncio.create_subprocess_exec(
            *self._cmd(self._rank_prompt(message, candidates), n_predict=6),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=15)
        except (OSError, asyncio.TimeoutError):
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            return None
        match = re.search(r"\d+", self._clean_out(out.decode(errors="replace")))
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
