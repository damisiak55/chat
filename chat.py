# Terminal chat with OpenAI (GPT) and Anthropic (Claude) models via LangChain.

import argparse
import os
import sys
import time

from dotenv import load_dotenv
from langchain_core.globals import set_debug
from langchain_core.messages import AIMessage, HumanMessage

# defaults
DEFAULT_MODEL = "gpt-6-luna"
DEFAULT_REASONING = "low"
DEFAULT_TOKENS = 4000
REASONING_LEVELS = ["none", "low", "medium", "high", "xhigh", "max"]

EXAMPLE_MODELS = (
    "OpenAI:    gpt-6-luna, gpt-6-sol, gpt-6-astra\n"
    "Anthropic: claude-haiku-5-5, claude-sonnet-5-5, claude-opus-5-5"
)

# ANSI colors
GRAY = "\033[90m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BLUE = "\033[94m"
RESET = "\033[0m"


def note(text):
    print(f"{GRAY}{text}{RESET}")


def warn(text):
    print(f"{YELLOW}⚠ {text}{RESET}")


def error(text):
    print(f"{RED}✗ {text}{RESET}")


def provider(model):
    return "anthropic" if model.lower().startswith("claude") else "openai"


def text_of(content):
    """Extract plain text. Claude with thinking returns a list of blocks, not a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""


# model 
def build_llm(cfg):
    """Create the chat model from settings. Raises if something is wrong."""
    model, reasoning, tokens = cfg["model"], cfg["reasoning"], cfg["tokens"]

    if provider(model) == "anthropic":
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY missing in .env")
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            raise RuntimeError("Library missing: pip install langchain-anthropic")

        params = dict(model=model, max_tokens=tokens)
        if reasoning != "none":
            params["thinking"] = {"type": "adaptive"}
            params["effort"] = reasoning
        return ChatAnthropic(**params)

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY missing in .env")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        reasoning_effort=reasoning,
        max_tokens=tokens,
        stream_usage=True,
    )


def change_setting(cfg, llm, key, value):
    """Change one setting and rebuild the model. Reverts on failure."""
    old = cfg[key]
    cfg[key] = value
    try:
        new_llm = build_llm(cfg)
    except Exception as e:
        cfg[key] = old
        error(f"Could not change {key}: {type(e).__name__}: {e}")
        return llm
    note(f"[{key} = {value}]")
    return new_llm


# output
def on_off(flag):
    return "ON" if flag else "OFF"


def show_settings(cfg):
    note("─" * 50)
    note(f"model:      {cfg['model']}  ({provider(cfg['model'])})")
    note(f"reasoning:  {cfg['reasoning']}")
    note(f"max_tokens: {cfg['tokens']}")
    note("─" * 50)


def show_advanced(adv):
    note("─" * 50)
    note(f".env loaded:     {adv['env_loaded']}")
    note(f"/advanced info   – response metadata      [{on_off(adv['info'])}]")
    note(f"/advanced debug  – full LangChain debug   [{on_off(adv['debug'])}]")
    note("─" * 50)


def show_metadata(resp, elapsed, cfg):
    meta = resp.response_metadata or {}
    usage = resp.usage_metadata or {}
    details = usage.get("output_token_details") or {}

    # OpenAI: finish_reason, Anthropic: stop_reason
    reason = meta.get("finish_reason") or meta.get("stop_reason") or "?"
    truncated = reason in ("length", "max_tokens")

    print()
    note("─" * 50)
    note(f"model:         {meta.get('model_name') or meta.get('model') or cfg['model']}")
    print(f"{YELLOW if truncated else GRAY}stop reason:   {reason}{RESET}")
    note(f"input tokens:  {usage.get('input_tokens', '?')}")
    note(f"output tokens: {usage.get('output_tokens', '?')}"
         f"  (reasoning: {details.get('reasoning', '?')})")
    note(f"time:          {elapsed:.2f} s")
    note("─" * 50)


def check_response(resp, cfg):
    """Always-on warnings for truncated or empty answers."""
    meta = resp.response_metadata or {}
    reason = meta.get("finish_reason") or meta.get("stop_reason")
    if reason in ("length", "max_tokens"):
        warn(f"Response cut off at max_tokens={cfg['tokens']}. "
             f"Raise it with /tokens or lower /reasoning.")
    if not text_of(resp.content):
        warn("Empty response. The model probably used the whole limit on reasoning.")


ERROR_HINTS = {
    "AuthenticationError": "Invalid API key — check your .env file.",
    "NotFoundError": "Model not found or no access — check /model.",
    "BadRequestError": "Model rejected a parameter — try another /reasoning or /tokens.",
    "RateLimitError": "Rate limit hit or no credits left on the account.",
    "ConnectionError": "Cannot reach the API — check your internet connection.",
    "PermissionDeniedError": "No permission to use this model.",
}


def show_help():
    print(__doc__.split("Commands:")[1].rstrip())
    note("\nExample models:\n" + EXAMPLE_MODELS)


# chat
def ask(llm, history):
    full = None
    start = time.perf_counter()
    print(f"{GREEN}AI:{RESET} ", end="", flush=True)
    for chunk in llm.stream(history):
        print(text_of(chunk.content), end="", flush=True)
        full = chunk if full is None else full + chunk
    print()
    return full, time.perf_counter() - start


def handle_advanced(arg, adv):
    if arg == "info":
        adv["info"] = not adv["info"]
        note(f"[metadata: {on_off(adv['info'])}]")
    elif arg == "debug":
        adv["debug"] = not adv["debug"]
        set_debug(adv["debug"])
        note(f"[LangChain debug: {on_off(adv['debug'])}]")
    else:
        show_advanced(adv)


def main():
    parser = argparse.ArgumentParser(description="Terminal chat (GPT / Claude)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning", default=DEFAULT_REASONING, choices=REASONING_LEVELS)
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS)
    parser.add_argument("--info", action="store_true", help="start with metadata on")
    parser.add_argument("--debug", action="store_true", help="start with LangChain debug on")
    args = parser.parse_args()

    env_loaded = load_dotenv()

    cfg = {"model": args.model, "reasoning": args.reasoning, "tokens": args.tokens}
    adv = {"info": args.info, "debug": args.debug, "env_loaded": env_loaded}
    set_debug(adv["debug"])

    try:
        llm = build_llm(cfg)
    except Exception as e:
        error(f"{type(e).__name__}: {e}")
        sys.exit(1)

    history = []
    print(f"{BLUE}Chat. Type a question, /help or /exit.{RESET}")
    show_settings(cfg)
    print()

    while True:
        try:
            line = input(f"{BLUE}You:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue

        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            arg = arg.strip()

            if cmd in ("/exit", "/quit", "/q"):
                break

            elif cmd == "/help":
                show_help()

            elif cmd == "/settings":
                show_settings(cfg)

            elif cmd == "/model":
                if not arg:
                    note(f"model: {cfg['model']}\n{EXAMPLE_MODELS}")
                else:
                    llm = change_setting(cfg, llm, "model", arg)

            elif cmd == "/reasoning":
                if arg not in REASONING_LEVELS:
                    note(f"reasoning: {cfg['reasoning']}  (options: {', '.join(REASONING_LEVELS)})")
                else:
                    llm = change_setting(cfg, llm, "reasoning", arg)

            elif cmd == "/tokens":
                if not arg.isdigit() or int(arg) <= 0:
                    note(f"max_tokens: {cfg['tokens']}  (give a positive number, e.g. /tokens 8000)")
                else:
                    llm = change_setting(cfg, llm, "tokens", int(arg))

            elif cmd == "/history":
                if not history:
                    note("[history is empty]")
                for msg in history:
                    note(f"[{msg.type}] {text_of(msg.content)[:200]}")

            elif cmd == "/reset":
                history = []
                note("[history cleared]")

            elif cmd == "/advanced":
                handle_advanced(arg, adv)

            else:
                error(f"Unknown command: {cmd}. Type /help.")
            continue

        # send to model
        history.append(HumanMessage(line))
        try:
            resp, elapsed = ask(llm, history)
        except KeyboardInterrupt:
            print()
            note("[response interrupted]")
            history.pop()
            continue
        except Exception as e:
            print()
            name = type(e).__name__
            error(f"{name}: {e}")
            # LangChain adds a prefix, e.g. AnthropicAuthenticationError
            for suffix, hint in ERROR_HINTS.items():
                if name.endswith(suffix):
                    note(f"  → {hint}")
                    break
            history.pop()
            continue

        history.append(AIMessage(text_of(resp.content)))
        check_response(resp, cfg)
        if adv["info"]:
            show_metadata(resp, elapsed, cfg)
        print()


if __name__ == "__main__":
    main()