A simple terminal chat with OpenAI (GPT) and Anthropic (Claude) models, built on LangChain. Type a question, get a streamed answer, and switch models or settings on the fly.

Type /help to see all commands

## Features

- Chat with **OpenAI** and **Anthropic** models from one script
- **Streaming** answers (text appears as it is generated)
- Conversation **history** – the model remembers earlier messages
- Change **model, reasoning level and token limit** without restarting
- Clear **error messages** with hints (wrong key, unknown model, rate limit, …)
- Warnings when an answer is **cut off** or **empty**
- **Advanced mode** with response metadata and full LangChain debug output

## Requirements

- Computer
- Python 3.10+
- An API key for OpenAI and/or Anthropic
  
## Installation

```bash
pip install langchain-openai python-dotenv
pip install langchain-anthropic   # only needed for Claude models
```

## Usage

```bash
python3 czat.py
```

With options:

```bash
python3 czat.py --model claude-sonnet-5-5 --reasoning medium --tokens 8000
python3 czat.py --info --debug
```

