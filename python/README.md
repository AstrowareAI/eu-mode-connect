# astroware-eu-mode

EU Mode Local, a proxy you run next to your AI agent, and the Python core it is built on. Each step of the agent is checked with [EU Mode](https://astroware.ai): the EU AI Act check, personal data masking, prompt injection in tool results, and risky tool calls. Your model key stays with you.

Install from GitHub:

```bash
pip install "git+https://github.com/AstrowareAI/eu-mode-connect#subdirectory=python"
```

Run the proxy:

```bash
export EU_MODE_API_KEY=...        # your EU Mode key from the console
eu-mode-local
```

Setup, settings and what each check does: see the [main README](https://github.com/AstrowareAI/eu-mode-connect#readme).

Licence: Apache-2.0
