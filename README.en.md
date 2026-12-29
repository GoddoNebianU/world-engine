# world-engine

[简体中文](README.md)

A multi-agent simulator for role-playing scenarios. A JSON scenario defines the world, its cast, locations, items and goals. The engine validates model responses with Pydantic and records outcomes in an append-only event log.

![Starting and resuming simulations](screenshots/help-en.png)

The screenshot translates the Chinese descriptions from the command-line help into English.

## Start a simulation

Install Python 3.14 or later, uv and Git. Set `OPENAI_API_KEY` in the environment for your OpenAI-compatible service. Use `OPENAI_BASE_URL` for a custom endpoint and `WORLD_ENGINE_MODEL` to select a model. The default model is `gpt-4o-mini`. Runs make live model requests and may incur charges.

```sh
uv sync
uv run world-engine run --config configs/cafe.json --steps 4
```

Use `--interactive` to participate or `--forever` for continuous simulation. To continue a saved session, replace SAVE_NAME with the save directory name.

```sh
uv run world-engine resume SAVE_NAME --steps 4
```

Set `WORLD_ENGINE_LIGHT_MODEL` to use a different model for lighter tasks. Otherwise it follows the main model. Set `WORLD_ENGINE_REASONING_EFFORT` only if the provider supports it.

## How a turn works

1. Each ready character proposes an action based on personal knowledge and goals.
2. The adjudicator resolves simultaneous actions, including speech, visibility, elapsed time and physical effects. Independent scenes can resolve in parallel.
3. The engine applies accepted changes through `state.apply_change`. The narrator turns public facts into prose without modifying state.
4. The director reviews public events and progress toward goals, then issues guidance when needed.

The engine controls timers, wake-ups and milestones. Only player commands or engine APIs can expand the cast or map. Each save tracks revisions with Git. Inspect `events.jsonl` for outcomes and audiences. If a model stage fails, the engine saves the state and writes `failure.json` before stopping.

## Development

```sh
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv run basedpyright
```

Tests use fake model responses. See [example scenarios](configs/) and the [license](LICENSE).
