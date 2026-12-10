# sumUWUze

A local proxy for OpenCode that reduces context before sending it to an LLM and
keeps the originals available for recovery. Compression runs on your CPU without
a separate LLM summarization call. Regular requests to your model provider are
still billed by that provider.

Supports the OpenAI-compatible Chat Completions API and the Anthropic Messages
API. The examples below use OpenCode V2 and OpenRouter. Selection is deterministic;
no PyTorch, GPU, or trained weights are required.

## One-command launch

Requires **Python 3.11+**, **OpenCode V2** in your `PATH`, and a configured model
provider in OpenCode. On Linux/macOS, clone the private repository and run:

```bash
git clone https://github.com/bronzazxc/sumUWUze-runtime.git
cd sumUWUze-runtime
./start.sh /absolute/path/to/your/project
```

No configuration editing or virtual environment activation is needed. The command:

1. Creates `.venv` and installs the package and dependencies on the first run.
2. Resolves your project and Python paths, starts the proxy on loopback, and
   chooses a free port if port 8090 is occupied.
3. Adds a temporary project configuration for the provider endpoint, MCP recovery,
   and automatic checkpoints, preserving existing configuration values.
4. Opens OpenCode with `--standalone` so the new configuration is loaded without
   stopping your existing shared OpenCode service.
5. Stops its proxy and restores the original project configuration on normal exit
   or Ctrl+C. A later launch can recover an interrupted setup when its file has
   not been edited externally.

Existing JSON and JSONC files are supported. An existing file is backed up before
it is changed and restored byte-for-byte, including comments and file permissions.
If the launcher creates a new configuration file, it removes it on exit. If you
edit the managed file while the launcher is active, your edits are preserved and
an explicit recovery message points to the backup instead of overwriting them.
Backups and history remain in the private `.sumuwuze/` directory.

The provider is inferred from a configured `provider/model` value, falling back
to OpenRouter. Existing API credentials remain managed by OpenCode; the launcher
does not copy global API keys into the project. You can override provider settings:

```bash
./start.sh /path/to/project --provider openrouter
./start.sh /path/to/project --provider custom --upstream https://example.com/v1
./start.sh /path/to/project --continue
./start.sh /path/to/project --proxy-only
./start.sh --help
```

With no project argument, the current directory is used. `--proxy-only` keeps the
proxy and temporary configuration active until Ctrl+C without opening the TUI.
Managed system policies can still prevent an endpoint or MCP override. The launcher
requires V2 and supports POSIX systems; it does not install OpenCode or create API
credentials. Dependency installation may need internet access. Opening the normal
OpenCode UI does not itself run an automated coding prompt.

The local checkpoint uses the estimated budgets documented below. Regular model
requests remain billed by your provider. This command manages a local launch;
it does not install an autostart service or enable a public network listener.

## Manual installation

For manual control instead of `start.sh`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

This repository is private, so your GitHub account must have access. To update,
run `git pull`; the next `./start.sh` installs changed local runtime code when needed.
For a manual installation, run `python -m pip install .` again.

## Manual proxy setup

```bash
python -m sumuwuze --config examples/settings.json serve --port 8090
```

The proxy listens on `127.0.0.1:8090`. Check it from another terminal:

```bash
curl http://127.0.0.1:8090/health
```

Merge [examples/opencode.json](examples/opencode.json) into your OpenCode project
configuration. The key setting is:

```json
{
  "providers": {
    "openrouter": {
      "settings": {"baseURL": "http://127.0.0.1:8090/v1"}
    }
  }
}
```

OpenCode continues to use your configured provider credentials. You may need to
restart the client to load the new settings. While the proxy is stopped, a client
configured with this endpoint cannot reach the provider.

This basic mode shortens **new, large tool results**. Previously selected excerpts
are replayed unchanged. Unseen historical output is preserved when you connect
partway through a session. Starting the proxy alone does not connect it to an
existing session; the client must use its endpoint.

## Manual whole-history checkpoint setup

This mode also archives older, completed tool-call/result pairs, including large
tool arguments, and retains bounded checkpoint memory plus recent history.
MCP recovery is required.

1. Stop the basic proxy instance and start the checkpoint profile:

   ```bash
   python -m sumuwuze --config examples/checkpoint-settings.json serve --port 8090
   ```

2. In [examples/checkpoint-opencode.json](examples/checkpoint-opencode.json),
   replace both `/ABSOLUTE/PATH/...` placeholders with the actual absolute paths
   to your virtual environment's Python executable and the settings file. Merge
   the example into your OpenCode configuration, preserving your other providers,
   MCP servers, and permission rules.

3. Confirm that the agent can use `archive_sumuwuze_restore`. The proxy and MCP
   server must share **the same `data_dir`**. A deny rule in OpenCode may exclude
   the recovery tool from the tools sent to the model.

The example disables native `compaction.auto` and `compaction.background` so that
OpenCode does not summarize the history before the proxy handles it. Manual
`/compact` still invokes OpenCode's native LLM summarization. The original OpenCode
message database is preserved; only outgoing request context is transformed.

Profile settings:

| Setting | Example | Purpose |
| --- | ---: | --- |
| `checkpoint_trigger_tokens` | 65000 | When to create a new checkpoint |
| `checkpoint_target_tokens` | 32768 | Target size after compaction |
| `checkpoint_keep_recent_tokens` | 15000 | Amount of recent history to retain |

**These values use the local estimated counter, not a provider's exact token count.**
Tune them for your model, leaving room for hidden instructions, tool definitions,
and generated output. The required relationship is `keep_recent < target < trigger`.
The example values do not guarantee that every provider's context window will fit.

The one-command launcher enables checkpoints automatically. In manual setup,
checkpoints are explicitly enabled; they are disabled in the basic
[settings.json](examples/settings.json). If recovery is unavailable or protected
context exceeds the budget, the proxy returns an error instead of sending an
oversized request or creating a paid summary.

## Local data storage

The launcher stores per-project settings, backups, logs, and history under
`.sumuwuze/projects/<project-hash>/` in the clone. Both manual example profiles
use `.sumuwuze/` in this repository's root. Relative paths
are resolved from the settings file, not your shell's current directory. This
folder contains original text and SQLite state and is excluded from Git.

For persistent use, you can set an absolute directory:

```bash
export SUMUWUZE_DATA_DIR="/absolute/private/path/sumuwuze-state"
```

The proxy and MCP server must use the same directory. You can also put an absolute
`data_dir` in a separate `settings.local.json` and point both `serve` and MCP at
that file. An already running OpenCode process may not inherit environment
variables exported in another terminal.

Keep this directory throughout a session: it holds pinned history representations
and the originals needed for recovery. Built-in encryption and automatic cleanup
are not provided. Use a separate directory for each trusted local user.

## API keys and upstream providers

The proxy forwards the client's credential to the configured upstream. Alternatively,
set `SUMUWUZE_UPSTREAM_API_KEY` in the proxy's environment. Keep keys out of Git.
To use another provider, change `upstream_url` or set `SUMUWUZE_UPSTREAM_URL`;
the upstream URL must match the API you are using.

Optional local authentication uses `SUMUWUZE_LOCAL_TOKEN` and the client header
`X-Sumuwuze-Token`. Enable it only if your client can send that header. The service
binds to loopback and is intended for local use. It is not a production multi-user
SaaS deployment.

## Recovery and local commands

An excerpt includes the original's SHA-256 and archive path. An agent with MCP
access can retrieve the original fragment. To read it manually:

```bash
python -m sumuwuze --config examples/settings.json restore SHA256
```

Other commands:

```bash
python -m sumuwuze --help
python -m sumuwuze --config examples/settings.json project --input request.json --output projected.json
python -m sumuwuze --config examples/settings.json compact --input request.json --output checkpoint.json --target 32768 --keep-recent 15000
```

`project` outputs the transformed request body. `compact` outputs an object with
`body` and `stats`; successful compaction requires a declared recovery tool and
eligible history. These local commands do not call an LLM. The CLI refuses to
overwrite an existing output file.

HTTP routes: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/messages`,
`/v1/messages/count_tokens`, and `/v1/context/compact`. Configuration reference:
[src/sumuwuze/models.py](src/sumuwuze/models.py).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Launcher fails before setup | Check Python 3.11+, OpenCode V2 in PATH, and a valid project directory. |
| Configuration was edited during launch | Your file is preserved; inspect the backup and transaction record in the printed state directory. |
| OpenCode cannot connect | Is `serve` running? Do the port and `baseURL` match? Has the client loaded the configuration? |
| 409 `restore_tool_missing` | Is MCP running? Is the recovery tool declared and allowed by permissions? |
| 413 `budget_unreachable` | Check the size of protected instructions, the recent tail, and the target budget. |
| 503 reporting unavailable local state | Check directory permissions, archives, and the ledger. Was `data_dir` deleted? |
| 401 | Check the upstream credential or the client header when local authentication is enabled. |
| Context is not shrinking | Results may be small, protected, or historical. Whole-history checkpoints are disabled by default. |

## Limitations

Compression can remove a needed fact from active context, requiring an archive
read and an additional model turn. Reconstructed file versions reflect requested
writes and edits, not verified current filesystem state. A new checkpoint changes
the prefix and may invalidate the provider's cache; subsequent requests reuse the
pinned representation. Speedups and semantic equivalence are not guaranteed.
Regular agent requests still send retained context to your LLM provider. This
project is a working prototype.

## Verify the installation

After installation, run from the repository root:

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic data and mock transports. They do not require real sessions,
API keys, or paid LLM requests.
