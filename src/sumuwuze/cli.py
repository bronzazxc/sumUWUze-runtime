"""Explicit serve/project/archive commands; never discovers or sends credentials."""

import argparse
import json
import os
from pathlib import Path

from .engine import Engine
from .models import JsonObject, Settings


def settings_from_environment(config: Path | None) -> Settings:
    settings = Settings.model_validate_json(config.read_text()) if config else Settings()
    if config:
        settings = settings.model_copy(update={
            'data_dir': (config.resolve().parent / settings.data_dir).resolve(),
            'tokenizer_file': (config.resolve().parent / settings.tokenizer_file).resolve() if settings.tokenizer_file else None,
        })
    changes: dict[str, object] = {}
    for environment, name in [('SUMUWUZE_UPSTREAM_URL', 'upstream_url'), ('SUMUWUZE_UPSTREAM_API_KEY', 'upstream_api_key'),
                              ('SUMUWUZE_LOCAL_TOKEN', 'local_token')]:
        if environment in os.environ:
            changes[name] = os.environ[environment]
    for environment, name in [('SUMUWUZE_DATA_DIR', 'data_dir'), ('SUMUWUZE_TOKENIZER_FILE', 'tokenizer_file')]:
        if environment in os.environ:
            changes[name] = Path(os.environ[environment])
    return Settings.model_validate({**settings.model_dump(), **changes})


def main() -> None:
    parser = argparse.ArgumentParser(description='sumUWUze: stable, recoverable tool-output compression')
    parser.add_argument('--config', type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    serve = commands.add_parser('serve')
    serve.add_argument('--port', type=int, default=8090)
    serve.add_argument('--fd', type=int, help=argparse.SUPPRESS)
    start = commands.add_parser('start', help='Configure a project, start the proxy, and open OpenCode')
    start.add_argument('project', nargs='?', type=Path, default=Path.cwd())
    start.add_argument('--state-dir', type=Path, default=Path(os.environ.get('XDG_STATE_HOME', str(Path.home() / '.local/state'))) / 'sumuwuze')
    start.add_argument('--provider', help='Provider ID; defaults to the configured model provider or openrouter')
    start.add_argument('--upstream', help='Real provider API base URL')
    start.add_argument('--port', type=int, default=8090)
    start.add_argument('--proxy-only', action='store_true', help='Keep the proxy running without opening the TUI')
    start.add_argument('--continue', dest='continue_session', action='store_true', help='Continue the last OpenCode session')
    project = commands.add_parser('project')
    project.add_argument('--input', type=Path, required=True)
    project.add_argument('--output', type=Path, required=True)
    project.add_argument('--protocol', choices=['openai', 'anthropic'], default='openai')
    project.add_argument('--session')
    compact = commands.add_parser('compact')
    compact.add_argument('--input', type=Path, required=True)
    compact.add_argument('--output', type=Path, required=True)
    compact.add_argument('--target', type=int, required=True)
    compact.add_argument('--keep-recent', type=int, default=15000)
    compact.add_argument('--protocol', choices=['openai', 'anthropic'], default='openai')
    archive = commands.add_parser('restore')
    archive.add_argument('sha256')
    commands.add_parser('mcp')
    replay = commands.add_parser('replay')
    replay.add_argument('--database', type=Path, required=True)
    replay.add_argument('--session', required=True)
    replay.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'start':
        from .launcher import run
        from .setup import SetupError

        try:
            parser.exit(run(args))
        except (SetupError, OSError) as exc:
            parser.exit(1, f'sumuwuze: {exc}\n')
    settings = settings_from_environment(args.config)
    if args.command == 'serve':
        import uvicorn
        from .server import make_app

        uvicorn.run(make_app(settings), host='127.0.0.1', port=args.port, fd=args.fd)
    elif args.command == 'project':
        from pydantic import TypeAdapter

        body = TypeAdapter(JsonObject).validate_json(args.input.read_bytes(), strict=True)
        result = Engine(settings).project(body, args.protocol, args.session)
        if args.output.exists():
            parser.error('Output already exists; choose a new path')
        args.output.write_text(json.dumps(result.body, ensure_ascii=False))
        print(result.stats.model_dump_json())
    elif args.command == 'restore':
        print(Engine(settings).archive.read(args.sha256), end='')
    elif args.command == 'compact':
        from pydantic import TypeAdapter
        from .compact import Compactor
        from .compact_models import CompactOptions

        if args.output.exists():
            parser.error('Output already exists; choose a new path')
        body = TypeAdapter(JsonObject).validate_json(args.input.read_bytes(), strict=True)
        engine = Engine(settings)
        compacted = Compactor(settings, engine.archive, engine.counter).compact(body, args.protocol,
            CompactOptions(target_tokens=args.target, keep_recent_tokens=args.keep_recent))
        args.output.write_text(compacted.model_dump_json())
        print(compacted.stats.model_dump_json())
    elif args.command == 'mcp':
        from .mcp import RestoreServer

        RestoreServer(settings).serve()
    elif args.command == 'replay':
        from .opencode import load_session
        from .replay import evaluate

        report = evaluate(load_session(args.database, args.session), settings, args.output)
        print(json.dumps({key: value for key, value in report.items() if key != 'measurements'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
