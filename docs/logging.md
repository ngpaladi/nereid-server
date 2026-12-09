# Logging

nereid logs leveled, structured events. Where they go, in what format, and how verbose they are
is set under `server.logging` in `nereid.yaml`.

With no `logging` section the server logs at `info`, as text, on stdout — which is what `systemd`
and container runtimes collect:

```text
2026-12-09T04:51:35.283738Z  INFO loaded model model=model3 backend="torch" backend_version="0.1.0"
2026-12-09T04:51:35.283987Z  INFO gRPC server listening on [::]:50051
```

## Configuration

```yaml
server:
  bind_addr: "[::]:50051"
  ml_backends_path: "ml-backends"
  logging:
    level: info                # off | error | warn | info | debug | trace
    outputs:
      - target: stdout         # stdout | stderr | file
        format: text           # text | json
      - target: file
        path: "/var/log/nereid/server.jsonl"
        format: json
        level: debug           # this output only; overrides logging.level
```

| Key | Default | Meaning |
|---|---|---|
| `logging.level` | `info` | The level of every output that does not set its own. |
| `logging.outputs` | one `stdout` / `text` output | Where events are written. Each event goes to every output whose level admits it. An empty list logs nothing. |
| `outputs[].target` | *(required)* | `stdout`, `stderr`, or `file`. |
| `outputs[].path` | — | The file to write. Required with `target: file`, rejected otherwise. |
| `outputs[].format` | `text` | `text` is one line per event; `json` is one JSON object per line. |
| `outputs[].level` | `logging.level` | This output's own level. |

An unknown key or value, a `file` output without a `path`, or a log file that cannot be opened
fails startup.

The example above is the usual split: readable lines on stdout, and structured records — at a more
verbose level — in a file for a log shipper.

## Levels

| Level | What nereid logs at it |
|---|---|
| `error` | A part of the server stopped, e.g. the HTTP endpoint. |
| `warn` | A request's model execution failed; a libtorch CUDA library could not be preloaded. |
| `info` | Startup: each model loaded (with its backend and the backend's version) and the addresses being served. Models loaded at runtime. |
| `debug` | Each completed request. |
| `trace` | Nothing yet. |

Each level includes the ones above it. `off` silences an output.

The level applies to nereid's own events. The libraries underneath it (tonic, h2, hyper) log
through the same outputs but only at `warn` and above, so `debug` shows the server's activity
rather than every HTTP/2 frame.

## Formats

A `text` line is the timestamp (UTC), the level, the message, then the event's fields as
`key=value`. It is coloured when the output is a terminal.

A `json` record carries the same content as flat keys, plus `target` — the module that logged it:

```json
{"timestamp":"2026-12-09T04:51:35.283783Z","level":"INFO","message":"loaded model","model":"model3","backend":"torch","backend_version":"0.1.0","target":"grpc_test::backend"}
```

The field names nereid uses are `model`, `backend`, `backend_version`, `error`, and `library`.

## Files

A file output is opened for appending when the server starts and created if it is missing; its
directory must already exist. nereid does not rotate log files. Because the file is held open,
rotate it with a tool that truncates in place (`logrotate`'s `copytruncate`) or restart the server
after moving it.

## What is not logged

- A configuration error at startup is printed to stderr as the process's exit error, not logged:
  logging is set up from the configuration, so it cannot report a configuration that failed to load.
- The stdout and stderr of a Python model are streamed to the client of a `Checkpoint` call, not
  written to the server's log.
