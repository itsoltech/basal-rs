# Manual SDK comparison with a live server

These tools compare the four SDKs with direct HTTP calls to the same native
Basal API. They leave server lifecycle to the operator. Use a supervised,
loopback-only server with one model, fixed order settings, no authentication,
review sampling, prefix/state caching or GEMM autotuning. Run clients
sequentially. The results describe decoding and contract compatibility.
They do not measure throughput or model quality against upstream.

## Inputs for API 3.0.5

Start with a fresh campaign directory following the
[measurement procedure](../../../docs/MEASUREMENT_ARTIFACTS.md). Run from
the repository root. Set `BASAL_DATA` to the new campaign's
`reports/<campaign>` directory under the local measurement cache.

```bash
LIVE=tools/sdk/live-basal2-omni
mkdir -p "$BASAL_DATA/inputs"
cp -n "$LIVE/cases.jsonl" "$BASAL_DATA/inputs/cases.jsonl"
```

The checked-in [input corpus](cases.jsonl) covers all seven question types.
The named API case requires successful `route` (tool) and `labels` (multi)
answers. The conditional case gates two questions on opposite choices,
so one is skipped. It requests a coverage set and uses an unknown dependency
to trigger a server-side error under `errors: per_question`. The rules case
requests abstention and the built-in argmax rule with thinking disabled.
The rank case exercises screening, shortlist, prior and limit. Use a server supporting these features.

Each line has a unique `id`, `state` and ordered `questions`. Shared request
options include `lang`, `detail`, `trace`, `errors`, `think`, `think_text` and
`early_exit`. A null early-exit policy inherits the server default. Use string
answer keys for `ask_if`. Rank candidates can be keyed texts, a list of texts,
or a list of objects with string `text` and optional string `key` and `group`.
Use only trusted inputs. The runners read local media files by relative path.

### Optional Omni media

Verify the archive and checksums from the
[earlier SDK campaign](../../../reports/sdk-basal2-omni-2026-10-17/README.md).
Set `OLD_SDK` to its restored `reports/sdk-basal2-omni-2026-10-17` directory.
Reconstruct the original Omni media as described there. Append only media
cases to a fresh copy of the current corpus, removing the retired request
option from the copies. Preserve the archived inputs.

```bash
cp "$OLD_SDK/inputs/media-sources.json" "$BASAL_DATA/inputs/"
jq -c 'select(has("media")) | del(.facts)' "$OLD_SDK/inputs/cases.jsonl" >> "$BASAL_DATA/inputs/cases.jsonl"
python "$LIVE/restore-media.py" --measurement-artifacts "$BASAL_DATA" \
  --source-cases "$BASAL_RESTORED/cases-real-media.jsonl"
```

Use the exact Omni discovery name and append `--media` to the run command.
Each asset must match its SHA-256. The adapters support bytes, base64 and
data URLs.

## Build and run

Use the [local packaging tools](../README.md) and install the new Python
wheel and locked runtime dependencies in a dedicated environment. Set
`BASAL_PYTHON` to its interpreter. Build and pack the npm SDK, then install
the local tarball with TypeScript and `@types/node` in a separate private
npm project at `BASAL_NPM`. The runner imports the package as both ESM and CJS.
Put the .NET SDK on PATH. The runner targets .NET 8 and permits a newer runtime
through `DOTNET_ROLL_FORWARD=Major`. The Rust example uses the workspace SDK.

```bash
cp "$LIVE/typescript.mts" "$BASAL_NPM/"
(cd "$BASAL_NPM" && ./node_modules/.bin/tsc --strict --target ES2022 --types node \
  --module NodeNext --moduleResolution NodeNext --outDir build typescript.mts)
dotnet build "$LIVE/Live.csproj" -c Release --configfile sdk/csharp/nuget.config
cargo build --locked --release -p basal-client --example live_basal2_omni

python "$LIVE/run.py" --measurement-artifacts "$BASAL_DATA" \
  --model "$BASAL_MODEL" --run-name current-r1 --url http://127.0.0.1:19439 \
  --python "$BASAL_PYTHON" --typescript "$BASAL_NPM/build/typescript.mjs" \
  --dotnet "$LIVE/bin/Release/net8.0/Live.dll" \
  --rust target/release/examples/live_basal2_omni
```

## Audit

Keep failed attempts and choose a new run name for each measurement.
To audit saved observations offline, point to the run directory.

```bash
python "$LIVE/audit.py" --measurement-artifacts "$BASAL_DATA/runs/current-r1"
```

The auditor requires each SDK mode, named API observations, discovery,
HTTP 422 for an unknown model and local rejection of empty media. It compares
decoded decisions, ordered ranking entries, skipped nulls, individual error
messages and codes, trace fields, answer metadata and usage including
`skipped`, `errors` and `requests`. Numeric values are compared as binary64
after JSON decoding. Optional DTO fields may serialize as null when absent.
Only the presence of `think.ms` is compared. Latency, transport framing,
evidence spans and arbitrary response extensions are outside the comparison.
Rust records projections of answers and metadata. Compilation alone supplies
no live results.
