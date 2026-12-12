# SDK tooling

Run these commands from the repository root with Python 3.11 or newer.
[SDK documentation](../../docs/SDK.md) covers the clients, migrations and
release workflow. [Live comparisons](live-basal2-omni/README.md) use a separate
server and a versioned input corpus.

## Versions and distribution files

`python tools/sdk/check-versions.py` reads each package manifest, checks the npm
lock and workspace Cargo lock, and checks the independent description versions
of the [native](../../contracts/basal/openapi.json) and
[Batch/Files](../../contracts/batches/openapi.json) APIs. The four clients use
both contracts. TypeSafe has a separate API.

Use `--sdk python|typescript|csharp|rust` to select one package, or
`--tag sdk-<sdk>-vX.Y.Z` to check a release tag against that package. Both paths
also check the OpenAPI versions. `--version-only` prints only the selected
package version. A valid version does not establish wire compatibility.

The [release workflow](../../.github/workflows/sdk-release.yml) builds the
selected distributions. For Python, install `requirements-build.txt` with
`pip install --require-hashes --only-binary=:all:` and run
`python tools/sdk/build-python.py` to build the wheel from its sdist.
`audit-locks.py --sdk python` and `audit-locks.py --sdk typescript` query OSV
for the corresponding locked dependencies.

After building, `python tools/sdk/package-artifact.py <sdk>` replaces that
SDK's local `artifact/` directory with the expected versioned files and
`SHA256SUMS`. Run `python tools/sdk/verify-artifact.py <directory>` on a
downloaded artifact to verify its file list and hashes.
