# Candle archive dependency security patch

`candle-core/` is the library from the official crates.io `candle-core 0.11.0`
release. The workspace patches that package locally because both the published
release and Candle's upstream manifest still require `zip 8.6.0`, affected by
[RUSTSEC-2026-0367](https://rustsec.org/advisories/RUSTSEC-2026-0367.html),
[RUSTSEC-2026-0368](https://rustsec.org/advisories/RUSTSEC-2026-0368.html) and
[RUSTSEC-2026-0369](https://rustsec.org/advisories/RUSTSEC-2026-0369.html).
All three advisories are fixed in `zip >=9.0.0`.

## Provenance and changes

- Source: <https://static.crates.io/crates/candle-core/candle-core-0.11.0.crate>.
- Original crate SHA-256:
  `5ecb245093b0f791b89d3420c3df9c6d49c60ab63ba54db896bf8a3baf486706`.
- The 65 files under `src/`, `LICENSE` and the upstream `README.md` come from
  that verified archive. Of the source files, 63 remain byte for byte identical.
  Only `src/npy.rs` and `src/pickle.rs` adapt archive names to zip 9's fallible
  API: propagate name-decoding errors instead of treating names as infallible.
  No tensor operations, kernels or model code are changed.
- The normalized release manifest changes only the runtime dependency
  `zip = "8.6.0"` to `zip = "9.0.0"`, retaining `default-features = false`.
  Upstream example, test and benchmark targets and their dev dependencies are
  omitted together with their files. No test framework is added to this project.
- `Cargo.lock` pins the patched registry version of `zip` and retains the other
  existing runtime dependency versions. No advisory exceptions are added.
- `candle-core/zip-9.patch` records the entire delta from the official manifest
  and source. `candle-core/SHA256SUMS` records the patched library files.

Verify the copied files with:

```sh
cd vendor/candle-core
sha256sum --check SHA256SUMS
```

The original license remains in `candle-core/LICENSE`. This is a temporary
archive compatibility patch. Remove the
workspace `[patch.crates-io]` entry, its workspace exclusion and this directory
when an official compatible Candle release uses the fixed `zip`. Review the
release diff and repeat the dependency and build checks before removal.

The patch is included in both Docker build paths, the cloud build source sync
and the CUDA source sync tool. The sync tools retain `sdk/rust` at its workspace
path as required by the Docker builders.
CI runs on changes under `vendor/`. Compilation and an advisory scan do not
establish GPU runtime parity or renew the existing performance measurements.

## Validation of this patch

- `cargo deny --locked --all-features check --hide-inclusion-graph`: passes
  advisories, licenses, sources and bans, retaining existing duplicate warnings.
- Workspace formatting, release Clippy and private Rustdoc with warnings denied:
  pass locally on Linux without GPU and with the Intel feature.
- The existing scoped `paste` exception matches its approved dependency graph.
- Applying `zip-9.patch` to the checksum-verified official archive reproduces
  all 68 selected source, manifest and license/documentation files exactly.
- A local one-off comparison reads upstream's three PTH fixtures (plain,
  nested state dictionary and Fortran storage) and NPZ eagerly and by index.
  Names, original dtypes, shapes and the decoded values of seven small integer
  tensors agree before and after the patch. No test framework or CI test gate
  is added. This is an archive-reader check, not model inference parity.
- The pinned cargo-chef 0.1.73 recipe assembles in an isolated directory with
  the vendored dependency and resolves locked metadata successfully.

Full Docker execution was unavailable in the local environment because access
to the daemon was denied. CUDA and Metal compile/lint verification belongs to
CI; no GPU inference was performed for this patch. Existing performance reports
continue to describe their original measured binaries.

# Apache Arrow Object Store time dependency patch

Basal uses the AWS client from [object_store 0.14.2](https://crates.io/crates/object_store/0.14.2).
This release requires both chrono and humantime, which have maintenance
advisories [RUSTSEC-2026-0543](https://rustsec.org/advisories/RUSTSEC-2026-0543.html)
and [RUSTSEC-2026-0542](https://rustsec.org/advisories/RUSTSEC-2026-0542.html).
The local patch replaces both with Jiff, also used by Xet and rmcp.
The existing S3 adapter, credential providers, HTTPS requirements, checksum
policy, retry limits and multipart logic stay in place.

## Scope and maintenance

The timestamp changes adapt the [community prototype by andreinknv](https://github.com/andreinknv/arrow-rs-object-store/commit/43c51126e2b368c5b26d7a686178a86f8c2ce787)
linked from [Apache issue 909](https://github.com/apache/arrow-rs-object-store/issues/909).
Basal maintains this local patch. It has no upstream release status.
Review Apache releases and advisories for the vendored code when updating
dependencies. Remove the directory, workspace exclusion and patch entry as
soon as a compatible release drops both dependencies. Recheck S3 uploads,
reads, deletion, and dependency policy against that release.

This copy is private to the workspace. Its metadata and conditional date
fields use `jiff::Timestamp`. It uses Jiff's RFC 2822 parser for HTTP dates,
UTC for signing and the friendly parser and printer for durations. The latter
accept a different syntax, e.g. bare `0` and `1d` are unavailable. Basal
passes typed durations from millisecond settings. No operator setting uses
this parser. Basal enables only the AWS feature. The other providers share
timestamp types but are outside the supported build. Out-of-range local
file dates return a metadata error. Upstream dev dependencies and an
Azure-only test that mutates process environment are omitted.

## Reproducing the vendored sources

The official [crate archive](https://static.crates.io/crates/object_store/object_store-0.14.2.crate)
has SHA-256 `f1796bc93603f78c5760a69f2d58badc9618d22adade0a95385bb2adbae4eb94`.
The original Apache license and notice are included. From the repository
root, extract the selected files, trim upstream trailing whitespace and
apply [the patch](object_store/jiff.patch) in a fresh directory.

```bash
set -eu
vendor_dir="$PWD/vendor/object_store"
(cd "$vendor_dir" && sha256sum --check SHA256SUMS)
work=$(mktemp -d)
cd "$work"
curl -fsSLo source.crate https://static.crates.io/crates/object_store/object_store-0.14.2.crate
echo 'f1796bc93603f78c5760a69f2d58badc9618d22adade0a95385bb2adbae4eb94  source.crate' | sha256sum --check
tar -xzf source.crate --strip-components=1 object_store-0.14.2/{Cargo.toml,README.md,NOTICE.txt,LICENSE.txt,src}
sed -i 's/[[:blank:]]*$//' README.md src/attributes.rs
sed -i '203,$d' LICENSE.txt
patch -p1 < "$vendor_dir/jiff.patch"
sha256sum --check "$vendor_dir/SHA256SUMS"
```
