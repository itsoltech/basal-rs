#!/usr/bin/env bash
# Run from this directory. The caller starts one local, isolated server at a time.
set -euo pipefail
export LC_ALL=C NO_PROXY=127.0.0.1 no_proxy=127.0.0.1
unset BASAL_API_KEY BASAL_MODEL
if [[ $# != 1 ]]; then
  echo 'Usage: bash check.sh NEW_OUTPUT_DIRECTORY' >&2
  exit 2
fi
out=$1
mkdir -- "$out"
jq -c '.request' holdout.jsonl > "$out/requests.jsonl"
client() {
  basal client --url http://127.0.0.1:29416 --model 2.0-mini --request - --input jsonl --jobs 4
}
jq -c '.request' warm.jsonl | client > /dev/null
TIMEFORMAT='%3R'
{ time client < "$out/requests.jsonl" > "$out/replies.jsonl" 2>&3; } 3>&2 2> "$out/seconds"
jq -e -s --slurpfile cases holdout.jsonl --slurpfile labels labels.json \
  --arg seconds "$(cat "$out/seconds")" '
  if length != 1263 or length != ($cases|length) or
    any(.[]; .ok != true or .input != $cases[.index].request
        or (.response.answers.q.choice | IN("calendar", "other") | not))
  then error("incomplete or unexpected replies") else
    {requests: length, seconds: ($seconds|tonumber),
     requests_per_second: (length / ($seconds|tonumber)),
     correct: ([.[] | select(.response.answers.q.choice == $labels[0][$cases[.index].id])]|length)}
  end' "$out/replies.jsonl"
jq -cS '.response.answers' "$out/replies.jsonl" > "$out/answers.jsonl"
