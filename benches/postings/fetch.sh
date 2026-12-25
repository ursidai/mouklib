#!/bin/sh
# Fetch the competitors at the commits that were measured, and the MS MARCO passages and queries.
# Their licences differ from this library's, so nothing of theirs is copied into the repository.
#
#     ./fetch.sh DIR     # needs git, curl, python3 with pyarrow, Boost headers, and 12 GB
set -eu
mkdir -p "$1/code" "$1/data"
clone() {
    [ -d "$1/.git" ] && return
    git init -q "$1"
    git -C "$1" fetch -q --depth 1 "https://github.com/$2" "$3"
    git -C "$1" checkout -q FETCH_HEAD
}
cd "$1/code"
clone s_indexes jermp/s_indexes c80ab970b8ea563feb884aeb6902a4e35f36477c
clone s_indexes/external/mm_file jermp/mm_file 5b5291360488095ce3617c48af0f5145fdf9e710
clone s_indexes/external/essentials jermp/essentials a9f1ab2fe3a6c88674e58480cf9e93e16e2cd18f
clone tries jpcastillog/compressed-binary-tries 9369ab81c1c48579ea9a7bbec13a032e26d75ed5
clone sdsl-lite simongog/sdsl-lite c32874cb2d8524119f25f3b501526fe692df29f4
clone pef ot/partitioned_elias_fano 92c939c0840e81c58a903f5094be5f963760c3cf
clone pef/succinct ot/succinct 669eebbdcaa0562028a22cb7c877e512e4f1210b
cd ../data
hub=https://huggingface.co/datasets/BeIR/msmarco/resolve/main
[ -f corpus.parquet ] || curl -fL -o corpus.parquet $hub/corpus/corpus-00000-of-00001.parquet
[ -f queries.parquet ] || curl -fL -o queries.parquet $hub/queries/queries-00000-of-00001.parquet
python3 -I - <<'PY'
import pyarrow.parquet as pq
for name in ("corpus", "queries"):
    with open(name + ".txt", "w", encoding="utf-8") as out:
        for batch in pq.ParquetFile(name + ".parquet").iter_batches(65536, columns=["title", "text"]):
            for title, text in zip(batch["title"].to_pylist(), batch["text"].to_pylist()):
                out.write(" ".join(f"{title or ''} {text or ''}".split()) + "\n")
PY
