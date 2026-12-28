#!/bin/bash
# package-tarball.sh [<commit> [<version>]]
#
# Writes charm-<version>.tar.gz, the archive attached to a release: the charm
# tree at <commit> (default HEAD) under one folder charm-<version>/, with
# every submodule (contrib/reconverse, miniapps) at the commit that <commit>
# records for it, and no .git directories. GitHub's own "Source code"
# archives leave the submodule folders empty, which is why a release needs
# this one. <version> defaults to `git describe --tags` of the commit without
# its leading "v" (9.0.0-rc1 at the tag v9.0.0-rc1); a commit that is not at
# a tag gets a warning, so that its archive is not taken for a release's.
# The checksum is written beside it as charm-<version>.tar.gz.sha256.
#
# The archive also gets one file that is not in the repository,
# charm-version.txt, holding "v<version>". A build outside a git checkout
# reads it for its version string (the CHARM_VERSION_GIT macro, the
# CHARMVERSION line of a Projections .sts file, MPI_Get_library_version in
# AMPI); without it every 9.0.0 archive would report "v90000".
#
# It reads the repositories' objects with git archive, not the working tree:
# uncommitted changes are not included, and nothing is checked out (a
# checkout on a case-insensitive file system keeps only one of two files
# whose names differ in case alone). The submodules must be initialized, so
# that their commits are present: git submodule update --init.
#
# The same commit and version give the same bytes, so the checksum can be
# compared across machines.
set -eu
cd "$(dirname "$0")"
commit=$(git rev-parse --verify "${1:-HEAD}^{commit}")
version=${2:-$(git describe --tags "$commit" | sed 's/^v//')}
if [[ $# -lt 2 && $version == *-g* ]]; then
  echo "package-tarball.sh: warning: $commit is not at a tag; this is not a release archive (version $version)" >&2
fi
top=charm-$version
out=$PWD/$top.tar.gz
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

git archive --format=tar --prefix="$top/" "$commit" > "$tmp/000.tar"
git ls-tree -r "$commit" > "$tmp/tree"
n=0
while read -r mode _ sha path; do
  [[ $mode = 160000 ]] || continue
  if ! git -C "$path" cat-file -e "$sha^{commit}" 2> /dev/null; then
    echo "package-tarball.sh: submodule $path does not have commit $sha; run: git submodule update --init" >&2
    exit 1
  fi
  if git -C "$path" ls-tree -r "$sha" | grep -q '^160000 '; then
    echo "package-tarball.sh: submodule $path has submodules of its own, which this script does not archive" >&2
    exit 1
  fi
  n=$((n + 1))
  git -C "$path" archive --format=tar --prefix="$top/$path/" "$sha" > "$tmp/$(printf %03d "$n").tar"
  echo "$path at $sha"
done < "$tmp/tree"

# One archive from the parts, without extracting them. A submodule's folder
# is in charm's part (empty) and in its own: the first entry is kept.
when=$(git show -s --format=%ct "$commit")
python3 - "$out" "$top/charm-version.txt" "v$version" "$when" "$tmp"/*.tar << 'PY'
import gzip, io, sys, tarfile
out, vname, vtext, when, parts = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:]
seen = set()
with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", compresslevel=9, fileobj=raw, mtime=0) as gz, \
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as dst:
    for part in parts:
        with tarfile.open(part) as src:
            for m in src:
                if m.name in seen:
                    continue
                seen.add(m.name)
                m.pax_headers = {}
                dst.addfile(m, src.extractfile(m) if m.isreg() else None)
    # The version file, dated as the commit so that the bytes do not change.
    if vname in seen:
        sys.exit(f"package-tarball.sh: the tree already has {vname}")
    data = (vtext + "\n").encode()
    m = tarfile.TarInfo(vname)
    m.size, m.mtime, m.mode, m.uname, m.gname = len(data), when, 0o664, "root", "root"
    dst.addfile(m, io.BytesIO(data))
    seen.add(vname)
print(f"{len(seen)} entries")
PY
if command -v sha256sum > /dev/null; then sum=(sha256sum); else sum=(shasum -a 256); fi
"${sum[@]}" "$top.tar.gz" | tee "$top.tar.gz.sha256"
