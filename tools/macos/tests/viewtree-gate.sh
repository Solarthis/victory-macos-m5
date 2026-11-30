#!/bin/sh
# Usage: viewtree-gate.sh <patched Wine source directory>
set -eu
src=${1:?pass the patched Wine source directory}
tmp=$(mktemp -d /tmp/victory-viewtree-test.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/test.c" <<'C'
#include <assert.h>
#include <stdlib.h>
#include "server/victory_viewtree.h"
int main(void) {
    unsetenv("VICTORY_VIEWTREE");
    assert(!victory_viewtree_enabled());
    setenv("VICTORY_VIEWTREE", "0", 1);
    assert(!victory_viewtree_enabled());
    setenv("VICTORY_VIEWTREE", "1x", 1);
    assert(!victory_viewtree_enabled());
    setenv("VICTORY_VIEWTREE", "1", 1);
    assert(victory_viewtree_enabled());
    return 0;
}
C
cc -I "$src" "$tmp/test.c" -o "$tmp/test"
"$tmp/test"
