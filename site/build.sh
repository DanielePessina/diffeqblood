#!/bin/sh
# Makes the pages of docs/ in build/site, from nothing, so that none is left of a page that is gone. Open build/site/index.html; no server is needed.
set -eu
cd "$(dirname "$0")"
mkdir -p ../build
rm -rf ../build/site
blood build site.main -o ../build/make_site
../build/make_site ../docs . ../build/site
