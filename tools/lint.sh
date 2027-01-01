#!/bin/sh
# Type check, Blood's own lint, and bandage (dead code, duplicates, complexity) if it is installed.
# bandage: https://github.com/anveld-dev/bandage. It is young and not ours, so on macOS it runs without network and cannot write.
cd "$(dirname "$0")/.."
blood check && blood lint || exit 1
command -v bandage >/dev/null || { echo "bandage is not installed: skipped"; exit 0; }
case "$(uname -s)" in
Darwin) sandbox-exec -p '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "/dev"))' bandage "$@" ;;
*) bandage "$@" ;;
esac
