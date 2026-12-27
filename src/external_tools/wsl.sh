#!/bin/bash
# Invoked by wsl.exe in the Windows results directory.
set -euo pipefail
umask 077

fail() {
    echo "WSL: $*" >&2
    exit 1
}

root=$PWD
launcher="$root/$(dirname -- "$0")"
program=$1
exe=$2
extra=$3
shift 3

[[ $(uname -r) == *WSL2* || -e /dev/dxg ]] || fail "Select a WSL 2 distribution."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
lib="$HOME/.local/lib/molchanica"
export LD_LIBRARY_PATH="${extra:+$extra:}$lib:$lib/pyscf/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ $program == pauli_effect ]]; then
    if [[ -z $exe ]]; then
        exe=$(type -P pauli_effect || true)
    fi
    [[ -x $exe && -f $exe ]] || fail "Install pauli_effect in WSL or set its Linux executable path."
else
    if [[ -z $exe ]]; then
        for candidate in "$HOME/orca/orca" /opt/orca/orca /usr/local/orca/orca "$(type -P orca || true)"; do
            [[ -x $candidate && -f $candidate ]] || continue
            candidate=$(realpath -- "$candidate")
            if [[ -x $(dirname -- "$candidate")/orca_startup ]]; then
                exe=$candidate
                break
            fi
        done
    fi
    [[ -x $exe && -f $exe ]] || fail "Set the Linux path to the ORCA executable in WSL settings."
    base=$(dirname -- "$(realpath -- "$exe")")
    export PATH="$base:$base/openmpi/bin:$PATH"
    export LD_LIBRARY_PATH="$base/openmpi/lib:$base/lib:$LD_LIBRARY_PATH"
    if [[ $program != orca ]]; then
        exe="$base/$program"
    fi
fi
[[ $exe == /* && -x $exe && -f $exe ]] || fail "Expected an absolute Linux executable path for $program: $exe"

cache="${XDG_CACHE_HOME:-$HOME/.cache}/molchanica"
mkdir -p -- "$cache"
work=$(mktemp -d "$cache/qc.XXXXXXXXXX")
pid=
cleanup() {
    if [[ -n $pid ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
        sleep 0.5
        kill -KILL -- "-$pid" 2>/dev/null || true
    fi
    rm -rf -- "$work"
}
trap cleanup EXIT
trap 'exit 130' HUP INT TERM
cd -- "$work"

stdin=/dev/null
case "$program" in
    orca)
        if [[ $1 == parallel ]]; then
            [[ -x $base/orca_startup_mpi ]] && type -P mpirun >/dev/null ||
                fail "Parallel ORCA needs Open MPI and orca_startup_mpi in WSL. Set CPU cores to 1 for serial execution."
        fi
        if [[ $2 == gxtb ]]; then
            XTBEXE=${GXTB_EXECUTABLE:-$(type -P gxtb || true)}
            [[ -x $XTBEXE ]] || fail "Set GXTB_EXECUTABLE to the Linux g-xTB executable."
            export XTBEXE
        fi
        shift 2
        cp -- "$root/input.inp" .
        for file in "$@"; do
            cp -- "$root/$file" .
        done
        args=(input.inp)
        ;;
    orca_2mkl)
        cp -- "$root/input.gbw" .
        args=(input -molden)
        ;;
    orca_plot)
        cp -- "$root/input.gbw" "$root/input.densities" .
        if [[ -f $root/input.densitiesinfo ]]; then
            cp -- "$root/input.densitiesinfo" .
        fi
        stdin="$root/esp-plot.txt"
        args=(input.gbw -i)
        ;;
    pauli_effect)
        cp -- "$root/pauli_job.json" .
        args=(pauli_job.json)
        ;;
esac

# Keep the solver and its workers in their own Linux process group.
[[ -d $launcher && ! -e $launcher/cancel ]] || exit 130
setsid "$exe" "${args[@]}" <"$stdin" &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
    [[ -d $launcher && ! -e $launcher/cancel ]] || exit 130
    sleep 0.2
done
status=0
wait "$pid" || status=$?
pid=

# Keep inputs and the live stdout log intact. No symlinks or special files.
keep=--no-clobber
if [[ $(cp --help) == *"--update[=UPDATE]"* ]]; then
    keep=--update=none
fi
find . -type f -exec cp --parents "$keep" -t "$root" -- {} +
exit "$status"
