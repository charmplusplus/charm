# Charm++ on Windows (`reconverse-win-x86_64`, `reconverse-win-arm8`)

Two versions build Charm++ on Reconverse for 64-bit Windows, using Microsoft
Visual C++ (MSVC):

| Version | CPU | Examples |
|---|---|---|
| `reconverse-win-x86_64` | x64 (x86-64) | Intel and AMD PCs |
| `reconverse-win-arm8` | ARM64 | Snapdragon X laptops, Windows VMs on Azure Cobalt or Ampere |

`arm8` is Charm++'s name for 64-bit ARM on every operating system
(`reconverse-linux-arm8`, `reconverse-darwin-arm8`); Microsoft calls it
ARM64. Programs built with either version are native Windows executables
for that CPU. The two work the same way; this page says where they differ.
`reconverse-win-arm8` is new; it passes the `tests/charm++` suite on ARM64
hardware.

A program runs as **one process**: its PEs are threads in that process, so
`+pe N` gives you N PEs on one machine. A Windows build has no communication
backend, so it cannot run across processes or machines. The target is meant
for desktop use, NAMD in particular.

The build is driven from **Cygwin**, as Charm++'s Windows builds always have
been. Cygwin supplies bash, make, CMake and a C preprocessor. All compiling
and linking is done by MSVC, through the wrapper script
`src/arch/win/unix2nt_cc`.

## Requirements

- **Visual Studio 2022**, or the Build Tools for Visual Studio 2022, with the
  **Desktop development with C++** workload. It provides the tools the build
  calls:
  - `cl`, the compiler
  - `link`, the linker
  - `ml64`, the assembler (Reconverse's context-switch code is MASM), or
    for ARM64 `armasm64` (the ARM64 context-switch code is armasm)
  - `lib`, the library archiver
  - the Windows SDK

  For `reconverse-win-arm8`, also select the individual component **MSVC
  v143 - VS 2022 C++ ARM64/ARM64EC build tools (Latest)**. On an ARM64
  machine the installer offers these as the native tools.
- **Cygwin (64-bit)**, from <https://cygwin.com/install.html>, with these
  packages in addition to the default set:
  - `cmake`
  - `make`
  - `gcc-core`, which provides the `cpp` that preprocesses `.ci` files (gcc
    itself is not used)
  - `git`, unless you clone with Git for Windows

  CI installs exactly `cmake make gcc-core`.

  There is no ARM64 Cygwin: on ARM64 Windows, install the same 64-bit
  (x86-64) Cygwin, which Windows 11 runs through its x64 emulation. Only the
  shell, make, CMake and `cpp` run emulated; the compiler and everything it
  builds are native ARM64.

MSYS2, MinGW and Git Bash are not supported: `./build` stops with an error
under them. You do not need Python, MPI or libfabric, because a Windows build
does not fetch or build LCI. hwloc is needed only for CPU affinity (see
[CPU affinity](#cpu-affinity)).

## Get the source

The build scripts run under bash, so they must be checked out with Unix (LF)
line endings. Git for Windows converts them to CRLF by default. Turn that off
**before** cloning. This changes the setting for all your repositories; it is
the reliable way, because the submodule is cloned with your global settings.
(Cygwin's own `git` does not convert line endings.)

```bash
git config --global core.autocrlf false
git clone --recurse-submodules https://github.com/charmplusplus/charm
```

## Open a build shell

The build needs two environments at once: MSVC's, so that `cl`, `link` and
the assembler are on `PATH` and `VCINSTALLDIR` is set, and Cygwin's. To get
both:

1. From the Start menu, open the prompt for your version:

   | Version | Prompt | or, in a plain prompt |
   |---|---|---|
   | `reconverse-win-x86_64` | **x64 Native Tools Command Prompt for VS 2022** | `vcvarsall.bat x64` |
   | `reconverse-win-arm8` | **ARM64 Native Tools Command Prompt for VS 2022** | `vcvarsall.bat arm64` |

   (`vcvarsall.bat` is in `VC\Auxiliary\Build` under the Visual Studio
   installation.) The prompt also points `LIB` at the right libraries for
   the CPU, for example `um\x64` or `um\arm64` in the Windows SDK.
   Don't use the plain "Developer Command Prompt": by default it targets
   32-bit x86.

   `reconverse-win-arm8` has to be built on an ARM64 machine. The x64-hosted
   cross compiler (`vcvarsall.bat x64_arm64`) compiles for ARM64, but the
   build runs some of the programs it compiles, `charmxi` among them, and an
   x64 machine cannot run ARM64 programs. On an ARM64 machine,
   `vcvarsall.bat x64_arm64` also works (the compiler then runs emulated),
   but the native prompt is faster.
2. In that prompt, start a Cygwin login shell that stays in the current
   directory:

   ```bat
   cd C:\path\to\charm
   set CHERE_INVOKING=1
   C:\cygwin64\bin\bash.exe --login
   ```

   Cygwin's login shell puts its own directories in front of the inherited
   `PATH`, so the MSVC tools remain available.
3. Check that the shell finds the tools:

   ```bash
   command -v cl ml64 cmake cpp        # reconverse-win-x86_64
   command -v cl armasm64 cmake cpp    # reconverse-win-arm8
   echo $VSCMD_ARG_TGT_ARCH            # x64 or arm64
   ```

   - `cl` and the assembler should be under
     `.../MSVC/<version>/bin/Hostx64/x64/` for x64, or
     `.../MSVC/<version>/bin/Hostarm64/arm64/` for ARM64.
   - `cmake` should be `/usr/bin/cmake`, Cygwin's. Visual Studio's CMake is
     also on `PATH`, but it does not understand Cygwin paths.
   - `command -v link` prints `/usr/bin/link`. This is Cygwin's `link`
     command, not MSVC's linker; `unix2nt_cc` works around it, so ignore it.

## Build Charm++

```bash
./build charm++ reconverse-win-x86_64 --with-production -j8   # x64
./build charm++ reconverse-win-arm8 --with-production -j8     # ARM64
```

- For a debug build, use `-g` instead of `--with-production`.
- The configure step takes a few minutes on a desktop. The full build takes
  longer.
- The build goes into a directory named after the version, for example
  `reconverse-win-x86_64/`. The top-level `bin/`, `include/` and `lib/`
  links point at it.
- `./build` stops at once if the shell's MSVC targets the other CPU, and the
  configure step checks the compiler again.

For this target, the build makes the following choices itself. Don't
override them:

- `./build` selects `unix2nt_cc` as the C and C++ compiler and disables
  Fortran.
- `./build` turns off Reconverse's LCI and LCW backends and does not fetch LCI.
- Reconverse is built as a static library, archived with MSVC's `lib`. An
  MSVC DLL cannot export the runtime's thread-local variables.
- `charmc` compiles C++ as C++17 (`/std:c++17`, set in
  `src/arch/common/cc-msvc.sh`). MSVC defaults to C++14, and Reconverse needs
  C++17.

## Build and run a program

```bash
cd examples/charm++/NQueen
make
./nqueen.exe +pe 4 12 6
```

`charmc` adds `.exe` to executable names. Every link also writes a `.pdb`
(debug symbols) next to the `.exe`.

Run the executable directly: there is no `charmrun`, `lcrun` or `mpiexec` on
Windows. `+pe` is the number of PEs (threads). The program is linked against
the static MSVC runtime (`/MT`) and Windows system libraries only. It also
runs from `cmd.exe` or PowerShell, without Cygwin.

### Compiler flags and mixing in other libraries

- **`charmc -g`** adds debug information (`/Z7`) and keeps the release C
  runtime. So you can link a `-g` application against a `--with-production`
  Charm++, and a `-g` Charm++ links against Reconverse, which CMake builds
  without `-g`.
- **Other libraries.** Static libraries and object files you link into a
  Charm++ program must also be built with the static release runtime
  (`/MT`). One built with `/MD` or `/MTd` fails at link time with `LNK2038`
  (`RuntimeLibrary` or `_ITERATOR_DEBUG_LEVEL` mismatch). DLLs, linked
  through their import libraries, can use any runtime: NAMD links Tcl and
  FFTW this way.
- **Seeing the real commands.** `charmc -verbose` prints the `unix2nt_cc`
  command lines. To see the `cl`, `link` and `ml64` commands that
  `unix2nt_cc` runs, pass it `-verbose`: `charmc -c++-option -verbose` when
  compiling C++ (`-cc-option` for C), and `charmc -ld++-option -verbose` when
  linking.

## Run the tests

This runs the list CI runs on Windows after each merge and nightly (a pull
request runs the shorter `SHORT_DIRS`). `TEST_DIRS` is defined in
`.github/workflows/reconverse-ci.yaml`:

```bash
TEST_DIRS=$(sed -n '/^  TEST_DIRS: >-/,/^$/p' .github/workflows/reconverse-ci.yaml | sed 1d)
B=$PWD/reconverse-win-x86_64        # or reconverse-win-arm8
for d in $TEST_DIRS; do make -C $d CHARMC=$B/bin/charmc; done
for d in $TEST_DIRS; do make -C $d test RUN_PROCS=; done
```

`RUN_PROCS=` turns the two-process runs that some test Makefiles request
(`user-driven-interop`) into single-process ones. The tier passes with both a
`-g` and a `--with-production` build.

## Crashes and debugging

- **Stack traces.** `CkAbort`/`CmiAbort`, and fatal faults such as access
  violations, print a stack trace. With the `.pdb` present, frames show
  function names, for example `Main::Main+0x51`; code compiled with `-g`
  also shows file:line. Without the `.pdb`, the program's own frames show
  only module+offset. A fault is reported with the POSIX signal it
  corresponds to (for example `SIGSEGV`).
- **No crash dialogs.** The Windows Error Reporting and `abort()` dialogs are
  suppressed, so a crashed run exits instead of waiting for someone to close
  a window.
- **`+truecrash`** leaves Windows' default crash handling in place. Use it
  when you want the Visual Studio just-in-time debugger to catch the fault.
- **Debugger.** To debug from the start, open the `.exe` in Visual Studio
  (File > Open > Project/Solution, then pick the `.exe`). Set the command
  arguments, for example `+pe 2 12 6`, and run. Build with `charmc -g` for
  full local-variable information.
- **Stack sizes.** The main thread, on which PE 0 runs, and every other PE
  thread each reserve an 8 MB stack. The Windows default is 1 MB.

## CPU affinity

`+setcpuaffinity`, `+pemap` and `+showcpuaffinity` work when the build found
[hwloc](https://www.open-mpi.org/projects/hwloc/). They bind each PE thread
to a CPU, as on Linux.

- **Get hwloc.** Download the Windows build for x64 from
  <https://www.open-mpi.org/software/hwloc/> (`hwloc-win64-build-<version>.zip`)
  and unpack it. There is no ARM64 build. hwloc 2.13.0 is the version CI uses.
- **Point the build at it.** Set the environment variable `HWLOC` to the
  unpacked directory (the one that holds `include\`, `lib\` and `bin\`), or
  pass `-DHWLOC_ROOT=<that directory>` to CMake. Configure then reports "CPU
  affinity enabled". If it reports that CPU affinity is DISABLED, hwloc was
  not found.
- **Run.** The hwloc DLL, `libhwloc-15.dll` in the unpacked `bin\`, must be
  on `PATH` when the program starts.
- **Oversubscription check.** A run with more PEs than logical processors
  (`+pe` greater than the logical processor count) and without
  `+setcpuaffinity` aborts, on Windows as on Linux, when hwloc is available.

## Limitations

- **One process only.** There is no multi-process or multi-machine execution
  on Windows. For that, build `reconverse-linux-x86_64` on Linux or WSL.
- **No `--enable-shmem`.** Reconverse has no shared-memory IPC pool on
  Windows. A program built with it aborts at startup with "the shared-memory
  IPC pool is not available on Windows".
- **CPU affinity needs hwloc.** See [CPU affinity](#cpu-affinity). A build
  that did not find hwloc aborts at startup when run with `+setcpuaffinity` or
  `+pemap`. On a host with more than 64 logical processors (Windows splits
  them into processor groups), placement across the groups has not been
  tested.
- **AMPI and Fortran.** Fortran is disabled, so Fortran AMPI is unavailable.
  C/C++ AMPI is not covered by the Windows CI tier.
- **CCS** (`++server`, used by liveViz, PythonCCS and CharmDebug) is
  untested on Windows. Its server opens a TCP listening port,
  and Windows Defender Firewall then asks for administrator approval.
- **Untested options.** `--build-shared` and compilers other than MSVC (for
  example clang-cl) have not been tested with these versions. On ARM64,
  clang-cl could not build Reconverse as it is: its context-switch code is
  in armasm syntax, which only Microsoft's `armasm64` assembles.
- **ARM64EC and ARM64X** (code that mixes ARM64 and x64 in one process) are
  not supported. `reconverse-win-arm8` builds plain ARM64 programs, which
  can load ARM64 DLLs only, not x64 ones.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `$VCINSTALLDIR is not set properly` | The Cygwin shell was not started from a Native Tools prompt. Start it as in [Open a build shell](#open-a-build-shell). |
| `needs MSVC targeting arm64, but this shell's MSVC environment targets x64` (or the reverse), or `MSVC here targets x64` from CMake | The prompt is for the other CPU. Open the prompt for your version. |
| `unix2nt_cc: cannot tell which CPU the MSVC environment targets` | `VSCMD_ARG_TGT_ARCH` is unset and `cl` is not on `PATH`. Start the shell from a Native Tools prompt. |
| `LNK1112: module machine type 'x64' conflicts with target machine type 'ARM64'` (or the reverse) | Objects or libraries from the other CPU, often a build directory or a third-party library built in the other prompt. Rebuild them for this CPU. |
| `$'\r': command not found`, or `bad interpreter` from `./build` | The checkout has CRLF line endings. Set `core.autocrlf false` and clone again. |
| `building Charm++ under MSYS or MinGW is not supported` | You are in Git Bash or MSYS2. Use Cygwin's bash. |
| CMake errors about paths such as `/cygdrive/...` or `C:/...` | Visual Studio's CMake is being used instead of Cygwin's. `command -v cmake` must print `/usr/bin/cmake`. |
| `cpp: command not found` while building `.ci` files | Install Cygwin's `gcc-core` package. |
| `LNK2038` mismatch for `RuntimeLibrary` or `_ITERATOR_DEBUG_LEVEL` | An object or library was built with a different C runtime. Rebuild it with `/MT`, as described under [Compiler flags and mixing in other libraries](#compiler-flags-and-mixing-in-other-libraries). |
| Stack trace shows only `module+offset` | The `.pdb` is missing. Keep it next to the `.exe`. |
