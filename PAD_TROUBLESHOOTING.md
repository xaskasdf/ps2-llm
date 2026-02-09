# PS2 Pad Troubleshooting (PS2 LLM Demo)

This document summarizes the pad input issues we hit, the observed symptoms/logs, and the fixes applied.

## Symptoms
- No controller input detected (Square/X/D-pad do nothing).
- Logs show repeated failures to load pad modules:
  - `PAD: load failed ... (-65540)`
  - `sceCdSearchFile failed for cdrom0:SIO2MAN.IRX;1` and `PADMAN.IRX`
- IOP reboot attempts hang or timeout:
  - `IOP: sync timeout after reboot (tries=300/1000)`
- `sceSifInitIopHeap` can hang on this BIOS in some sequences.

## Root Causes
1. **IOP modules not found on disc / wrong paths**
   - `SIO2MAN.IRX` and `PADMAN.IRX` were not reliably found by `sceCdSearchFile`.
   - Incorrect load paths or files not present in root.

2. **Wrong pad button bitmasks**
   - Bitmasks for Square/X/D-pad were incorrect, so presses were ignored even when pad reads succeeded.

3. **Double pad initialization (engine vs game)**
   - Engine pad init ran after game pad init and logged failures or could conflict.

4. **Fragile SIF/IOP init order**
   - Some sequences with `sceSifInitIopHeap` or IOP reboot would hang or fail on this BIOS.

## Fixes Applied

### 0) IOPRP image attempt (and why it was deferred)
We tried IOP reboot with `IOPRP300.IMG` (and `rom0:UDNL cdrom:IOPRP300.IMG;1`), but on this BIOS it timed out:

- `IOP: rebooting with IOPRP300.IMG...`
- `IOP: sync timeout after reboot (tries=300/1000)`

So we stayed on default IOPRP and loaded pad IRX modules directly from CD.

**Advantages of IOPRP image (when it works):**
- Consistent module baseline across BIOSes (fewer “missing module” surprises).
- Cleaner boot state for SIF/RPC and IOP heap.
- Lets you bake required IOP drivers into a single image and avoid fragile ad‑hoc loads.

If we revisit this, we’ll need a BIOS‑compatible reboot sequence and correct UDNL params.

### 1) Ensure IRX files are present on disc (root + IRX/)
Files included in the ISO:
- `cdrom0:SIO2MAN.IRX;1`
- `cdrom0:IRX/SIO2MAN.IRX;1`
- `cdrom0:PADMAN.IRX;1`
- `cdrom0:IRX/PADMAN.IRX;1`

Observed working load sequence (success):
- `loadmodule: fname cdrom0:SIO2MAN.IRX;1 ... ret 0`
- `loadmodule: fname cdrom0:PADMAN.IRX;1 ... ret 0`

### 2) Use loadfile RPC to load modules from CD
In `game_main.c`, module loading uses:
- `sceSifLoadFileReset()`
- `sceFsReset()`
- `sceSifInitIopHeap()`
- `sceCdInit()` + `sceCdDiskReady()`
- `sceSifLoadModule()` via loadfile RPC

This avoids the earlier DMA buffer loader path failures.

**Key snippet (loadfile RPC + CD init):**
```c
sceSifInitRpc(0);
sceSifLoadFileReset();
sceFsReset();
sceSifInitIopHeap();
sceCdInit(SCECdINIT);
sceCdMmode(SCECdCD);
while (sceCdDiskReady(0) == 0) { }
```

**Key snippet (loadfile RPC + trylist):**
```c
static int load_iop_module_trylist(const char** paths, int count) {
    for (int i = 0; i < count; i++) {
        int ret = loadfile_module(paths[i]); /* sceSifCallRpc(0x80000006, ...) */
        if (ret >= 0) return ret;
    }
    return -1;
}
```

### 3) Correct pad button masks (project-specific mapping)
For this project the observed mapping is **not** the usual libpad defaults. We updated to:
- `X = 0x0040`
- `O = 0x0020`
- `[] = 0x0080`
- `TRIANGLE = 0x0010`
- `UP = 0x1000`, `RIGHT = 0x2000`, `DOWN = 0x4000`, `LEFT = 0x8000`
- `SELECT = 0x0100`, `START = 0x0800`
- `L1 = 0x0004`, `R1 = 0x0008`, `L2 = 0x0001`, `R2 = 0x0002`
- `L3 = 0x0200`, `R3 = 0x0400`

This mapping was the main reason pad input seemed dead even after module load success.

**Key snippet (mask definitions, project mapping):**
```c
#define PAD_BTN_SELECT   0x0100
#define PAD_BTN_L3       0x0200
#define PAD_BTN_R3       0x0400
#define PAD_BTN_START    0x0800
#define PAD_BTN_UP       0x1000
#define PAD_BTN_RIGHT    0x2000
#define PAD_BTN_DOWN     0x4000
#define PAD_BTN_LEFT     0x8000
#define PAD_BTN_L2       0x0001
#define PAD_BTN_R2       0x0002
#define PAD_BTN_L1       0x0004
#define PAD_BTN_R1       0x0008
#define PAD_BTN_TRIANGLE 0x0010
#define PAD_BTN_CIRCLE   0x0020
#define PAD_BTN_CROSS    0x0040
#define PAD_BTN_SQUARE   0x0080
```

**Key snippet (active‑high conversion):**
```c
unsigned short pad = (unsigned short)(0xffff ^ ((rdata[2] << 8) | rdata[3]));
```

### 4) Guard against engine pad re-init
Engine pad init now checks if a port is already open. If so, it skips module loads/port open.
This prevents module load spam or conflicts when game already opened the pad.

### 5) Add debugging
- On-screen line: `PAD: buttons=0x____` updates when pad changes.
- Debug print on any press: `PAD: pressed=0x____ (held=0x____)`

This allows verifying pad reads immediately.

**Key snippet (on‑screen + debugger log):**
```c
if (pressed) {
    printf("PAD: pressed=0x%04X (held=0x%04X)\n", pressed, pad);
}
```

## Known Good Log Pattern
When pad loads correctly:
- `RegisterLibraryEntries: sio2man version 2.07`
- `loadmodule: id XX, ret 0`
- `RegisterLibraryEntries: padman version 2.04`
- `PAD: port open ok (1)`
- `Pad: DS2 Config Finished - P1/S1 ...`

## If Pad Still Doesn’t Work
1. Verify the ISO actually contains the IRX files at both paths.
2. Confirm the on-screen `PAD: buttons=0x____` line changes when pressing buttons.
3. Check console for `PAD: pressed=...` log lines.
4. Ensure button masks remain standard (Square = 0x0001, Cross = 0x0002, etc.).
5. If logs show module loads succeed but inputs still zero, verify `scePadRead` returns > 0 and `scePadGetState` is stable or `FindCTP1`.

## Files Touched
- `game_main.c` (pad init, masks, on-screen/debug logging)
- `gs_device_real.c` (engine pad init guard)
- `cd_rom/` (IRX files)
