// PS2 LLM Demo - stories260K
#include "biw_engine.h"
#include "../ps2_biw_engine/src/overlay/biw_text.h"
#include "../ps2_biw_engine/src/geometry/simple_model_loader.h"
#include <eekernel.h>
#include <eeregs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sifrpc.h>
#include <sifdev.h>
#include <sif.h>
#include <malloc.h>
#include <sifdev.h>
#include <libcdvd.h>
#include <libpad.h>
#include <libdev.h>

#include "scene_pool_size.h"
#include "../ps2_biw_engine/src/memory/biw_mem.h"

#define TEXT_COLS 79
#define TEXT_ROWS 27
#define OUT_START_ROW 3


/* Block-based memory management via biw_mem */
static char memory_pool[BIW_SCENE_POOL_SIZE] = {1};
#define MAX_MEM_BLOCKS (BIW_SCENE_POOL_SIZE / BIW_MEM_BLOCK_SIZE)
static biw_mem_block_t block_meta[MAX_MEM_BLOCKS];
biw_mem_heap_t g_heap;
int g_alloc_scene_id = 0;
static int heap_initialized = 0;

static void ensure_heap_init(void) {
    if (!heap_initialized) {
        biw_mem_init(&g_heap, memory_pool, sizeof(memory_pool), block_meta, MAX_MEM_BLOCKS);
        heap_initialized = 1;
    }
}

void* malloc(size_t size) {
    ensure_heap_init();
    return biw_mem_alloc_persistent(&g_heap, size, g_alloc_scene_id);
}

void free(void* ptr) {
    ensure_heap_init();
    biw_mem_free_ptr(&g_heap, ptr);
}

static void simple_memset(void* ptr, int value, unsigned int size) {
    unsigned char* bytes = (unsigned char*)ptr;
    unsigned int i;
    for (i = 0; i < size; i++) {
        bytes[i] = (unsigned char)value;
    }
}

void* simple_memset_override(void* ptr, int value, unsigned int size) {
    simple_memset(ptr, value, size);
    return ptr;
}

void* simple_memcpy(void* dest, const void* src, unsigned int size) {
    unsigned char* d = (unsigned char*)dest;
    const unsigned char* s = (const unsigned char*)src;
    unsigned int i;
    for (i = 0; i < size; i++) {
        d[i] = s[i];
    }
    return dest;
}

void* memset(void* ptr, int value, unsigned int size) __attribute__((alias("simple_memset_override")));
void* memcpy(void* dest, const void* src, unsigned int size) __attribute__((alias("simple_memcpy")));

int strlen(const char* str) {
    int len = 0;
    while (str[len]) len++;
    return len;
}

static biw_context_t* g_context = NULL;
static biw_swapchain_t* g_swapchain = NULL;
static biw_color_t g_clear_color = {0.05f, 0.05f, 0.08f, 1.0f};

static char g_screen[TEXT_ROWS][TEXT_COLS + 1];
static int g_cur_row = OUT_START_ROW;
static int g_cur_col = 0;
static int g_tokens_since_render = 0;
#include "llama_ps2.c"

static llm_stats_t g_stats;
/* libpad expects a 256-byte DMA buffer aligned to 64 bytes */
static unsigned char g_pad_buf[256] __attribute__((aligned(64)));
static int g_pad_inited = 0;
static int g_pad_port_opened = 0;

/* Pad digital button masks (active low data, but we invert to active high) */
/* Custom mapping observed in this project (active-high) */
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

/* Prompt editing */
#define PROMPT_MAX 128
static char g_prompt_buf[PROMPT_MAX] = "Narcissistic Orange Man.";

static void console_clear(void) {
    int r, c;
    for (r = 0; r < TEXT_ROWS; r++) {
        for (c = 0; c < TEXT_COLS; c++) {
            g_screen[r][c] = ' ';
        }
        g_screen[r][TEXT_COLS] = '\0';
    }
    g_cur_row = OUT_START_ROW;
    g_cur_col = 0;
}

static void console_newline(void) {
    g_cur_row++;
    g_cur_col = 0;
    if (g_cur_row >= TEXT_ROWS) {
        int r;
        for (r = OUT_START_ROW; r < TEXT_ROWS - 1; r++) {
            memcpy(g_screen[r], g_screen[r + 1], TEXT_COLS + 1);
        }
        memset(g_screen[TEXT_ROWS - 1], ' ', TEXT_COLS);
        g_screen[TEXT_ROWS - 1][TEXT_COLS] = '\0';
        g_cur_row = TEXT_ROWS - 1;
    }
}

static void console_putc(char ch) {
    if (ch == '\n') {
        console_newline();
        return;
    }
    if (g_cur_col >= TEXT_COLS) {
        console_newline();
    }
    if (g_cur_row < TEXT_ROWS) {
        g_screen[g_cur_row][g_cur_col] = ch;
        g_cur_col++;
    }
}

static void console_puts(const char* s) {
    while (*s) {
        console_putc(*s++);
    }
}

static void render_console(void) {
    int r;
    biw_text_color(0);
    for (r = 0; r < TEXT_ROWS; r++) {
        biw_text_print(0, r, g_screen[r]);
    }
}

static void render_frame(void) {
    biw_clear_color(g_context, g_clear_color);
    render_console();
    biw_text_draw();
    biw_swapchain_present(g_swapchain);
    biw_text_clear();
}

static void console_write_line(int row, const char* text) {
    if (row < 0 || row >= TEXT_ROWS) return;
    memset(g_screen[row], ' ', TEXT_COLS);
    g_screen[row][TEXT_COLS] = '\0';
    strncpy(g_screen[row], text, TEXT_COLS);
}

static void update_header(void) {
    char line0[TEXT_COLS + 1];
    char line1[TEXT_COLS + 1];
    int mem_cur_kb = (int)(g_stats.mem_current / 1024);
    int mem_peak_kb = (int)(g_stats.mem_peak / 1024);

    memset(line0, ' ', TEXT_COLS);
    line0[TEXT_COLS] = '\0';
    snprintf(line0, TEXT_COLS, "PS2 LLM Demo - stories260K");

    memset(line1, ' ', TEXT_COLS);
    line1[TEXT_COLS] = '\0';
    snprintf(line1, TEXT_COLS,
             "tok/s: %.2f  tokens: %d  mem: %dK (peak %dK)",
             g_stats.tok_per_s, g_stats.tokens, mem_cur_kb, mem_peak_kb);

    strncpy(g_screen[0], line0, TEXT_COLS);
    strncpy(g_screen[1], line1, TEXT_COLS);
}

static void llm_stream_cb(const char* piece, void* user) {
    (void)user;
    console_puts(piece);
    g_tokens_since_render++;
    if (g_tokens_since_render >= 8) {
        g_tokens_since_render = 0;
        update_header();
        render_frame();
    }
}

static void load_iop_modules(void) {
    printf("Initializing IOP and CD-ROM system...\n");
    sceSifInitRpc(0);
    /* Initialize loadfile RPC + file I/O before CD usage */
    printf("PAD: before sceSifLoadFileReset\n");
    sceSifLoadFileReset();
    printf("PAD: after sceSifLoadFileReset\n");
    printf("PAD: before sceFsReset\n");
    sceFsReset();
    printf("PAD: after sceFsReset\n");
    /* Initialize IOP heap after file reset (matches SCE samples) */
    printf("PAD: before sceSifInitIopHeap\n");
    sceSifInitIopHeap();
    printf("PAD: after sceSifInitIopHeap\n");
    /* Initialize CD-ROM */
    {
        int r;
        r = sceCdInit(SCECdINIT);
        printf("PAD: sceCdInit=%d\n", r);
        r = sceCdMmode(SCECdCD);
        printf("PAD: sceCdMmode=%d\n", r);
        /* Wait for disk to be ready */
        do {
            r = sceCdDiskReady(0);
        } while (r == 0);
        printf("PAD: sceCdDiskReady=%d\n", r);
    }
    printf("CD-ROM system initialized\n");
}

static void reboot_iop_early(void) {
    /* No IOP reboot (use default IOPRP). */
}

/* Minimal LOADFILE RPC (based on OPL modmgr) */
#define LF_PATH_MAX 252
#define LF_ARG_MAX  252
#define SCE_EBINDMISS 0x10000
#define SCE_ECALLMISS 0x10001

static sceSifClientData g_lf_cd;
static int g_lf_init = 0;

struct _lf_module_load_arg {
    union {
        int arg_len;
        int result;
    } p;
    int modres;
    char path[LF_PATH_MAX];
    char args[LF_ARG_MAX];
} __attribute__((aligned(16)));

static int loadfile_init_rpc(void) {
    int r;
    int tries = 0;
    if (g_lf_init) return 0;
    while ((r = sceSifBindRpc(&g_lf_cd, 0x80000006, 0)) >= 0 && (g_lf_cd.serve == NULL)) {
        if (++tries > 1000) break;
        DelayThread(1000);
    }
    if (r < 0 || g_lf_cd.serve == NULL) return -SCE_EBINDMISS;
    g_lf_init = 1;
    return 0;
}

static int loadfile_module(const char* path) {
    struct _lf_module_load_arg arg;
    int r;
    if (loadfile_init_rpc() < 0) return -SCE_EBINDMISS;
    memset(&arg, 0, sizeof(arg));
    strncpy(arg.path, path, LF_PATH_MAX - 1);
    arg.path[LF_PATH_MAX - 1] = 0;
    arg.p.arg_len = 0;
    r = sceSifCallRpc(&g_lf_cd, 0 /* LF_F_MOD_LOAD */, 0, &arg, sizeof(arg), &arg, 8, NULL, NULL);
    if (r < 0) return -SCE_ECALLMISS;
    return arg.p.result;
}

static int load_iop_module_trylist(const char** paths, int count) {
    int i;
    int ret = -1;
    for (i = 0; i < count; i++) {
        if (!paths[i]) continue;
        ret = loadfile_module(paths[i]);
        if (ret >= 0) {
            printf("PAD: loaded %s (id=%d)\n", paths[i], ret);
            return ret;
        }
        if (ret == -SCE_EBINDMISS) {
            printf("PAD: loadfile bind missing for %s\n", paths[i]);
        } else if (ret == -SCE_ECALLMISS) {
            printf("PAD: loadfile RPC call failed for %s\n", paths[i]);
        }
        printf("PAD: load failed %s (%d)\n", paths[i], ret);
    }
    return ret;
}

static void log_cd_search(const char* path) {
    sceCdlFILE cdfile;
    int r = sceCdSearchFile(&cdfile, path);
    if (r) {
        printf("PAD: sceCdSearchFile ok %s (lsn=%u size=%u)\n",
               path, (unsigned int)cdfile.lsn, (unsigned int)cdfile.size);
    } else {
        printf("PAD: sceCdSearchFile failed for %s\n", path);
    }
}

static void init_pad(void) {
    int sio2_ret;
    int padm_ret;
    int ret;
    printf("PAD: init start\n");
    DelayThread(10000);
    printf("PAD: assuming SIF/CD already initialized\n");
    DelayThread(10000);
    const char* sio2_paths[] = {
        "cdrom0:\\SIO2MAN.IRX;1",
        "cdrom0:\\IRX\\SIO2MAN.IRX;1"
    };
    const char* padm_paths[] = {
        "cdrom0:\\PADMAN.IRX;1",
        "cdrom0:\\IRX\\PADMAN.IRX;1"
    };

    /* Diagnostics: verify CD filesystem lookup */
    printf("PAD: before sceCdSearchFile checks\n");
    log_cd_search("cdrom0:\\SIO2MAN.IRX;1");
    log_cd_search("cdrom0:\\IRX\\SIO2MAN.IRX;1");
    log_cd_search("cdrom0:\\PADMAN.IRX;1");
    log_cd_search("cdrom0:\\IRX\\PADMAN.IRX;1");
    printf("PAD: after sceCdSearchFile checks\n");
    DelayThread(10000);

    /* Load modules from cdrom (SCE sample style) */
    printf("PAD: before SIO2MAN load\n");
    sio2_ret = load_iop_module_trylist(sio2_paths, (int)(sizeof(sio2_paths) / sizeof(sio2_paths[0])));
    printf("PAD: SIO2MAN load=%d\n", sio2_ret);
    printf("PAD: before PADMAN load\n");
    padm_ret = load_iop_module_trylist(padm_paths, (int)(sizeof(padm_paths) / sizeof(padm_paths[0])));
    printf("PAD: PADMAN load=%d\n", padm_ret);
    printf("PAD: init end\n");
    /* Try opening pad even if module loads failed (BIOS may have them) */
    scePadInit(0);
    {
        int port_open = scePadPortOpen(0, 0, g_pad_buf);
        if (port_open >= 0) {
            int tries;
            /* Enable analog (also fine for digital) */
            scePadSetMainMode(0, 0, 1, 3);
            g_pad_inited = 1;
            g_pad_port_opened = 1;
            printf("PAD: port open ok (%d)\n", port_open);
            /* Give pad some time to become stable */
            for (tries = 0; tries < 60; tries++) {
                int st = scePadGetState(0, 0);
                if (st == scePadStateStable || st == scePadStateFindCTP1) {
                    break;
                }
                DelayThread(1000);
            }
            if (sio2_ret < 0 || padm_ret < 0) {
                printf("PAD: port opened despite module load failure\n");
            } else {
                printf("PAD: initialized\n");
            }
        } else {
            g_pad_inited = 1;
            printf("PAD: port open failed (%d)\n", port_open);
            if (sio2_ret < 0 || padm_ret < 0) {
                printf("PAD: port open failed (modules missing)\n");
            } else {
                printf("PAD: port open failed\n");
            }
        }
    }
}

static int wait_for_square_press(void) {
    unsigned char rdata[32];
    unsigned short pad;
    for (;;) {
        if (scePadRead(0, 0, rdata) > 0) {
            pad = (unsigned short)(0xffff ^ ((rdata[2] << 8) | rdata[3]));
            if (pad & PAD_BTN_SQUARE) return 1;
        }
    }
    return 0;
}

static void init_timer0(void) {
    *(volatile unsigned int *)0x10000010 = 0x82;
    *(volatile unsigned int *)0x10000000 = 0;
}

static unsigned short read_pad_state(void) {
    unsigned char rdata[32];
    int state = scePadGetState(0, 0);
    if (state == scePadStateStable || state == scePadStateFindCTP1) {
        if (scePadRead(0, 0, rdata) > 0) {
            return (unsigned short)(0xffff ^ ((rdata[2] << 8) | rdata[3]));
        }
    } else {
        /* Try reading anyway; some emulators never report stable */
        if (scePadRead(0, 0, rdata) > 0) {
            return (unsigned short)(0xffff ^ ((rdata[2] << 8) | rdata[3]));
        }
    }
    return 0;
}

typedef enum {
    UI_IDLE = 0,
    UI_KEYBOARD = 1,
    UI_GENERATING = 2
} ui_mode_t;

typedef struct {
    int col;
    int row;
} kb_cursor_t;

static const char* g_kb_rows[] = {
    "A B C D E F G H",
    "I J K L M N O P",
    "Q R S T U V W X",
    "Y Z . , ' ? ! -",
    "SPACE DEL CLEAR OK CANCEL"
};

/* debug helper: disabled by default */
#if 0
static void render_pad_state_line(unsigned short pad) {
    char line[64];
    snprintf(line, sizeof(line), "PAD: buttons=0x%04X", (unsigned int)pad);
    console_write_line(2, line);
}
#endif

static void render_keyboard(const char* prompt, kb_cursor_t cur) {
    int r;
    console_clear();
    console_write_line(0, "Edit Prompt (X=select, TRI=cancel, OK=submit)");
    console_write_line(1, prompt);
    console_write_line(2, " ");
    for (r = 0; r < 5; r++) {
        console_write_line(OUT_START_ROW + r, g_kb_rows[r]);
    }
    /* highlight: add brackets around selected key in an overlay line */
    {
        char line[TEXT_COLS + 1];
        int base_row = OUT_START_ROW + cur.row;
        int i, col_idx = 0, cell = 0;
        strncpy(line, g_screen[base_row], TEXT_COLS);
        line[TEXT_COLS] = '\0';

        if (cur.row < 4) {
            for (i = 0; i < TEXT_COLS && line[i]; i++) {
                if (line[i] != ' ') {
                    if (cell == cur.col) {
                        if (i > 0) line[i - 1] = '[';
                        line[i + 1] = ']';
                        break;
                    }
                    cell++;
                }
            }
        } else {
            /* last row has 5 keys */
            const int key_pos[] = {0, 6, 10, 16, 19};
            const int key_len[] = {5, 3, 5, 2, 6};
            if (cur.col >= 0 && cur.col < 5) {
                int p = key_pos[cur.col];
                int len = key_len[cur.col];
                if (p < TEXT_COLS) line[p] = '[';
                if (p + len - 1 < TEXT_COLS) line[p + len - 1] = ']';
            }
        }
        console_write_line(base_row, line);
    }
    render_frame();
}

static char kb_get_key(int row, int col, int* special) {
    *special = 0;
    if (row < 4) {
        const char* rowstr = g_kb_rows[row];
        int cell = 0;
        int i;
        for (i = 0; rowstr[i]; i++) {
            if (rowstr[i] == ' ') continue;
            if (cell == col) return rowstr[i];
            cell++;
        }
        return 0;
    }
    *special = 1;
    if (col == 0) return ' ';   /* SPACE */
    if (col == 1) return '\b';  /* DEL */
    if (col == 2) return 0x7f;  /* CLEAR */
    if (col == 3) return '\r';  /* OK */
    if (col == 4) return 0x1b;  /* CANCEL */
    return 0;
}

static void clamp_cursor(kb_cursor_t* cur) {
    if (cur->row < 0) cur->row = 0;
    if (cur->row > 4) cur->row = 4;
    if (cur->row < 4) {
        if (cur->col < 0) cur->col = 0;
        if (cur->col > 7) cur->col = 7;
    } else {
        if (cur->col < 0) cur->col = 0;
        if (cur->col > 4) cur->col = 4;
    }
}

static void run_generation(const unsigned char* model_data, int model_size,
                           const unsigned char* tok_data, int tok_size,
                           const char* prompt) {
    console_clear();
    update_header();
    console_puts("Prompt: ");
    console_puts(prompt);
    console_newline();
    console_newline();
    console_puts("Generating...\n");
    render_frame();

    memset(&g_stats, 0, sizeof(g_stats));
    if (llm_generate_from_buffers(model_data, (size_t)model_size,
                                  tok_data, (size_t)tok_size,
                                  prompt, 256, 0.7f, 0.9f,
                                  llm_stream_cb, NULL, &g_stats) != 0) {
        const llm_error_info_t* err = llm_get_error_info();
        char buf[128];
        console_puts("LLM ERROR\n");
        snprintf(buf, sizeof(buf), "code: %d", err->error_code);
        console_puts(buf);
        console_newline();
        snprintf(buf, sizeof(buf), "dim:%d hid:%d layers:%d",
                 err->cfg.dim, err->cfg.hidden_dim, err->cfg.n_layers);
        console_puts(buf);
        console_newline();
        snprintf(buf, sizeof(buf), "heads:%d kv:%d vocab:%d",
                 err->cfg.n_heads, err->cfg.n_kv_heads, err->cfg.vocab_size);
        console_puts(buf);
        console_newline();
        snprintf(buf, sizeof(buf), "seq:%d shared:%d",
                 err->cfg.seq_len, err->shared_weights);
        console_puts(buf);
        console_newline();
        snprintf(buf, sizeof(buf), "exp:%lu size:%lu",
                 (unsigned long)err->expected_bytes, (unsigned long)err->model_size);
        console_puts(buf);
        console_newline();
        update_header();
        render_frame();
    }

    update_header();
    render_frame();
}

int main(void) {
    biw_engine_t* engine = NULL;
    unsigned char* model_data = NULL;
    unsigned char* tok_data = NULL;
    int model_size = 0;
    int tok_size = 0;
    const char* prompt = g_prompt_buf;
    ui_mode_t mode = UI_IDLE;
    int idle_drawn = 0;
    int idle_prompt_wait = 1;
    kb_cursor_t kb = {0, 0};
    unsigned short pad_prev = 0;
    unsigned short pad_display_prev = 0xffff;

    printf("PS2 LLM Demo: Starting\n");

    reboot_iop_early();
    load_iop_modules();
    init_pad();
    init_timer0();

    if (biw_engine_init(&engine, BIW_RENDER_PS2_GS) != 0) {
        printf("Engine init failed\n");
        return -1;
    }
    if (biw_context_create(engine, &g_context) != 0) {
        printf("Context create failed\n");
        return -1;
    }
    if (biw_context_make_current(g_context) != 0) {
        printf("Make current failed\n");
        return -1;
    }
    if (biw_swapchain_create(g_context, &g_swapchain, 640, 224, BIW_FORMAT_RGBA32) != 0) {
        printf("Swapchain create failed\n");
        return -1;
    }

    biw_text_init();
    console_clear();
    update_header();
    if (!g_pad_inited) {
        console_puts("PAD: init failed\n");
    } else if (!g_pad_port_opened) {
        console_puts("PAD: port open failed\n");
    } else {
        console_puts("PAD: ready\n");
    }
    console_puts("Prompt: ");
    console_puts(prompt);
    console_newline();
    console_newline();
    /* render_pad_state_line(0); */
    render_frame();

    printf("Loading model and tokenizer...\n");
    model_data = simple_file_load_raw("stories260K.bin", &model_size);
    tok_data = simple_file_load_raw("tok512.bin", &tok_size);

    if (!model_data || !tok_data) {
        console_puts("Failed to load model/tokenizer\n");
        render_frame();
        return -1;
    }

    /* Auto-generate once at startup */
    mode = UI_GENERATING;
    run_generation(model_data, model_size, tok_data, tok_size, prompt);
    mode = UI_IDLE;
    idle_drawn = 0;
    idle_prompt_wait = 1;

    for (;;) {
        unsigned short pad = read_pad_state();
        unsigned short pressed = pad & (unsigned short)(~pad_prev);
        pad_prev = pad;

        if (pressed) {
            /* printf("PAD: pressed=0x%04X (held=0x%04X)\n",
                   (unsigned int)pressed, (unsigned int)pad); */
        }

        if (mode == UI_IDLE) {
            if (!idle_drawn) {
                if (idle_prompt_wait) {
                    DelayThread(800000);
                    idle_prompt_wait = 0;
                }
                console_puts("\n\nPress SQUARE to regenerate (X=edit prompt)...\n");
                render_frame();
                idle_drawn = 1;
            }
            if (pad != pad_display_prev) {
                /* render_pad_state_line(pad);
                render_frame(); */
                pad_display_prev = pad;
            }
            if (pressed & PAD_BTN_SQUARE) { /* SQUARE */
                mode = UI_GENERATING;
                run_generation(model_data, model_size, tok_data, tok_size, prompt);
                mode = UI_IDLE;
                idle_drawn = 0;
                idle_prompt_wait = 1;
            } else if (pressed & PAD_BTN_CROSS) { /* X */
                mode = UI_KEYBOARD;
                kb.col = 0;
                kb.row = 0;
                render_keyboard(prompt, kb);
                render_frame();
            }
        } else if (mode == UI_KEYBOARD) {
            if (pressed & PAD_BTN_TRIANGLE) { /* TRIANGLE */
                mode = UI_IDLE;
                console_clear();
                update_header();
                console_puts("Prompt: ");
                console_puts(prompt);
                console_newline();
                console_newline();
                render_frame();
                idle_drawn = 0;
            } else {
                int moved = 0;
                if (pressed & PAD_BTN_UP) { kb.row -= 1; moved = 1; } /* UP */
                if (pressed & PAD_BTN_DOWN) { kb.row += 1; moved = 1; } /* DOWN */
                if (pressed & PAD_BTN_LEFT) { kb.col -= 1; moved = 1; } /* LEFT */
                if (pressed & PAD_BTN_RIGHT) { kb.col += 1; moved = 1; } /* RIGHT */
                if (moved) {
                    clamp_cursor(&kb);
                    render_keyboard(prompt, kb);
                    render_frame();
                }
                if (pressed & PAD_BTN_CROSS) { /* X select */
                    int special = 0;
                    char key = kb_get_key(kb.row, kb.col, &special);
                    size_t len = strlen(g_prompt_buf);
                    if (!special && key != 0) {
                        if (len + 1 < PROMPT_MAX) {
                            g_prompt_buf[len] = key;
                            g_prompt_buf[len + 1] = '\0';
                        }
                    } else if (key == ' ') {
                        if (len + 1 < PROMPT_MAX) {
                            g_prompt_buf[len] = ' ';
                            g_prompt_buf[len + 1] = '\0';
                        }
                    } else if (key == '\b') {
                        if (len > 0) g_prompt_buf[len - 1] = '\0';
                    } else if (key == 0x7f) {
                        g_prompt_buf[0] = '\0';
                    } else if (key == '\r') {
                        mode = UI_GENERATING;
                        run_generation(model_data, model_size, tok_data, tok_size, prompt);
                        mode = UI_IDLE;
                        idle_drawn = 0;
                        idle_prompt_wait = 1;
                    } else if (key == 0x1b) {
                        mode = UI_IDLE;
                        console_clear();
                        update_header();
                        console_puts("Prompt: ");
                        console_puts(prompt);
                        console_newline();
                        console_newline();
                        render_frame();
                        idle_drawn = 0;
                    }
                    if (mode == UI_KEYBOARD) {
                        render_keyboard(prompt, kb);
                        render_frame();
                    }
                }
            }
        }
    }

    return 0;
}
#include <sifrpc.h>
