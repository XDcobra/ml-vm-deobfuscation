/*
 * TCG plugin of the native-trace pilot (ADR-033). Fixed 27-byte records in execution order:
 *   'B' vcpu:u8 0:u8    pc:u64 0:u64    0:u64       -- a translation block starts executing
 *   'L' vcpu:u8 size:u8 pc:u64 addr:u64 value:u64   -- a load of 1, 2 or 4 bytes
 * Eight-byte loads (pointers, Go ints) are not recorded: they dominate the volume, and the bytecode
 * is read with narrower loads. Everything here is what an analyst with a DBI framework sees; no
 * symbol or VM knowledge is used.
 * Usage: qemu-aarch64 -plugin /opt/qemu/libvmtrace.so,out=trace.bin ./binary args
 *
 * Optional arguments of the E6 stack study (docs/11_e6_native_stack.md); without them the output is
 * byte-identical to the pilot:
 *   wide=1    also record 8-byte loads ('L', size 8); a 16-byte access becomes two 8-byte records
 *             (addr, addr + 8) with the low and the high half
 *   stores=1  also record stores of every size, same layout with tag 'S'
 */
#include <glib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <qemu-plugin.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

#define REC 27

static FILE *out;
static GMutex lock;
static int opt_wide;     /* record 8- and 16-byte loads */
static int opt_stores;   /* record stores */

static void emit(uint8_t tag, unsigned int vcpu, uint8_t size, uint64_t pc, uint64_t addr,
                 uint64_t value)
{
    uint8_t rec[REC];
    rec[0] = tag;
    rec[1] = (uint8_t)vcpu;
    rec[2] = size;
    memcpy(rec + 3, &pc, 8);
    memcpy(rec + 11, &addr, 8);
    memcpy(rec + 19, &value, 8);
    g_mutex_lock(&lock);
    fwrite(rec, REC, 1, out);
    g_mutex_unlock(&lock);
}

static void tb_exec(unsigned int vcpu, void *udata)
{
    emit('B', vcpu, 0, (uint64_t)(uintptr_t)udata, 0, 0);
}

static void mem_access(unsigned int vcpu, qemu_plugin_meminfo_t info, uint64_t vaddr, void *udata)
{
    unsigned shift = qemu_plugin_mem_size_shift(info);
    int store = qemu_plugin_mem_is_store(info);
    if ((store && !opt_stores) || (!store && shift > 2 && !opt_wide)) {
        return;
    }
    uint8_t tag = store ? 'S' : 'L';
    uint64_t pc = (uint64_t)(uintptr_t)udata;
    qemu_plugin_mem_value v = qemu_plugin_mem_get_value(info);
    uint64_t value = 0;
    switch (v.type) {
    case QEMU_PLUGIN_MEM_VALUE_U8:
        value = v.data.u8;
        break;
    case QEMU_PLUGIN_MEM_VALUE_U16:
        value = v.data.u16;
        break;
    case QEMU_PLUGIN_MEM_VALUE_U32:
        value = v.data.u32;
        break;
    case QEMU_PLUGIN_MEM_VALUE_U64:
        value = v.data.u64;
        break;
    case QEMU_PLUGIN_MEM_VALUE_U128:
        emit(tag, vcpu, 8, pc, vaddr, v.data.u128.low);
        emit(tag, vcpu, 8, pc, vaddr + 8, v.data.u128.high);
        return;
    default:
        return;
    }
    emit(tag, vcpu, (uint8_t)(1u << shift), pc, vaddr, value);
}

static void tb_trans(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    qemu_plugin_register_vcpu_tb_exec_cb(tb, tb_exec, QEMU_PLUGIN_CB_NO_REGS,
                                         (void *)(uintptr_t)qemu_plugin_tb_vaddr(tb));
    size_t n = qemu_plugin_tb_n_insns(tb);
    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        qemu_plugin_register_vcpu_mem_cb(insn, mem_access, QEMU_PLUGIN_CB_NO_REGS,
                                         opt_stores ? QEMU_PLUGIN_MEM_RW : QEMU_PLUGIN_MEM_R,
                                         (void *)(uintptr_t)qemu_plugin_insn_vaddr(insn));
    }
}

static void at_exit(qemu_plugin_id_t id, void *p)
{
    fclose(out);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id, const qemu_info_t *info,
                                           int argc, char **argv)
{
    const char *path = "trace.bin";
    for (int i = 0; i < argc; i++) {
        if (g_str_has_prefix(argv[i], "out=")) {
            path = argv[i] + 4;
        } else if (g_str_equal(argv[i], "wide=1")) {
            opt_wide = 1;
        } else if (g_str_equal(argv[i], "stores=1")) {
            opt_stores = 1;
        }
    }
    out = fopen(path, "wb");
    if (!out) {
        return -1;
    }
    setvbuf(out, NULL, _IOFBF, 1 << 22);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans);
    qemu_plugin_register_atexit_cb(id, at_exit, NULL);
    return 0;
}
