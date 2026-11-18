/* hf_sampler.c — single-file high-frequency sampler for embodiedperf.hf
 *
 * Samples nanosecond-resolution scheduler counters for a fixed set of target
 * processes (and their threads) plus per-CPU counters, a Jetson GR3D load
 * node, and a slow lane of hwmon power rails / RSS / cpufreq / thermal /
 * devfreq readings.  Output is one JSON header line followed by packed
 * little-endian binary records.
 *
 * Design contract:
 *   - two timerfd lanes with absolute deadlines; missed deadlines are
 *     skipped and counted, never burst-recovered;
 *   - zero heap allocation and zero formatting on the sample path;
 *   - a writer thread owns disk I/O behind a double buffer; when both
 *     buffers are busy the sample is dropped and counted, never blocked;
 *   - every timestamp is CLOCK_MONOTONIC (same domain as Python
 *     time.perf_counter_ns on Linux);
 *   - the sampler tracks its own threads like any other target so its cost
 *     is first-class data;
 *   - missing sources degrade per-source at probe time and are recorded in
 *     the header, except per-task schedstat which is required (fail-closed
 *     with a clear message).
 *
 * Build: cc -O2 -Wall -Wextra -std=c11 -o hf_sampler hf_sampler.c -lpthread
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/timerfd.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define TRACE_VERSION 1
#define TYPE_FAST 1
#define TYPE_SLOW 2
#define TYPE_TASKTABLE 3
#define FAST_FLAG_CPU 0x01
#define FAST_FLAG_TASKS 0x02

#define MAX_TARGETS 8
#define MAX_TASKS 512
#define MAX_RAILS 16
#define MAX_THERMAL 16
#define MAX_CPUFREQ 288
#define MAX_CPUS 288
#define COMM_LEN 16
#define BUF_CAP (4u << 20)
#define REC_CAP (64u << 10)
#define CPU_READ_CAP (1u << 20)
#define ABSENT_U32 0xFFFFFFFFu
#define ABSENT_U64 0xFFFFFFFFFFFFFFFFull
#define ABSENT_I32 INT32_MIN

typedef struct {
    char name[48];
    int kind; /* 0 = vi (mV file + mA file), 1 = uw (single microwatt file) */
    char path_a[256];
    char path_b[256];
    int fd_a;
    int fd_b;
} rail_t;

typedef struct {
    char name[48];
    char path[256];
    int fd;
} thermal_t;

typedef struct {
    int cpu_id;
    char path[256];
    int fd;
} cpufreq_t;

typedef struct {
    uint32_t tgid;
    uint8_t kind_base; /* 0 = workload process, 2 = sampler self */
    int statm_fd;
    bool live;
} target_t;

typedef struct {
    uint16_t slot;
    uint32_t tgid;
    uint32_t tid;
    uint8_t kind; /* 0 process main thread, 1 thread, 2 sampler-self task */
    char comm[COMM_LEN];
    int fd;
    bool live;
} task_t;

/* ------------------------------------------------------------------ */
/* Globals                                                             */
/* ------------------------------------------------------------------ */

static struct {
    const char *out_path;
    const char *proc_root;
    double fast_hz, slow_hz;
    long thread_every, cpu_every;
    double duration_s;
    long max_mb;
    long affinity_cpu; /* -1 = unset */
    bool rt;
    bool no_self;
    const char *tag;
    char gr3d_path[256];
    char devfreq_path[256];

    target_t targets[MAX_TARGETS];
    int ntargets;
    rail_t rails[MAX_RAILS];
    int nrails;
    thermal_t thermals[MAX_THERMAL];
    int nthermal;
    cpufreq_t cpufreqs[MAX_CPUFREQ];
    int ncpufreq;

    task_t tasks[MAX_TASKS];
    int ntasks;
    uint16_t next_slot;
    pthread_mutex_t task_mu; /* guards tasks/ntasks between lanes */

    int cpu_fd;   /* /proc/schedstat, -1 if absent */
    uint64_t cpu_read_cost_ns;   /* one full schedstat read, measured at init */
    int cpu_read_every_slow;     /* refresh snapshot every Nth slow tick */
    int gr3d_fd;  /* -1 if absent */
    int devfreq_fd;
    int ncpu;
    long schedstat_version;
    long page_size;
    uint64_t t0_ns;
    uint64_t end_ns; /* 0 = no duration limit */
    uint64_t max_bytes;

    FILE *out;

    /* double buffer */
    uint8_t buf_a[BUF_CAP], buf_b[BUF_CAP];
    uint8_t *active;
    size_t active_len;
    uint8_t *pending;
    size_t pending_len;
    bool writer_stop;
    pthread_mutex_t io_mu;
    pthread_cond_t data_cond;  /* signalled when pending set or stop */
    pthread_cond_t space_cond; /* signalled when pending consumed */

    /* stats (each written by one thread; read after joins) */
    uint64_t fast_taken, fast_skipped;
    uint64_t slow_taken, slow_skipped;
    uint64_t dropped_records; /* under io_mu */
    uint64_t tasks_overflow;  /* tasks refused because MAX_TASKS was hit */
    uint64_t bytes_written;   /* writer thread */
    uint64_t fast_hist[32], slow_hist[32];
    const char *stop_reason;
} g;

static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

/* ------------------------------------------------------------------ */
/* Small helpers                                                       */
/* ------------------------------------------------------------------ */

__attribute__((noreturn, format(printf, 1, 2))) static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("hf_sampler: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(2);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int hist_bucket(uint64_t us) {
    int b = 0;
    while (us > 1 && b < 31) {
        us >>= 1;
        b++;
    }
    return b;
}

/* Parse up to `max` unsigned decimal integers from buf. Returns count. */
static int parse_u64s(const char *buf, size_t len, uint64_t *vals, int max) {
    int n = 0;
    size_t i = 0;
    while (i < len && n < max) {
        while (i < len && !isdigit((unsigned char)buf[i]) && buf[i] != '-') {
            i++;
        }
        if (i >= len) {
            break;
        }
        bool neg = false;
        if (buf[i] == '-') {
            neg = true;
            i++;
            if (i >= len || !isdigit((unsigned char)buf[i])) {
                continue;
            }
        }
        uint64_t v = 0;
        while (i < len && isdigit((unsigned char)buf[i])) {
            v = v * 10 + (uint64_t)(buf[i] - '0');
            i++;
        }
        vals[n++] = neg ? (uint64_t)(-(int64_t)v) : v;
    }
    return n;
}

/* pread whole file from offset 0. Returns bytes or -1.
 * Single read: only for files guaranteed to fit one seq_file batch
 * (per-task schedstat, hwmon values, one-line sysfs files). */
static ssize_t pread_all(int fd, char *buf, size_t cap) {
    if (fd < 0) {
        return -1;
    }
    ssize_t r = pread(fd, buf, cap - 1, 0);
    if (r >= 0) {
        buf[r] = '\0';
    }
    return r;
}

/* Read a whole seq_file (e.g. /proc/schedstat): rewind, then sequential
 * read()s until EOF. seq_files return one internal batch (~4KB) per call,
 * so a single pread silently truncates the per-CPU block beyond the first
 * few CPUs (even an 8-core Jetson exceeds one batch once domain lines are
 * counted). Positional preads are no fix: seq_file regenerates content up
 * to the offset on every call, turning the loop O(N^2) and blowing the
 * 1 ms fast-lane budget on many-core hosts. Sequential reads keep the
 * kernel-side iterator, so the loop stays O(N). */
static ssize_t seq_read_full(int fd, char *buf, size_t cap) {
    if (fd < 0) {
        return -1;
    }
    if (lseek(fd, 0, SEEK_SET) == (off_t)-1) {
        return -1;
    }
    size_t total = 0;
    while (total < cap - 1) {
        ssize_t r = read(fd, buf + total, cap - 1 - total);
        if (r < 0) {
            return -1;
        }
        if (r == 0) {
            break;
        }
        total += (size_t)r;
    }
    buf[total] = '\0';
    return (ssize_t)total;
}

/* Read first integer from a small file; false on failure. */
static bool read_file_u64(int fd, uint64_t *out) {
    char buf[128];
    ssize_t r = pread_all(fd, buf, sizeof(buf));
    if (r <= 0) {
        return false;
    }
    uint64_t vals[1];
    if (parse_u64s(buf, (size_t)r, vals, 1) != 1) {
        return false;
    }
    *out = vals[0];
    return true;
}

static bool read_file_i64(int fd, int64_t *out) {
    char buf[128];
    ssize_t r = pread_all(fd, buf, sizeof(buf));
    if (r <= 0) {
        return false;
    }
    /* allow a leading minus (thermal can be negative) */
    char *p = buf;
    while (*p && !isdigit((unsigned char)*p) && *p != '-') {
        p++;
    }
    if (!*p) {
        return false;
    }
    errno = 0;
    long long v = strtoll(p, NULL, 10);
    if (errno != 0) {
        return false;
    }
    *out = (int64_t)v;
    return true;
}

/* ------------------------------------------------------------------ */
/* Wire helpers (little-endian, alignment-safe)                        */
/* ------------------------------------------------------------------ */

typedef struct {
    uint8_t *p;
    size_t n;
    size_t cap;
} wbuf_t;

static void w8(wbuf_t *w, uint8_t v) {
    w->p[w->n++] = v;
}

static void w16(wbuf_t *w, uint16_t v) {
    w->p[w->n++] = (uint8_t)v;
    w->p[w->n++] = (uint8_t)(v >> 8);
}

static void w32(wbuf_t *w, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        w->p[w->n++] = (uint8_t)(v >> (8 * i));
    }
}

static void w64(wbuf_t *w, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        w->p[w->n++] = (uint8_t)(v >> (8 * i));
    }
}

static void patch32(wbuf_t *w, size_t off, uint32_t v) {
    for (int i = 0; i < 4; i++) {
        w->p[off + i] = (uint8_t)(v >> (8 * i));
    }
}

static void patch16(wbuf_t *w, size_t off, uint16_t v) {
    w->p[off] = (uint8_t)v;
    w->p[off + 1] = (uint8_t)(v >> 8);
}

/* ------------------------------------------------------------------ */
/* Double buffer + writer thread                                       */
/* ------------------------------------------------------------------ */

static void submit_record(const uint8_t *rec, size_t len) {
    pthread_mutex_lock(&g.io_mu);
    if (g.active_len + len > BUF_CAP) {
        if (g.pending == NULL) {
            g.pending = g.active;
            g.pending_len = g.active_len;
            g.active = (g.active == g.buf_a) ? g.buf_b : g.buf_a;
            g.active_len = 0;
            pthread_cond_signal(&g.data_cond);
        } else {
            g.dropped_records++;
            pthread_mutex_unlock(&g.io_mu);
            return;
        }
    }
    memcpy(g.active + g.active_len, rec, len);
    g.active_len += len;
    pthread_mutex_unlock(&g.io_mu);
}

/* Rotate the active buffer toward disk if the writer is idle. */
static void flush_active(void) {
    pthread_mutex_lock(&g.io_mu);
    if (g.active_len > 0 && g.pending == NULL) {
        g.pending = g.active;
        g.pending_len = g.active_len;
        g.active = (g.active == g.buf_a) ? g.buf_b : g.buf_a;
        g.active_len = 0;
        pthread_cond_signal(&g.data_cond);
    }
    pthread_mutex_unlock(&g.io_mu);
}

static void *writer_main(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g.io_mu);
        while (g.pending == NULL && !g.writer_stop) {
            pthread_cond_wait(&g.data_cond, &g.io_mu);
        }
        if (g.pending == NULL && g.writer_stop) {
            pthread_mutex_unlock(&g.io_mu);
            return NULL;
        }
        uint8_t *buf = g.pending;
        size_t len = g.pending_len;
        pthread_mutex_unlock(&g.io_mu);

        size_t done = 0;
        while (done < len) {
            size_t wrote = fwrite(buf + done, 1, len - done, g.out);
            if (wrote == 0) {
                fprintf(stderr, "hf_sampler: write failed: %s\n", strerror(errno));
                g_stop = 1;
                g.stop_reason = "write_error";
                break;
            }
            done += wrote;
        }
        g.bytes_written += done;
        if (g.max_bytes && g.bytes_written >= g.max_bytes && !g_stop) {
            g_stop = 1;
            g.stop_reason = "size_limit";
        }
        pthread_mutex_lock(&g.io_mu);
        g.pending = NULL;
        g.pending_len = 0;
        pthread_cond_signal(&g.space_cond);
        pthread_mutex_unlock(&g.io_mu);
    }
}

static void drain_and_stop_writer(void) {
    pthread_mutex_lock(&g.io_mu);
    while (g.pending != NULL) {
        pthread_cond_wait(&g.space_cond, &g.io_mu);
    }
    if (g.active_len > 0) {
        g.pending = g.active;
        g.pending_len = g.active_len;
        g.active_len = 0;
        pthread_cond_signal(&g.data_cond);
        while (g.pending != NULL) {
            pthread_cond_wait(&g.space_cond, &g.io_mu);
        }
    }
    g.writer_stop = true;
    pthread_cond_signal(&g.data_cond);
    pthread_mutex_unlock(&g.io_mu);
}

/* ------------------------------------------------------------------ */
/* /proc parsing                                                       */
/* ------------------------------------------------------------------ */

static char cpu_read_buf[CPU_READ_CAP];
/* Per-CPU (run, wait) snapshot, double-buffered. Generating the schedstat
 * text costs the kernel O(ncpu) — ~2 ms on a 192-core host — far too slow
 * for the 1 kHz fast lane. The slow thread refreshes the back buffer and
 * flips; the fast lane memcpy-stamps the current snapshot (machine-wide
 * core utilization is trend data; ~21 ms staleness is fine and the record
 * timestamps stay exact). */
static uint64_t cpu_snap[2][MAX_CPUS * 2];
static _Atomic int cpu_snap_idx = 0;

/* Parse /proc/schedstat cpu lines into the back buffer, then publish it.
 * Keeps previous values for missing CPUs. Counters are taken from the line
 * end (last three fields are rq_cpu_time, rq_sched_info.run_delay, pcount)
 * which is stable across schedstat versions 15..17. Returns highest cpu
 * index + 1 seen ever. Called from the slow thread (and once at init). */
static int read_cpu_schedstat(void) {
    static int max_ncpu = 0;
    ssize_t r = seq_read_full(g.cpu_fd, cpu_read_buf, sizeof(cpu_read_buf));
    if (r <= 0) {
        return max_ncpu;
    }
    int front = atomic_load_explicit(&cpu_snap_idx, memory_order_relaxed);
    int back = 1 - front;
    memcpy(cpu_snap[back], cpu_snap[front], sizeof(cpu_snap[0]));
    char *line = cpu_read_buf;
    while (line && *line) {
        char *nl = strchr(line, '\n');
        size_t len = nl ? (size_t)(nl - line) : strlen(line);
        if (len > 4 && memcmp(line, "cpu", 3) == 0 && isdigit((unsigned char)line[3])) {
            int cpu = atoi(line + 3);
            if (cpu >= 0 && cpu < MAX_CPUS) {
                uint64_t vals[16];
                /* skip the "cpuN" label so N is not parsed as a value */
                const char *fields = line + 3;
                while (*fields && isdigit((unsigned char)*fields)) {
                    fields++;
                }
                int n = parse_u64s(fields, len - (size_t)(fields - line), vals, 16);
                if (n >= 8) {
                    cpu_snap[back][cpu * 2] = vals[n - 3];
                    cpu_snap[back][cpu * 2 + 1] = vals[n - 2];
                    if (cpu + 1 > max_ncpu) {
                        max_ncpu = cpu + 1;
                    }
                }
            }
        }
        line = nl ? nl + 1 : NULL;
    }
    atomic_store_explicit(&cpu_snap_idx, back, memory_order_release);
    return max_ncpu;
}

/* Read one task schedstat: exec_ns run_delay_ns pcount. */
static bool read_task_sched(task_t *t, uint64_t *exec, uint64_t *delay, uint64_t *nsw) {
    char buf[128];
    ssize_t r = pread_all(t->fd, buf, sizeof(buf));
    if (r <= 0) {
        return false;
    }
    uint64_t vals[3];
    if (parse_u64s(buf, (size_t)r, vals, 3) != 3) {
        return false;
    }
    *exec = vals[0];
    *delay = vals[1];
    *nsw = vals[2];
    return true;
}

static bool read_comm(uint32_t tgid, uint32_t tid, char out[COMM_LEN]) {
    char path[512], buf[64];
    snprintf(path, sizeof(path), "%s/%u/task/%u/comm", g.proc_root, tgid, tid);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    ssize_t r = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (r <= 0) {
        return false;
    }
    buf[r] = '\0';
    char *nl = strchr(buf, '\n');
    if (nl) {
        *nl = '\0';
    }
    memset(out, 0, COMM_LEN);
    memcpy(out, buf, strnlen(buf, COMM_LEN - 1));
    return true;
}

/* ------------------------------------------------------------------ */
/* Task table maintenance (slow lane)                                  */
/* ------------------------------------------------------------------ */

static task_t *find_task(uint32_t tid) {
    for (int i = 0; i < g.ntasks; i++) {
        if (g.tasks[i].tid == tid && g.tasks[i].live) {
            return &g.tasks[i];
        }
    }
    return NULL;
}

/* Fill a task_t (fd opened, comm read) without touching g.tasks. Only the
 * slow lane / startup calls this, so g.next_slot needs no lock. */
static bool prepare_task(target_t *tgt, uint32_t tid, task_t *out) {
    if (g.ntasks >= MAX_TASKS || g.next_slot == UINT16_MAX) {
        g.tasks_overflow++;
        return false;
    }
    char path[512];
    snprintf(path, sizeof(path), "%s/%u/task/%u/schedstat", g.proc_root, tgt->tgid, tid);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    out->slot = g.next_slot++;
    out->tgid = tgt->tgid;
    out->tid = tid;
    out->fd = fd;
    out->live = true;
    if (tgt->kind_base == 2) {
        out->kind = 2;
    } else {
        out->kind = (tid == tgt->tgid) ? 0 : 1;
    }
    if (!read_comm(tgt->tgid, tid, out->comm)) {
        strncpy(out->comm, "?", COMM_LEN - 1);
    }
    return true;
}

/* Rescan /proc/<tgid>/task for every live target. Returns true if the
 * task table changed (member added/removed or comm changed).
 *
 * Locking contract: the slow lane (and startup) is the ONLY mutator of
 * g.tasks; the fast lane reads the array (including task fds) under
 * task_mu for its whole sample. Discovery work — readdir, comm reads,
 * fd opens, liveness probes — therefore runs WITHOUT the lock, and only
 * the brief array mutations (append, comm copy, mark-dead + close) take
 * task_mu. Closing an fd under task_mu is what makes fd reuse safe: the
 * fast lane can never be mid-pread on it while we hold the lock. */
static bool rescan_tasks(void) {
    bool changed = false;
    task_t fresh[MAX_TASKS];
    int nfresh = 0;

    for (int ti = 0; ti < g.ntargets; ti++) {
        target_t *tgt = &g.targets[ti];
        if (!tgt->live) {
            continue;
        }
        char path[512];
        snprintf(path, sizeof(path), "%s/%u/task", g.proc_root, tgt->tgid);
        DIR *dir = opendir(path);
        if (dir == NULL) {
            tgt->live = false;
            pthread_mutex_lock(&g.task_mu);
            for (int i = 0; i < g.ntasks; i++) {
                if (g.tasks[i].live && g.tasks[i].tgid == tgt->tgid) {
                    close(g.tasks[i].fd);
                    g.tasks[i].live = false;
                    changed = true;
                }
            }
            pthread_mutex_unlock(&g.task_mu);
            continue;
        }
        struct dirent *ent;
        while ((ent = readdir(dir)) != NULL) {
            if (!isdigit((unsigned char)ent->d_name[0])) {
                continue;
            }
            uint32_t tid = (uint32_t)strtoul(ent->d_name, NULL, 10);
            task_t *t = find_task(tid); /* read-only; we are the sole mutator */
            if (t == NULL) {
                if (nfresh < MAX_TASKS && prepare_task(tgt, tid, &fresh[nfresh])) {
                    nfresh++;
                }
            } else {
                char comm[COMM_LEN];
                if (read_comm(t->tgid, tid, comm) && memcmp(comm, t->comm, COMM_LEN) != 0) {
                    pthread_mutex_lock(&g.task_mu);
                    memcpy(t->comm, comm, COMM_LEN);
                    pthread_mutex_unlock(&g.task_mu);
                    changed = true;
                }
            }
        }
        closedir(dir);
    }

    /* probe liveness without the lock (pread on our own fds is safe) */
    int dead[MAX_TASKS];
    int ndead = 0;
    for (int i = 0; i < g.ntasks; i++) {
        task_t *t = &g.tasks[i];
        if (!t->live) {
            continue;
        }
        uint64_t a, b, c;
        if (!read_task_sched(t, &a, &b, &c)) {
            dead[ndead++] = i;
        }
    }

    if (nfresh > 0 || ndead > 0) {
        pthread_mutex_lock(&g.task_mu);
        for (int i = 0; i < ndead; i++) {
            task_t *t = &g.tasks[dead[i]];
            if (t->live) {
                close(t->fd);
                t->live = false;
            }
        }
        for (int i = 0; i < nfresh && g.ntasks < MAX_TASKS; i++) {
            g.tasks[g.ntasks++] = fresh[i];
        }
        pthread_mutex_unlock(&g.task_mu);
        changed = true;
    }
    return changed;
}

static void emit_tasktable(uint64_t t_ns) {
    static uint8_t rec[REC_CAP];
    wbuf_t w = {rec, 0, sizeof(rec)};
    w8(&w, TYPE_TASKTABLE);
    w64(&w, t_ns);
    size_t n_off = w.n;
    w16(&w, 0);
    uint16_t n = 0;
    for (int i = 0; i < g.ntasks; i++) {
        task_t *t = &g.tasks[i];
        if (!t->live) {
            continue;
        }
        w16(&w, t->slot);
        w32(&w, t->tgid);
        w32(&w, t->tid);
        w8(&w, t->kind);
        for (int c = 0; c < COMM_LEN; c++) {
            w8(&w, (uint8_t)t->comm[c]);
        }
        n++;
    }
    patch16(&w, n_off, n);
    submit_record(rec, w.n);
}

/* ------------------------------------------------------------------ */
/* Fast lane                                                           */
/* ------------------------------------------------------------------ */

static void take_fast_sample(bool with_cpu, bool with_tasks) {
    static uint8_t rec[REC_CAP];
    uint64_t t0 = now_ns();
    wbuf_t w = {rec, 0, sizeof(rec)};
    uint8_t flags = 0;
    if (with_cpu && g.cpu_fd >= 0) {
        flags |= FAST_FLAG_CPU;
    }
    if (with_tasks) {
        flags |= FAST_FLAG_TASKS;
    }
    w8(&w, TYPE_FAST);
    w8(&w, flags);
    w64(&w, t0);
    size_t dur_off = w.n;
    w32(&w, 0);
    if (flags & FAST_FLAG_CPU) {
        const uint64_t *snap =
            cpu_snap[atomic_load_explicit(&cpu_snap_idx, memory_order_acquire)];
        for (int c = 0; c < g.ncpu; c++) {
            w64(&w, snap[c * 2]);
            w64(&w, snap[c * 2 + 1]);
        }
    }
    uint32_t gr3d = ABSENT_U32;
    if (g.gr3d_fd >= 0) {
        uint64_t v;
        if (read_file_u64(g.gr3d_fd, &v)) {
            gr3d = (uint32_t)v;
        }
    }
    w32(&w, gr3d);
    if (flags & FAST_FLAG_TASKS) {
        size_t ntask_off = w.n;
        w16(&w, 0);
        uint16_t n = 0;
        pthread_mutex_lock(&g.task_mu);
        for (int i = 0; i < g.ntasks; i++) {
            task_t *t = &g.tasks[i];
            if (!t->live) {
                continue;
            }
            uint64_t exec, delay, nsw;
            if (!read_task_sched(t, &exec, &delay, &nsw)) {
                continue; /* reaped at next slow rescan */
            }
            w16(&w, t->slot);
            w64(&w, exec);
            w64(&w, delay);
            w32(&w, (uint32_t)nsw);
            n++;
        }
        pthread_mutex_unlock(&g.task_mu);
        patch16(&w, ntask_off, n);
    }
    uint64_t t1 = now_ns();
    patch32(&w, dur_off, (uint32_t)((t1 - t0) / 1000ull));
    submit_record(rec, w.n);
    g.fast_hist[hist_bucket((t1 - t0) / 1000ull)]++;
    g.fast_taken++;
}

static void *fast_main(void *arg) {
    (void)arg;
    if (g.rt) {
        struct sched_param sp = {.sched_priority = 1};
        int err = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
        if (err != 0) {
            fprintf(stderr, "hf_sampler: SCHED_FIFO unavailable (%s); staying SCHED_OTHER\n",
                    strerror(err));
        }
    }
    take_fast_sample(true, true);
    uint64_t period = (uint64_t)(1e9 / g.fast_hz);
    int tfd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC);
    if (tfd < 0) {
        die("timerfd_create: %s", strerror(errno));
    }
    uint64_t start = now_ns() + period;
    struct itimerspec its = {
        .it_value = {.tv_sec = (time_t)(start / 1000000000ull),
                     .tv_nsec = (long)(start % 1000000000ull)},
        .it_interval = {.tv_sec = (time_t)(period / 1000000000ull),
                        .tv_nsec = (long)(period % 1000000000ull)},
    };
    if (timerfd_settime(tfd, TFD_TIMER_ABSTIME, &its, NULL) != 0) {
        die("timerfd_settime: %s", strerror(errno));
    }
    uint64_t tick = 0;
    while (!g_stop) {
        uint64_t expirations = 0;
        ssize_t r = read(tfd, &expirations, sizeof(expirations));
        if (g_stop) {
            break;
        }
        if (r != (ssize_t)sizeof(expirations)) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (expirations > 1) {
            g.fast_skipped += expirations - 1;
        }
        tick += expirations;
        bool with_cpu = (g.cpu_every <= 1) || (tick % (uint64_t)g.cpu_every == 0);
        bool with_tasks = (g.thread_every <= 1) || (tick % (uint64_t)g.thread_every == 0);
        take_fast_sample(with_cpu, with_tasks);
        if (g.end_ns && now_ns() >= g.end_ns) {
            g_stop = 1;
            g.stop_reason = "duration";
        }
    }
    close(tfd);
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Slow lane                                                           */
/* ------------------------------------------------------------------ */

static void take_slow_sample(void) {
    static uint8_t rec[REC_CAP];
    uint64_t t0 = now_ns();
    wbuf_t w = {rec, 0, sizeof(rec)};
    w8(&w, TYPE_SLOW);
    w64(&w, t0);
    size_t dur_off = w.n;
    w32(&w, 0);
    for (int i = 0; i < g.nrails; i++) {
        rail_t *r = &g.rails[i];
        if (r->kind == 0) {
            uint64_t mv = 0, ma = 0;
            uint32_t out_mv = ABSENT_U32, out_ma = ABSENT_U32;
            if (read_file_u64(r->fd_a, &mv)) {
                out_mv = (uint32_t)mv;
            }
            if (read_file_u64(r->fd_b, &ma)) {
                out_ma = (uint32_t)ma;
            }
            w32(&w, out_mv);
            w32(&w, out_ma);
        } else {
            uint64_t uw = ABSENT_U64;
            if (!read_file_u64(r->fd_a, &uw)) {
                uw = ABSENT_U64;
            }
            w64(&w, uw);
        }
    }
    for (int i = 0; i < g.ntargets; i++) {
        uint64_t rss = 0;
        target_t *t = &g.targets[i];
        if (t->live && t->statm_fd >= 0) {
            char buf[192];
            ssize_t r = pread_all(t->statm_fd, buf, sizeof(buf));
            uint64_t vals[2];
            if (r > 0 && parse_u64s(buf, (size_t)r, vals, 2) == 2) {
                rss = vals[1] * (uint64_t)g.page_size;
            }
        }
        w64(&w, rss);
    }
    for (int i = 0; i < g.ncpufreq; i++) {
        uint64_t khz = 0;
        uint32_t out = 0;
        if (read_file_u64(g.cpufreqs[i].fd, &khz)) {
            out = (uint32_t)khz;
        }
        w32(&w, out);
    }
    for (int i = 0; i < g.nthermal; i++) {
        int64_t mc = 0;
        int32_t out = ABSENT_I32;
        if (read_file_i64(g.thermals[i].fd, &mc)) {
            out = (int32_t)mc;
        }
        w32(&w, (uint32_t)out);
    }
    if (g.devfreq_fd >= 0) {
        uint64_t hz = 0;
        read_file_u64(g.devfreq_fd, &hz);
        w64(&w, hz);
    }
    uint64_t t1 = now_ns();
    patch32(&w, dur_off, (uint32_t)((t1 - t0) / 1000ull));
    submit_record(rec, w.n);
    g.slow_hist[hist_bucket((t1 - t0) / 1000ull)]++;
    g.slow_taken++;
}

static void *slow_main(void *arg) {
    (void)arg;
    /* pick up threads spawned after startup (our own lanes included) */
    if (rescan_tasks()) {
        emit_tasktable(now_ns());
    }
    take_slow_sample();
    uint64_t period = (uint64_t)(1e9 / g.slow_hz);
    int tfd = timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC);
    if (tfd < 0) {
        die("timerfd_create: %s", strerror(errno));
    }
    uint64_t start = now_ns() + period;
    struct itimerspec its = {
        .it_value = {.tv_sec = (time_t)(start / 1000000000ull),
                     .tv_nsec = (long)(start % 1000000000ull)},
        .it_interval = {.tv_sec = (time_t)(period / 1000000000ull),
                        .tv_nsec = (long)(period % 1000000000ull)},
    };
    if (timerfd_settime(tfd, TFD_TIMER_ABSTIME, &its, NULL) != 0) {
        die("timerfd_settime: %s", strerror(errno));
    }
    while (!g_stop) {
        uint64_t expirations = 0;
        ssize_t r = read(tfd, &expirations, sizeof(expirations));
        if (g_stop) {
            break;
        }
        if (r != (ssize_t)sizeof(expirations)) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (expirations > 1) {
            g.slow_skipped += expirations - 1;
        }
        take_slow_sample();
        if (g.cpu_fd >= 0) {
            static int cpu_tick = 0;
            if (++cpu_tick >= g.cpu_read_every_slow) {
                cpu_tick = 0;
                read_cpu_schedstat();
            }
        }
        if (rescan_tasks()) {
            emit_tasktable(now_ns());
        }
        flush_active();
        if (g.end_ns && now_ns() >= g.end_ns) {
            g_stop = 1;
            g.stop_reason = "duration";
        }
    }
    close(tfd);
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Setup                                                               */
/* ------------------------------------------------------------------ */

static int open_optional(const char *path) {
    if (path[0] == '\0') {
        return -1;
    }
    return open(path, O_RDONLY | O_CLOEXEC);
}

/* Copy a spec segment (up to ':' or end). Returns pointer past separator. */
static const char *split_field(const char *spec, char *out, size_t cap) {
    size_t i = 0;
    while (spec[i] != '\0' && spec[i] != ':') {
        if (i + 1 < cap) {
            out[i] = spec[i];
        }
        i++;
    }
    if (i + 1 < cap) {
        out[i] = '\0';
    } else {
        out[cap - 1] = '\0';
    }
    return spec[i] == ':' ? spec + i + 1 : spec + i;
}

static void add_rail(const char *spec) {
    if (g.nrails >= MAX_RAILS) {
        die("too many rails (max %d)", MAX_RAILS);
    }
    rail_t *r = &g.rails[g.nrails];
    memset(r, 0, sizeof(*r));
    char kind[8] = {0};
    const char *p = split_field(spec, r->name, sizeof(r->name));
    p = split_field(p, kind, sizeof(kind));
    p = split_field(p, r->path_a, sizeof(r->path_a));
    if (strcmp(kind, "vi") == 0) {
        r->kind = 0;
        split_field(p, r->path_b, sizeof(r->path_b));
        if (r->path_b[0] == '\0') {
            die("rail %s: kind vi needs two paths", r->name);
        }
    } else if (strcmp(kind, "uw") == 0) {
        r->kind = 1;
    } else {
        die("rail %s: unknown kind %s", r->name, kind);
    }
    r->fd_a = open(r->path_a, O_RDONLY | O_CLOEXEC);
    r->fd_b = r->kind == 0 ? open(r->path_b, O_RDONLY | O_CLOEXEC) : -1;
    if (r->fd_a < 0 || (r->kind == 0 && r->fd_b < 0)) {
        die("rail %s: cannot open %s", r->name, r->fd_a < 0 ? r->path_a : r->path_b);
    }
    g.nrails++;
}

static void add_thermal(const char *spec) {
    if (g.nthermal >= MAX_THERMAL) {
        die("too many thermal zones (max %d)", MAX_THERMAL);
    }
    thermal_t *t = &g.thermals[g.nthermal];
    memset(t, 0, sizeof(*t));
    const char *p = split_field(spec, t->name, sizeof(t->name));
    split_field(p, t->path, sizeof(t->path));
    if (t->path[0] == '\0') {
        die("thermal spec needs name:path");
    }
    t->fd = open(t->path, O_RDONLY | O_CLOEXEC);
    if (t->fd < 0) {
        die("thermal %s: cannot open %s", t->name, t->path);
    }
    g.nthermal++;
}

static void add_cpufreq(const char *spec) {
    if (g.ncpufreq >= MAX_CPUFREQ) {
        die("too many cpufreq entries (max %d)", MAX_CPUFREQ);
    }
    cpufreq_t *c = &g.cpufreqs[g.ncpufreq];
    memset(c, 0, sizeof(*c));
    char id[16] = {0};
    const char *p = split_field(spec, id, sizeof(id));
    split_field(p, c->path, sizeof(c->path));
    if (c->path[0] == '\0') {
        die("cpufreq spec needs cpuid:path");
    }
    c->cpu_id = atoi(id);
    c->fd = open(c->path, O_RDONLY | O_CLOEXEC);
    if (c->fd < 0) {
        die("cpufreq cpu%d: cannot open %s", c->cpu_id, c->path);
    }
    g.ncpufreq++;
}

static void add_target(uint32_t tgid, uint8_t kind_base) {
    if (g.ntargets >= MAX_TARGETS) {
        die("too many target pids (max %d)", MAX_TARGETS);
    }
    target_t *t = &g.targets[g.ntargets];
    memset(t, 0, sizeof(*t));
    t->tgid = tgid;
    t->kind_base = kind_base;
    t->live = true;
    char path[512];
    snprintf(path, sizeof(path), "%s/%u/statm", g.proc_root, tgid);
    t->statm_fd = open(path, O_RDONLY | O_CLOEXEC);
    snprintf(path, sizeof(path), "%s/%u/task", g.proc_root, tgid);
    struct stat st;
    if (stat(path, &st) != 0) {
        die("target pid %u: no %s (process gone?)", tgid, path);
    }
    g.ntargets++;
}

static void json_escape_check(const char *s) {
    for (const char *p = s; *p; p++) {
        if (*p == '"' || *p == '\\' || (unsigned char)*p < 0x20) {
            die("value not representable in header JSON: %s", s);
        }
    }
}

static void write_header(void) {
    FILE *f = g.out;
    fprintf(f, "{\"magic\":\"EPHF\",\"version\":%d", TRACE_VERSION);
    fprintf(f, ",\"t0_ns\":%" PRIu64, g.t0_ns);
    fprintf(f, ",\"pid\":%d", (int)getpid());
    fprintf(f, ",\"ncpu\":%d", g.ncpu);
    fprintf(f, ",\"page_size\":%ld", g.page_size);
    fprintf(f, ",\"fast_hz\":%g,\"slow_hz\":%g", g.fast_hz, g.slow_hz);
    fprintf(f, ",\"thread_every\":%ld,\"cpu_every\":%ld", g.thread_every, g.cpu_every);
    fprintf(f, ",\"schedstat_version\":%ld", g.schedstat_version);
    fprintf(f, ",\"cpu_read_cost_us\":%" PRIu64, g.cpu_read_cost_ns / 1000);
    fprintf(f, ",\"cpu_read_every_slow\":%d", g.cpu_read_every_slow);
    fprintf(f, ",\"schedstat_cpu\":%s", g.cpu_fd >= 0 ? "true" : "false");
    fprintf(f, ",\"gr3d\":%s", g.gr3d_fd >= 0 ? "true" : "false");
    fprintf(f, ",\"devfreq\":%s", g.devfreq_fd >= 0 ? "true" : "false");
    fprintf(f, ",\"targets\":[");
    for (int i = 0; i < g.ntargets; i++) {
        fprintf(f, "%s{\"tgid\":%u,\"kind\":%u}", i ? "," : "", g.targets[i].tgid,
                g.targets[i].kind_base);
    }
    fprintf(f, "],\"rails\":[");
    for (int i = 0; i < g.nrails; i++) {
        json_escape_check(g.rails[i].name);
        fprintf(f, "%s{\"name\":\"%s\",\"kind\":\"%s\"}", i ? "," : "", g.rails[i].name,
                g.rails[i].kind == 0 ? "vi" : "uw");
    }
    fprintf(f, "],\"cpufreq_cpus\":[");
    for (int i = 0; i < g.ncpufreq; i++) {
        fprintf(f, "%s%d", i ? "," : "", g.cpufreqs[i].cpu_id);
    }
    fprintf(f, "],\"thermal\":[");
    for (int i = 0; i < g.nthermal; i++) {
        json_escape_check(g.thermals[i].name);
        fprintf(f, "%s\"%s\"", i ? "," : "", g.thermals[i].name);
    }
    fprintf(f, "]");
    if (g.tag != NULL) {
        json_escape_check(g.tag);
        fprintf(f, ",\"tag\":\"%s\"", g.tag);
    }
    fprintf(f, "}\n");
    fflush(f);
}

static void print_hist(FILE *f, const char *name, const uint64_t *hist) {
    fprintf(f, "\"%s\":[", name);
    for (int i = 0; i < 32; i++) {
        fprintf(f, "%s%" PRIu64, i ? "," : "", hist[i]);
    }
    fprintf(f, "]");
}

static void print_stats(void) {
    FILE *f = stdout;
    fprintf(f, "{\"fast_taken\":%" PRIu64 ",\"fast_skipped\":%" PRIu64, g.fast_taken,
            g.fast_skipped);
    fprintf(f, ",\"slow_taken\":%" PRIu64 ",\"slow_skipped\":%" PRIu64, g.slow_taken,
            g.slow_skipped);
    fprintf(f, ",\"dropped_records\":%" PRIu64, g.dropped_records);
    fprintf(f, ",\"tasks_overflow\":%" PRIu64, g.tasks_overflow);
    fprintf(f, ",\"bytes_written\":%" PRIu64, g.bytes_written);
    fprintf(f, ",\"task_slots_used\":%u", (unsigned)g.next_slot);
    fprintf(f, ",\"stop_reason\":\"%s\",", g.stop_reason);
    print_hist(f, "fast_dur_us_hist", g.fast_hist);
    fputc(',', f);
    print_hist(f, "slow_dur_us_hist", g.slow_hist);
    fprintf(f, "}\n");
    fflush(f);
}

static void usage(void) {
    fputs(
        "usage: hf_sampler --out PATH --pid TGID [--pid TGID ...] [options]\n"
        "  --fast-hz F        fast lane rate (default 1000)\n"
        "  --slow-hz F        slow lane rate (default 47)\n"
        "  --thread-every N   include task block every Nth fast tick (default 1)\n"
        "  --cpu-every N      include cpu block every Nth fast tick (default 1)\n"
        "  --duration S       stop after S seconds (default: until signal)\n"
        "  --max-mb N         stop after N MiB written (default 512)\n"
        "  --cpu N            pin the whole sampler to cpu N\n"
        "  --rt               SCHED_FIFO for the fast lane (best effort)\n"
        "  --no-self          do not track the sampler's own threads\n"
        "  --proc-root PATH   default /proc (tests)\n"
        "  --gr3d PATH        GR3D load file\n"
        "  --devfreq PATH     GPU devfreq cur_freq file\n"
        "  --rail NAME:vi:MVPATH:MAPATH | NAME:uw:UWPATH   (repeat)\n"
        "  --cpufreq ID:PATH  scaling_cur_freq file for cpu ID (repeat)\n"
        "  --thermal NAME:PATH thermal zone temp file (repeat)\n"
        "  --tag STR          free-form label echoed into the header\n",
        stderr);
    exit(2);
}

int main(int argc, char **argv) {
    g.proc_root = "/proc";
    g.fast_hz = 1000.0;
    g.slow_hz = 47.0;
    g.thread_every = 1;
    g.cpu_every = 1;
    g.max_mb = 512;
    g.affinity_cpu = -1;
    g.stop_reason = "signal";
    g.page_size = sysconf(_SC_PAGESIZE);
    g.gr3d_fd = g.devfreq_fd = g.cpu_fd = -1;
    pthread_mutex_init(&g.io_mu, NULL);
    pthread_mutex_init(&g.task_mu, NULL);
    pthread_cond_init(&g.data_cond, NULL);
    pthread_cond_init(&g.space_cond, NULL);
    g.active = g.buf_a;

    enum {
        OPT_OUT = 1000, OPT_FAST, OPT_SLOW, OPT_TEVERY, OPT_CEVERY, OPT_PID,
        OPT_DURATION, OPT_MAXMB, OPT_CPU, OPT_RT, OPT_NOSELF, OPT_PROCROOT,
        OPT_GR3D, OPT_DEVFREQ, OPT_RAIL, OPT_CPUFREQ, OPT_THERMAL, OPT_TAG,
    };
    static const struct option opts[] = {
        {"out", required_argument, NULL, OPT_OUT},
        {"fast-hz", required_argument, NULL, OPT_FAST},
        {"slow-hz", required_argument, NULL, OPT_SLOW},
        {"thread-every", required_argument, NULL, OPT_TEVERY},
        {"cpu-every", required_argument, NULL, OPT_CEVERY},
        {"pid", required_argument, NULL, OPT_PID},
        {"duration", required_argument, NULL, OPT_DURATION},
        {"max-mb", required_argument, NULL, OPT_MAXMB},
        {"cpu", required_argument, NULL, OPT_CPU},
        {"rt", no_argument, NULL, OPT_RT},
        {"no-self", no_argument, NULL, OPT_NOSELF},
        {"proc-root", required_argument, NULL, OPT_PROCROOT},
        {"gr3d", required_argument, NULL, OPT_GR3D},
        {"devfreq", required_argument, NULL, OPT_DEVFREQ},
        {"rail", required_argument, NULL, OPT_RAIL},
        {"cpufreq", required_argument, NULL, OPT_CPUFREQ},
        {"thermal", required_argument, NULL, OPT_THERMAL},
        {"tag", required_argument, NULL, OPT_TAG},
        {NULL, 0, NULL, 0},
    };
    uint32_t pids[MAX_TARGETS];
    int npids = 0;
    int c;
    while ((c = getopt_long(argc, argv, "", opts, NULL)) != -1) {
        switch (c) {
        case OPT_OUT: g.out_path = optarg; break;
        case OPT_FAST: g.fast_hz = atof(optarg); break;
        case OPT_SLOW: g.slow_hz = atof(optarg); break;
        case OPT_TEVERY: g.thread_every = atol(optarg); break;
        case OPT_CEVERY: g.cpu_every = atol(optarg); break;
        case OPT_PID:
            if (npids >= MAX_TARGETS) {
                die("too many --pid");
            }
            pids[npids++] = (uint32_t)strtoul(optarg, NULL, 10);
            break;
        case OPT_DURATION: g.duration_s = atof(optarg); break;
        case OPT_MAXMB: g.max_mb = atol(optarg); break;
        case OPT_CPU: g.affinity_cpu = atol(optarg); break;
        case OPT_RT: g.rt = true; break;
        case OPT_NOSELF: g.no_self = true; break;
        case OPT_PROCROOT: g.proc_root = optarg; break;
        case OPT_GR3D:
            snprintf(g.gr3d_path, sizeof(g.gr3d_path), "%s", optarg);
            break;
        case OPT_DEVFREQ:
            snprintf(g.devfreq_path, sizeof(g.devfreq_path), "%s", optarg);
            break;
        case OPT_RAIL: add_rail(optarg); break;
        case OPT_CPUFREQ: add_cpufreq(optarg); break;
        case OPT_THERMAL: add_thermal(optarg); break;
        case OPT_TAG: g.tag = optarg; break;
        default: usage();
        }
    }
    if (g.out_path == NULL || npids == 0) {
        usage();
    }
    if (g.fast_hz <= 0 || g.fast_hz > 10000 || g.slow_hz <= 0 || g.slow_hz > 1000) {
        die("rates out of range (fast 0<hz<=10000, slow 0<hz<=1000)");
    }
    if (g.thread_every < 1 || g.cpu_every < 1) {
        die("--thread-every/--cpu-every must be >= 1");
    }
    g.max_bytes = (uint64_t)g.max_mb << 20;

    if (g.affinity_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET((int)g.affinity_cpu, &set);
        if (sched_setaffinity(0, sizeof(set), &set) != 0) {
            fprintf(stderr, "hf_sampler: cannot pin to cpu %ld: %s\n", g.affinity_cpu,
                    strerror(errno));
        }
    }

    /* probe /proc/schedstat */
    {
        char path[512];
        snprintf(path, sizeof(path), "%s/schedstat", g.proc_root);
        g.cpu_fd = open(path, O_RDONLY | O_CLOEXEC);
        if (g.cpu_fd >= 0) {
            ssize_t r = pread_all(g.cpu_fd, cpu_read_buf, sizeof(cpu_read_buf));
            long version = -1;
            if (r > 0 && strncmp(cpu_read_buf, "version ", 8) == 0) {
                version = atol(cpu_read_buf + 8);
            }
            g.schedstat_version = version;
            uint64_t probe_t0 = now_ns();
            g.ncpu = read_cpu_schedstat();
            g.cpu_read_cost_ns = now_ns() - probe_t0;
            if (g.ncpu == 0) {
                close(g.cpu_fd);
                g.cpu_fd = -1;
            } else {
                /* Throttle the slow-thread snapshot refresh so it stays
                 * under ~5% of one core (a 192-core host's schedstat text
                 * costs ~2 ms to generate; an 8-core Jetson's ~0.1 ms). */
                double per_sec = g.cpu_read_cost_ns * g.slow_hz / 0.05;
                g.cpu_read_every_slow = (int)(per_sec / 1e9) + 1;
            }
        }
    }

    g.gr3d_fd = open_optional(g.gr3d_path);
    if (g.gr3d_path[0] != '\0' && g.gr3d_fd < 0) {
        die("cannot open gr3d path %s", g.gr3d_path);
    }
    g.devfreq_fd = open_optional(g.devfreq_path);
    if (g.devfreq_path[0] != '\0' && g.devfreq_fd < 0) {
        die("cannot open devfreq path %s", g.devfreq_path);
    }

    /* Self first: when a huge workload exhausts task slots, the sampler's
     * own overhead accounting must be the last thing to get starved. */
    if (!g.no_self) {
        add_target((uint32_t)getpid(), 2);
    }
    for (int i = 0; i < npids; i++) {
        add_target(pids[i], 0);
    }
    if (rescan_tasks()) {
        /* initial population; table emitted below */
    }
    if (g.ntasks == 0) {
        die("no live tasks with readable per-task schedstat under the --pid "
            "targets (dead process, or kernel without CONFIG_SCHED_INFO?)");
    }

    g.out = fopen(g.out_path, "wb");
    if (g.out == NULL) {
        die("cannot open output %s: %s", g.out_path, strerror(errno));
    }

    struct sigaction sa = {.sa_handler = on_signal};
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* no SA_RESTART: blocking reads must wake */
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);
    prctl(PR_SET_PDEATHSIG, SIGTERM);

    g.t0_ns = now_ns();
    if (g.duration_s > 0) {
        g.end_ns = g.t0_ns + (uint64_t)(g.duration_s * 1e9);
    }
    write_header();
    emit_tasktable(g.t0_ns);

    pthread_t writer_thread, fast_thread, slow_thread;
    if (pthread_create(&writer_thread, NULL, writer_main, NULL) != 0) {
        die("cannot start writer thread");
    }
    if (pthread_create(&slow_thread, NULL, slow_main, NULL) != 0) {
        die("cannot start slow thread");
    }
    if (pthread_create(&fast_thread, NULL, fast_main, NULL) != 0) {
        die("cannot start fast thread");
    }

    pthread_join(fast_thread, NULL);
    pthread_join(slow_thread, NULL);
    drain_and_stop_writer();
    pthread_join(writer_thread, NULL);
    fflush(g.out);
    fclose(g.out);
    print_stats();
    return 0;
}
