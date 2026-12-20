#include <stdint.h>
#include <stdlib.h>
#include <math.h>

#define SCORE_LOST_PENALTY      200000.0f
#define SCORE_EMPTY_WEIGHT      270.0f
#define SCORE_MERGES_WEIGHT     700.0f
#define SCORE_MONOTONICITY_POWER 4.0f
#define SCORE_MONOTONICITY_WEIGHT 47.0f
#define SCORE_SUM_POWER         3.5f
#define SCORE_SUM_WEIGHT        11.0f

#define CPROB_THRESH 0.002f
#define TT_SIZE 65536
#define TT_MASK (TT_SIZE - 1)

static uint16_t row_left[65536];
static uint16_t row_right[65536];
static float    row_heur[65536];
static int      tables_ready = 0;

/* Transposition table: key = board (64-bit), value = score (float) */
static uint64_t tt_key[TT_SIZE];
static float    tt_val[TT_SIZE];
static uint8_t  tt_valid[TT_SIZE];

static inline int get_cell(uint64_t b, int i) {
    return (int)((b >> (i * 4)) & 0xFULL);
}

static inline uint64_t set_cell(uint64_t b, int i, int v) {
    uint64_t mask = 0xFULL << (i * 4);
    return (b & ~mask) | ((uint64_t)(v & 0xF) << (i * 4));
}

static uint16_t compute_row_left(uint16_t row) {
    int c[4];
    for (int i = 0; i < 4; i++) c[i] = (row >> (i * 4)) & 0xF;
    int out[4] = {0, 0, 0, 0};
    int pos = 0;
    int i = 0;
    while (i < 4) {
        if (c[i] == 0) { i++; continue; }
        if (i + 1 < 4 && c[i] == c[i + 1]) {
            out[pos++] = c[i] + 1;
            i += 2;
        } else {
            out[pos++] = c[i];
            i++;
        }
    }
    uint16_t r = 0;
    for (int k = 0; k < 4; k++) r |= (uint16_t)(out[k] << (k * 4));
    return r;
}

static uint16_t compute_row_right(uint16_t row) {
    int c[4];
    for (int i = 0; i < 4; i++) c[i] = (row >> (i * 4)) & 0xF;
    int out[4] = {0, 0, 0, 0};
    int pos = 3;
    int i = 3;
    while (i >= 0) {
        if (c[i] == 0) { i--; continue; }
        if (i - 1 >= 0 && c[i] == c[i - 1]) {
            out[pos--] = c[i] + 1;
            i -= 2;
        } else {
            out[pos--] = c[i];
            i--;
        }
    }
    uint16_t r = 0;
    for (int k = 0; k < 4; k++) r |= (uint16_t)(out[k] << (k * 4));
    return r;
}

static float compute_row_heur(uint16_t row) {
    int line[4];
    int sum = 0;
    int empty = 0;
    int merges = 0;
    int prev = 0;
    int counter = 0;
    for (int i = 0; i < 4; i++) {
        int v = (row >> (i * 4)) & 0xF;
        line[i] = v;
        sum += (int)powf((float)v, SCORE_SUM_POWER);
        if (v == 0) {
            empty++;
        } else {
            if (prev == v) {
                counter++;
            } else if (counter > 0) {
                merges += 1 + counter;
                counter = 0;
            }
            prev = v;
        }
    }
    if (counter > 0) merges += 1 + counter;

    float mono_left = 0.0f, mono_right = 0.0f;
    for (int i = 1; i < 4; i++) {
        if (line[i - 1] > line[i]) {
            mono_left += powf((float)line[i - 1], SCORE_MONOTONICITY_POWER) -
                         powf((float)line[i], SCORE_MONOTONICITY_POWER);
        } else {
            mono_right += powf((float)line[i], SCORE_MONOTONICITY_POWER) -
                          powf((float)line[i - 1], SCORE_MONOTONICITY_POWER);
        }
    }
    float mono = mono_left < mono_right ? mono_left : mono_right;

    return SCORE_LOST_PENALTY
         + SCORE_EMPTY_WEIGHT * (float)empty
         + SCORE_MERGES_WEIGHT * (float)merges
         - SCORE_MONOTONICITY_WEIGHT * mono
         - SCORE_SUM_WEIGHT * (float)sum;
}

static void init_tables(void) {
    if (tables_ready) return;
    for (int i = 0; i < 65536; i++) {
        row_left[i]  = compute_row_left((uint16_t)i);
        row_right[i] = compute_row_right((uint16_t)i);
        row_heur[i]  = compute_row_heur((uint16_t)i);
    }
    for (int i = 0; i < TT_SIZE; i++) {
        tt_valid[i] = 0;
        tt_key[i] = 0;
        tt_val[i] = 0.0f;
    }
    tables_ready = 1;
}

/* Extract row r (0..3) as 16-bit */
static inline uint16_t get_row(uint64_t b, int r) {
    return (uint16_t)((b >> (r * 16)) & 0xFFFFULL);
}

static inline uint64_t set_row(uint64_t b, int r, uint16_t v) {
    uint64_t mask = 0xFFFFULL << (r * 16);
    return (b & ~mask) | ((uint64_t)v << (r * 16));
}

/* Extract column c (0..3) as 16-bit (row 0 in low nibble) */
static inline uint16_t get_col(uint64_t b, int c) {
    uint16_t r = 0;
    for (int i = 0; i < 4; i++) {
        int v = (int)((b >> ((i * 4 + c) * 4)) & 0xFULL);
        r |= (uint16_t)(v << (i * 4));
    }
    return r;
}

static inline uint64_t set_col(uint64_t b, int c, uint16_t v) {
    for (int i = 0; i < 4; i++) {
        int val = (v >> (i * 4)) & 0xF;
        b = set_cell(b, i * 4 + c, val);
    }
    return b;
}

/* Move board in direction: 0=left, 1=down, 2=right, 3=up */
static uint64_t move_board(uint64_t b, int dir) {
    uint64_t out = 0;
    if (dir == 0) {
        for (int r = 0; r < 4; r++) {
            uint16_t row = get_row(b, r);
            out = set_row(out, r, row_left[row]);
        }
    } else if (dir == 2) {
        for (int r = 0; r < 4; r++) {
            uint16_t row = get_row(b, r);
            out = set_row(out, r, row_right[row]);
        }
    } else if (dir == 3) {
        /* up: slide each column toward row 0 */
        for (int c = 0; c < 4; c++) {
            uint16_t col = get_col(b, c);
            out = set_col(out, c, row_left[col]);
        }
    } else {
        /* down: slide each column toward row 3 */
        for (int c = 0; c < 4; c++) {
            uint16_t col = get_col(b, c);
            out = set_col(out, c, row_right[col]);
        }
    }
    return out;
}

static float score_board(uint64_t b) {
    float sum = 0.0f;
    for (int r = 0; r < 4; r++) {
        sum += row_heur[get_row(b, r)];
    }
    for (int c = 0; c < 4; c++) {
        sum += row_heur[get_col(b, c)];
    }
    return sum;
}

static int count_empty(uint64_t b) {
    int n = 0;
    for (int i = 0; i < 16; i++) {
        if (((b >> (i * 4)) & 0xFULL) == 0) n++;
    }
    return n;
}

static float expectimax(uint64_t b, int depth, float cprob);

static float max_node(uint64_t b, int depth, float cprob) {
    if (depth <= 0) return score_board(b);

    /* Transposition table lookup */
    uint64_t key = b ^ ((uint64_t)depth << 60);
    uint32_t idx = (uint32_t)((key * 2654435761ULL) >> 16) & TT_MASK;
    if (tt_valid[idx] && tt_key[idx] == key) {
        return tt_val[idx];
    }

    float best = -1e30f;
    int any = 0;
    for (int dir = 0; dir < 4; dir++) {
        uint64_t nb = move_board(b, dir);
        if (nb == b) continue;
        any = 1;
        float v = expectimax(nb, depth - 1, cprob);
        if (v > best) best = v;
    }
    if (!any) {
        best = score_board(b) - 1e6f;
    }

    tt_key[idx] = key;
    tt_val[idx] = best;
    tt_valid[idx] = 1;
    return best;
}

static float expectimax(uint64_t b, int depth, float cprob) {
    if (depth <= 0 || cprob < CPROB_THRESH) {
        return score_board(b);
    }

    int ne = count_empty(b);
    if (ne == 0) {
        return max_node(b, depth, cprob);
    }

    float np = cprob / (float)ne;
    float total = 0.0f;

    for (int i = 0; i < 16; i++) {
        if (((b >> (i * 4)) & 0xFULL) != 0) continue;
        /* 90% chance of 2 (log2=1), 10% chance of 4 (log2=2) */
        uint64_t b2 = set_cell(b, i, 1);
        uint64_t b4 = set_cell(b, i, 2);
        total += 0.9f * max_node(b2, depth, np);
        total += 0.1f * max_node(b4, depth, np);
    }
    return total;
}

int choose_move_c(const int grid[16], int blocked_mask) {
    init_tables();

    uint64_t b = 0;
    for (int i = 0; i < 16; i++) {
        int v = grid[i];
        int lg = 0;
        if (v > 0) {
            /* log2(v) */
            int t = v;
            while (t > 1) { t >>= 1; lg++; }
        }
        b |= ((uint64_t)(lg & 0xF)) << (i * 4);
    }

    int empty = count_empty(b);
    int depth = (empty <= 4) ? 4 : 3;

    /* Evaluate each legal move */
    float best_val = -1e30f;
    int best_dir = -1;
    int any_legal = 0;

    for (int dir = 0; dir < 4; dir++) {
        uint64_t nb = move_board(b, dir);
        if (nb == b) continue;
        any_legal = 1;
        float v = expectimax(nb, depth - 1, 1.0f);
        if (v > best_val) {
            best_val = v;
            best_dir = dir;
        }
    }

    if (!any_legal) {
        /* No legal move; return any non-blocked direction */
        for (int dir = 0; dir < 4; dir++) {
            if (!(blocked_mask & (1 << dir))) return dir;
        }
        return 0;
    }

    /* If best_dir is blocked, pick best non-blocked */
    if (blocked_mask & (1 << best_dir)) {
        float best2 = -1e30f;
        int best2_dir = -1;
        for (int dir = 0; dir < 4; dir++) {
            if (blocked_mask & (1 << dir)) continue;
            uint64_t nb = move_board(b, dir);
            if (nb == b) continue;
            float v = expectimax(nb, depth - 1, 1.0f);
            if (v > best2) {
                best2 = v;
                best2_dir = dir;
            }
        }
        if (best2_dir >= 0) return best2_dir;
        /* Fall back to any non-blocked */
        for (int dir = 0; dir < 4; dir++) {
            if (!(blocked_mask & (1 << dir))) return dir;
        }
    }

    return best_dir;
}
