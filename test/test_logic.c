/* Host unit test for logic.c (compile: gcc -O2 -Imain -Imain/models test/test_logic.c main/logic.c -lm -o test_logic) */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "logic.h"

#define H 15
#define W 20
#define C (5 + NUM_CLASSES)

static void put(float *g, int y, int x, int cls, float obj)
{
    float *v = g + (y * W + x) * C;
    v[0] = obj; v[1] = v[2] = 0; v[3] = v[4] = 0;
    v[5 + cls] = 10;
}

int main(void)
{
    static float g[H * W * C];
    for (int i = 0; i < H * W; i++) g[i * C] = -10;
    put(g, 7, 2, 1, 5);    /* cup left-middle */
    put(g, 7, 3, 1, 4);    /* overlapping cup -> suppressed by NMS */
    put(g, 2, 17, 1, 5);   /* cup right-top */
    put(g, 7, 10, 3, 5);   /* book center */
    det_t d[64];
    int n = decode_grid(g, H, W, 0.3f, 0.5f, d, 64);
    assert(n == 3);
    assert(d[0].score >= d[1].score && d[1].score >= d[2].score);

    const char *vocab[] = {"bao", "co", "coc", "nhieu"};
    char q[512] = "bn oi co bnhieu COC tren tam vai trang z?";
    normalize_text(q);
    assert(!strcmp(q, "ban oi co bao nhieu coc vay"));

    int32_t ids[SEQ_LEN];
    tokenize("co bao nhieu coc xyz", vocab, 4, ids);
    assert(ids[0] == 3 && ids[1] == 2 && ids[2] == 5 && ids[3] == 4 && ids[4] == 1 && ids[5] == 0);

    /* NLU intent resolution tests */
    int targets[7], nt = 0;
    char q_oos1[512] = "tren ban co binh hoa nao ko";
    normalize_text(q_oos1);
    assert(nlu_resolve_intent(1, q_oos1, targets, &nt) == 4); /* binh hoa -> OOS */

    char q_in1[512] = "tren ban co binh giu nhiet ko";
    normalize_text(q_in1);
    assert(nlu_resolve_intent(1, q_in1, targets, &nt) == 1 && nt == 1 && targets[0] == 0);

    char q_attr[512] = "cai coc nay mau gi";
    normalize_text(q_attr);
    assert(nlu_resolve_intent(3, q_attr, targets, &nt) == 4); /* OOS_ATTR -> OOS */

    /* Answer generation tests */
    char a[512];
    char q1[512] = "co bao nhieu coc"; normalize_text(q1);
    make_answer(0, q1, d, n, a, sizeof a); puts(a); assert(!strcmp(a, "Có 2 cốc."));

    char q2[512] = "co iphone ko"; normalize_text(q2);
    make_answer(1, q2, d, n, a, sizeof a); puts(a); assert(!strcmp(a, "Không, trong ảnh không có điện thoại."));

    char q3[512] = "sach nam o dau"; normalize_text(q3);
    make_answer(3, q3, d, n, a, sizeof a); puts(a); assert(!strcmp(a, "Sách nằm chính giữa khung hình."));

    char q4[512] = "coc o dau"; normalize_text(q4);
    make_answer(3, q4, d, n, a, sizeof a); puts(a); assert(strstr(a, "cốc thứ 1") && strstr(a, "cốc thứ 2"));

    make_answer(2, q1, d, n, a, sizeof a); puts(a);
    assert(!strcmp(a, "Có 2 loại đối tượng: cốc (2), sách (1)."));

    puts("ALL C LOGIC TESTS PASSED!");
    return 0;
}
