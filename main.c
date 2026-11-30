/* Application externe NumWorks : gÃ©nÃ¨re du texte avec le mini modÃ¨le.
 * OK   : (re)gÃ©nÃ©rer un texte
 * Back : quitter
 * Ã€ placer dans le dossier src/ du projet epsilon-sample-app-c (remplace son main.c). */
#include <stdbool.h>
#include "eadk.h"
#include "nwllm.c"   /* inclus directement : pas besoin de modifier le Makefile */

const char eadk_app_name[] __attribute__((section(".rodata.eadk_app_name"))) = "TinyLLM";
const uint32_t eadk_api_level __attribute__((section(".rodata.eadk_api_level"))) = 0;

#define COLS 44          /* caractÃ¨res par ligne (petite police 7 px) */
#define LINE_H 14
#define TOP 30

static const eadk_rect_t screen = {0, 0, 320, 240};

static void clear_screen(void) {
    eadk_display_push_rect_uniform(screen, 0x0000);
    eadk_display_draw_string("TinyLLM - OK: generer, Back: quitter",
                             (eadk_point_t){4, 4}, false, 0xFFFF, 0x0000);
}

static void generate(uint32_t *rng) {
    clear_screen();
    int col = 0, row = 0;
    int tok = llm_token_of('\n');
    if (tok < 0) tok = 0;

    for (int pos = 0; pos < llm_ctx(); pos++) {
        const float *lg = llm_forward(tok, pos);
        tok = llm_sample(lg, 0.8f, rng);
        char c = llm_char(tok);

        if (c == '\n' || col >= COLS) { col = 0; row++; if (c == '\n') continue; }
        if (TOP + row * LINE_H > 225) break;

        char s[2] = {c, 0};
        eadk_display_draw_string(s, (eadk_point_t){4 + col * 7, TOP + row * LINE_H},
                                 false, 0xFFFF, 0x0000);
        col++;
    }
}

int main(int argc, char *argv[]) {
    uint32_t rng = eadk_random() | 1;     /* xorshift ne doit pas dÃ©marrer Ã  0 */
    generate(&rng);

    while (true) {
        eadk_keyboard_state_t kb = eadk_keyboard_scan();
        if (eadk_keyboard_key_down(kb, eadk_key_back)) return 0;
        if (eadk_keyboard_key_down(kb, eadk_key_ok)) {
            generate(&rng);
            eadk_timing_msleep(300);      /* anti-rebond */
        }
        eadk_timing_msleep(20);
    }
}
