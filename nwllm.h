#ifndef NWLLM_H
#define NWLLM_H
#include <stdint.h>

/* Calcule les logits du prochain token. pos = position (0 .. llm_ctx()-1). */
const float *llm_forward(int token, int pos);
/* temp <= 0 : argmax ; sinon échantillonnage avec température. */
int  llm_sample(const float *logits, float temp, uint32_t *rng);
int  llm_vocab_size(void);
int  llm_ctx(void);
char llm_char(int token);
int  llm_token_of(char c);   /* -1 si inconnu */
#endif
