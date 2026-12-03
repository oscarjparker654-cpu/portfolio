
#include "tokenizer.h"

Tokens* get_tokens(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror("fopen"); return NULL; }

    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);

    unsigned char* buf = malloc(size);
    fread(buf, 1, size, f);
    fclose(f);


    Tokens* tokens = malloc(sizeof(Tokens));
    for (int i = 0; i < 256; i++) tokens->char_to_id[i] = -1;

    int vocab_size = 0;
    for (long i = 0; i < size; i++) {
        unsigned char c = buf[i];
        if (tokens->char_to_id[c] == -1) {
            tokens->id_to_char[vocab_size] = c;
            tokens->char_to_id[c] = vocab_size++;
        }
    }

    tokens->vocab_size = vocab_size;
    tokens->count = size;
    tokens->ids = malloc(size * sizeof(int));
    for (long i = 0; i < size; i++) {
        tokens->ids[i] = tokens->char_to_id[buf[i]];
    }

    free(buf);
    return tokens;
}
