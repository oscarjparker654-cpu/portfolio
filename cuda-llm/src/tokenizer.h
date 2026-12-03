
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int char_to_id[256];
    int id_to_char[256];
    int vocab_size;
    
    int* ids;
    long count;
} Tokens;

Tokens* get_tokens(const char* path);

