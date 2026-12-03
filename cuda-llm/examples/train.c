#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include "../src/gpu.h"
#include "../src/tokenizer.h"

#define SEQ 32
#define DIM 32
#define HIDDEN 300
#define STEPS 20000

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: %s <text file>\n", argv[0]);
        return 1;
    }

    Tokens* tokens = get_tokens(argv[1]);
    if (!tokens) return 1;
    int vocab = tokens->vocab_size;

    Matrix* embeddings = weight_initialization(vocab, DIM);
    Matrix* position = weight_initialization(SEQ, DIM);
    Matrix* Q_W = weight_initialization(DIM, DIM);
    Matrix* K_W = weight_initialization(DIM, DIM);
    Matrix* V_W = weight_initialization(DIM, DIM);
    Matrix* W1 = weight_initialization(DIM, HIDDEN);
    Matrix* W2 = weight_initialization(HIDDEN, vocab);
    Matrix* params[] = { embeddings, position, Q_W, K_W, V_W, W1, W2 };

    arena_init(256);

    float total = 0, lr = 0.001f;

    for (int i = 0; i < STEPS; i++) {
        int x[SEQ], y[SEQ];
        long start = ((long)rand() << 15 | rand()) % (tokens->count - SEQ - 1);
        for (int j = 0; j < SEQ; j++) {
            x[j] = tokens->ids[start + j];
            y[j] = tokens->ids[start + j + 1];
        }
        Matrix* X = one_hot(x, SEQ, vocab);
        Matrix* Y = one_hot(y, SEQ, vocab);

        Matrix* h = add_matrix(matrix_multiply(X, embeddings), position);

        Matrix* Q = matrix_multiply(h, Q_W);
        Matrix* K = matrix_multiply(h, K_W);
        Matrix* V = matrix_multiply(h, V_W);
        Matrix* scores = divide_scalar(matrix_multiply(Q, transpose(K)), sqrtf(DIM));
        Matrix* attn = matrix_multiply(softmax(causal_mask(scores)), V);

        Matrix* hidden = relu(matrix_multiply(attn, W1));
        Matrix* probs = softmax(matrix_multiply(hidden, W2));
        Matrix* loss = cross_entropy_loss(probs, Y);

        float lv;
        cudaMemcpy(&lv, loss->data, sizeof(float), cudaMemcpyDeviceToHost);
        total += lv;
        if ((i + 1) % 1000 == 0) {
            printf("step %d  loss %.4f\n", i + 1, total / 1000);
            total = 0;
        }

        backward(loss);
        for (int p = 0; p < 7; p++) adam_step(params[p], lr, i + 1);

        free_graph(loss);
        free_matrix(X);
        free_matrix(Y);
    }

    for (int p = 0; p < 7; p++) free_matrix(params[p]);
    return 0;
}
