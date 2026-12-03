#ifndef GPU_H
#define GPU_H

typedef struct MatrixTag {
    float *data;                              // GPU memory
    float *grad;                              // GPU memory, same size as data
    int rows;
    int cols;
    int visited;                              // used by backward()
    float scalar;
    struct MatrixTag *in[2];                  // inputs to the op that made this
    void (*backward)(struct MatrixTag *self); // passes grad to in[]

    // ADAM
    float* m;
    float* v;

} Matrix;

#ifdef __cplusplus
extern "C" {
#endif
void arena_init(int mb);
int     allocate_matrix(Matrix *m, const float *src);
Matrix *weight_initialization(int rows, int cols);
void    free_matrix(Matrix *m);
void free_graph(Matrix *loss);
void    print_matrix(const Matrix m);
Matrix *one_hot(int* arr, int windowSize, int vocabSize);

Matrix *matrix_multiply(Matrix *A, Matrix *B);
Matrix *add_matrix(Matrix* a, Matrix* b);
Matrix *softmax(Matrix *logits);
Matrix *cross_entropy_loss(Matrix *probs, Matrix *truth);
Matrix *transpose(Matrix *m);
Matrix *divide_scalar(Matrix *m, float scalar);
Matrix *attention(Matrix *E, Matrix *Q_W, Matrix *K_W, Matrix *V_W, int causal, int seq);
Matrix* relu(Matrix* a);
Matrix* layer_normalization(Matrix* m);
Matrix* matrix_feature_multiply(Matrix* A, Matrix* B);
Matrix *add_scalar(Matrix *m, float scalar);
Matrix* fourier(Matrix* m, int nf);
Matrix *different_multiply(Matrix *A, Matrix *B);
Matrix *causal_mask(Matrix *m);
Matrix* MSE_LOSS(Matrix* pred, Matrix* truth);

void    backward(Matrix *loss);
void adam_step(Matrix* W, float lr, int t);
void update_weights(Matrix* w, float lr);

#ifdef __cplusplus
}
#endif

#endif // GPU_H
