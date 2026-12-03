
#include <cfloat>
#include <stdlib.h>
#include <cublas_v2.h>
#include "gpu.h"
#include <stdio.h>

__global__ void softmax_backward_kernel(Matrix self, Matrix logits) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= self.rows) return;

    float* data = self.data + r * self.cols;
    float* grad = self.grad + r * self.cols;
    float *in_grad = logits.grad + r * self.cols;

    float dot = 0.0f;
    for (int j = 0; j < self.cols; j++) dot += data[j] * grad[j];
    
    for (int j = 0; j < self.cols; j++) in_grad[j] += data[j] * (grad[j] - dot);
}

void softmax_backward(Matrix *self) {
    Matrix *logits = self->in[0];
    int threads = 256;
    int blocks = (self->rows + threads - 1) / threads;
    softmax_backward_kernel<<<blocks, threads>>>(*self, *logits);
}

// One GPU thread handles one row
__global__ void softmax_kernel(float* data, float *result, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;   // which row this thread does
    if (r >= rows) return;

    float *row = data + r * cols;

    float max = row[0];                       // find the biggest (for stability)
    for (int c = 1; c < cols; c++)
        if (row[c] > max) max = row[c];

    float sum = 0;                            // exp each value, add them up
    for (int c = 0; c < cols; c++) {
        row[c] = expf(row[c] - max);
        sum += row[c];
    }

    for (int c = 0; c < cols; c++)            // divide so the row adds to 1
        result[r * cols + c] = row[c] / sum;
}

// C entry point
extern "C" Matrix *softmax(Matrix *logits) {
    Matrix* result = (Matrix*)calloc(1, sizeof(Matrix));
    result->rows = logits->rows;
    result->cols = logits->cols;
    result->in[0] = logits;
    result->in[1] = NULL;
    result->backward = softmax_backward;

    if (allocate_matrix(result, NULL) != 0) {
        fprintf(stderr, "softmax: GPU allocation failed\n");
        exit(1);
    }

    int threads = 256;
    int blocks = (logits->rows + threads - 1) / threads;
    softmax_kernel<<<blocks, threads>>>(logits->data, result->data, logits->rows, logits->cols);

    return result;
}

__global__ void cross_entropy_loss_kernel(Matrix probs, Matrix truth, float *losses) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= probs.rows) return;

    losses[r] = 0;
    for (int c = 0; c < probs.cols; c++) {
        losses[r] += -logf(fmaxf(probs.data[r*probs.cols + c], 1e-7f)) * truth.data[r*probs.cols + c];
    }
}

__global__ void cross_entropy_backward_kernel(Matrix probs, Matrix truth) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= probs.rows) return;

    for (int c = 0; c < probs.cols; c++) {
        int idx = r * probs.cols + c;
        float p = fmaxf(probs.data[idx], 1e-7f);
        probs.grad[idx] += -truth.data[idx] / (p * probs.rows);
    }
}

static void cross_entropy_backward(Matrix *self) {
    Matrix *probs = self->in[0];
    Matrix *truth = self->in[1];
    int threads = 256;
    int blocks = (probs->rows + threads - 1) / threads;
    cross_entropy_backward_kernel<<<blocks, threads>>>(*probs, *truth);
}

// one thread adds up all row losses into the final mean
__global__ void sum_kernel(float *losses, float *out, int n) {
    float total = 0.0f;
    for (int i = 0; i < n; i++) total += losses[i];
    out[0] = total / n;
}

extern "C" Matrix *cross_entropy_loss(Matrix *probs, Matrix *truth) {
    int n = probs->rows;

    Matrix *losses = (Matrix *)calloc(1, sizeof(Matrix));   // one loss per row
    losses->rows = n;
    losses->cols = 1;
    allocate_matrix(losses, NULL);                          // comes from the arena

    Matrix *loss = (Matrix *)calloc(1, sizeof(Matrix));     // final 1x1 loss
    loss->rows = 1;
    loss->cols = 1;
    allocate_matrix(loss, NULL);

    cross_entropy_loss_kernel<<<(n + 255) / 256, 256>>>(*probs, *truth, losses->data);
    sum_kernel<<<1, 1>>>(losses->data, loss->data, n);

    free(losses);   // only the struct, its memory is arena memory

    loss->in[0] = probs;
    loss->in[1] = truth;
    loss->backward = cross_entropy_backward;
    return loss;
}

// one thread per row: average squared error of that row
__global__ void MSE_row_kernel(Matrix pred, Matrix truth, float *row_errs) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= pred.rows) return;

    float s = 0.0f;
    for (int c = 0; c < pred.cols; c++) {
        float d = pred.data[r * pred.cols + c] - truth.data[r * pred.cols + c];
        s += d * d;
    }
    row_errs[r] = s / pred.cols;
}

// gradient of mean((p - t)^2) with respect to p is 2(p - t) / n
__global__ void MSE_backward_kernel(Matrix pred, Matrix truth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = pred.rows * pred.cols;
    if (i >= n) return;
    pred.grad[i] += 2.0f * (pred.data[i] - truth.data[i]) / n;
}

static void MSE_backward(Matrix* self) {
    Matrix* pred  = self->in[0];
    Matrix* truth = self->in[1];
    int n = pred->rows * pred->cols;
    MSE_backward_kernel<<<(n + 255) / 256, 256>>>(*pred, *truth);
}

extern "C" Matrix* MSE_LOSS(Matrix* pred, Matrix* truth) {
    if (pred->rows != truth->rows || pred->cols != truth->cols) {
        fprintf(stderr, "MSE_LOSS: shape mismatch\n");
        exit(1);
    }

    Matrix* row_errs = (Matrix*)calloc(1, sizeof(Matrix));
    row_errs->rows = pred->rows;
    row_errs->cols = 1;
    allocate_matrix(row_errs, NULL);

    Matrix* loss = (Matrix*)calloc(1, sizeof(Matrix));
    loss->rows = 1;
    loss->cols = 1;
    allocate_matrix(loss, NULL);

    MSE_row_kernel<<<(pred->rows + 255) / 256, 256>>>(*pred, *truth, row_errs->data);
    sum_kernel<<<1, 1>>>(row_errs->data, loss->data, pred->rows);

    free(row_errs);

    loss->in[0] = pred;
    loss->in[1] = truth;
    loss->backward = MSE_backward;
    return loss;
}

// row-major: C (m x n) = op(A) * op(B) + beta * C
// m, n = size of C, k = inner dimension, tA/tB = 1 to transpose
static void gemm(const float *A, int tA, const float *B, int tB, float *C,
                 int m, int n, int k, float beta) {
    static cublasHandle_t h = NULL;
    if (h == NULL) cublasCreate(&h);

    float one = 1.0f;
    int lda = tA ? m : k;   // row length of A as stored
    int ldb = tB ? k : n;   // row length of B as stored

    cublasSgemm(h,
        tB ? CUBLAS_OP_T : CUBLAS_OP_N,
        tA ? CUBLAS_OP_T : CUBLAS_OP_N,
        n, m, k,
        &one,  B, ldb,
               A, lda,
        &beta, C, n);
}

void multiply_backward(Matrix* self) {

    // in[0] gradient is self grad*in[1]^T
    gemm(self->grad, 0, self->in[1]->data, 1, self->in[0]->grad, self->in[0]->rows, self->in[0]->cols, self->cols, 1.0f);

    // in[1] gradient is in[0]^T * grad
    gemm(self->in[0]->data, 1, self->grad, 0, self->in[1]->grad, self->in[1]->rows, self->in[1]->cols, self->rows, 1.0f);

}

Matrix* matrix_multiply(Matrix* A, Matrix* B) {
    if (A->cols != B->rows) {
        fprintf(stderr, "matmul: shape mismatch (%d x %d) * (%d x %d)\n",
                A->rows, A->cols, B->rows, B->cols);
        exit(1);
    }

    Matrix* C = (Matrix*)calloc(1, sizeof(Matrix));
    C->rows = A->rows;
    C->cols = B->cols;
    C->in[0] = A;
    C->in[1] = B;
    C->backward = multiply_backward;

    if (allocate_matrix(C, NULL) != 0) {
        fprintf(stderr, "matmul: GPU allocation failed\n");
        exit(1);
    }

    gemm(A->data, 0, B->data, 0, C->data, C->rows, C->cols, A->cols, 0.0f);

    return C;
}

__global__ void matrix_feature_multiply_kernel(Matrix A, Matrix B, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= A.rows*A.cols) return;

    int col = i % A.cols;

    out.data[i] = A.data[i] * B.data[col];
}

__global__ void multiply_feature_backward_kernel_in1(Matrix in1, Matrix in2, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in1.rows*in1.cols) return;

    int col = i % in1.cols;

    in1.grad[i] += in2.data[col] * out.grad[i];
}

__global__ void multiply_feature_backward_kernel_in2(Matrix in1, Matrix in2, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in2.cols) return;

    float value = 0;
    for (int r = 0; r < in1.rows; r++) {
        value += in1.data[r*in1.cols + i] * out.grad[r*in1.cols + i];
    }

    in2.grad[i] += value;
}

void multiply_feature_backward(Matrix* self) {
    multiply_feature_backward_kernel_in1<<<(self->rows * self->cols + 255) / 256, 256>>>(*self->in[0], *self->in[1], *self);
    multiply_feature_backward_kernel_in2<<<(self->cols + 255) / 256, 256>>>(*self->in[0], *self->in[1], *self);
}

extern "C" Matrix* matrix_feature_multiply(Matrix* A, Matrix* B) {
    if (B->rows != 1 || A->cols != B->cols) {
        fprintf(stderr, "matrix_feature_multiply: shape mismatch A->cols != B->cols && B->rows == 1\n");
        exit(1);
    }

    Matrix* C = (Matrix*)calloc(1, sizeof(Matrix));
    C->rows = A->rows;
    C->cols = A->cols;
    C->in[0] = A;
    C->in[1] = B;
    C->backward = multiply_feature_backward;

    if (allocate_matrix(C, NULL) != 0) {
        fprintf(stderr, "matmul: GPU allocation failed\n");
        exit(1);
    }

    int n = A->rows * B->cols;
    matrix_feature_multiply_kernel<<<(n + 255) / 256, 256>>>(*A, *B, *C);
    return C;
}

Matrix *weight_initialization(int rows, int cols) {
    float *data = (float *)malloc(rows * cols * sizeof(float));
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            data[i * cols + j] = (((float)rand() / RAND_MAX) - 0.5f) * 2.0f / sqrtf((float)rows);   // -0.5 to 0.5
        }
    }

    Matrix *m = (Matrix *)calloc(1, sizeof(Matrix));
    m->rows = rows;
    m->cols = cols;
    allocate_matrix(m, data);

    free(data);
    return m;
}



// ---- arena: one big GPU block reused every training step ----
static char  *arena      = NULL;  // start of the big block (NULL = not created yet)
static size_t arena_size = 0;     // how big it is in bytes
static size_t arena_off  = 0;     // how much of it is used so far this step

extern "C" void arena_init(int mb) {
    arena_size = (size_t)mb * 1024 * 1024;
    if (cudaMalloc((void **)&arena, arena_size) != cudaSuccess) {
        fprintf(stderr, "arena_init: could not allocate %d MB\n", mb);
        exit(1);
    }
    arena_off = 0;
}

// Allocates m->data and m->grad on the GPU and copies src into data (skipped if src is NULL).
// Before arena_init (weights): real cudaMalloc. After arena_init (training loop): takes from the arena.
// Returns 0 on success, 1 on failure.
int allocate_matrix(Matrix *m, const float *src) {
    size_t bytes = (size_t)m->rows * m->cols * sizeof(float);

    if (arena) {
        if (arena_off + 2 * bytes > arena_size) {
            fprintf(stderr, "arena full, make arena_init bigger\n");
            return 1;
        }
        m->data = (float *)(arena + arena_off); arena_off += bytes;
        m->grad = (float *)(arena + arena_off); arena_off += bytes;
    } else {
        //weights
        if (cudaMalloc((void **)&m->data, bytes) != cudaSuccess) return 1;
        if (cudaMalloc((void **)&m->grad, bytes) != cudaSuccess) {
            cudaFree(m->data);
            m->data = NULL;
            return 1;
        }
    }

    if (src && cudaMemcpy(m->data, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 1;

    cudaMemsetAsync(m->grad, 0, bytes);   // grad must start at 0
    return 0;
}

void free_matrix(Matrix *m) {
    if (m == NULL) return;

    int in_arena = 0;
    if (arena != NULL) {
        char *start = arena;
        char *end   = arena + arena_size;
        char *p     = (char *)m->data;
        if (p >= start && p < end) in_arena = 1;
    }

    // arena memory is reused, only free real allocations
    if (!in_arena) {
        cudaFree(m->data);
        cudaFree(m->grad);
    }

    free(m);
}


// add m and everything it depends on to order[], inputs before outputs
static void build_topo(Matrix *m, Matrix **order, int *n) {
    if (m == NULL || m->visited) return;
    m->visited = 1;
    build_topo(m->in[0], order, n);
    build_topo(m->in[1], order, n);
    order[(*n)++] = m;          // added only after all its inputs
}

void free_graph(Matrix *loss) {
    Matrix *order[1000];
    int n = 0;
    build_topo(loss, order, &n);
    for (int i = 0; i < n; i++) {
        order[i]->visited = 0;           // reset so the next backward pass visits them
        if (order[i]->backward) free_matrix(order[i]);
    }
    arena_off = 0;                       // next step reuses the arena from the start
}

void backward(Matrix *loss) {
    Matrix *order[1000];
    int n = 0;
    build_topo(loss, order, &n);

    // seed: dloss/dloss = 1
    float one = 1.0f;
    cudaMemcpy(loss->grad, &one, sizeof(float), cudaMemcpyHostToDevice);

    // reverse order: loss first, inputs last
    for (int i = n - 1; i >= 0; i--) {
        if (order[i]->backward) order[i]->backward(order[i]);
        order[i]->visited = 0;  // reset for the next training step
    }
}

__global__ void transpose_kernel(Matrix input, Matrix result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= input.rows * input.cols) return;
    int r = i / input.cols;
    int c = i % input.cols;

    result.data[c*input.rows + r] = input.data[r*input.cols + c];
}


__global__ void transpose_backward_kernel(Matrix input, Matrix result) { 
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= input.rows * input.cols) return;
    int r = i / input.cols;
    int c = i % input.cols;

    input.grad[r*input.cols + c] += result.grad[c*input.rows + r];
}

// gradient of a transpose is the gradient transposed back
static void transpose_backward(Matrix *self) {
    Matrix* input = self->in[0];
    int n = self->rows * self->cols;
    transpose_backward_kernel<<<(n + 255) / 256, 256>>>(*input, *self);
}

extern "C" Matrix *transpose(Matrix *m) {
    Matrix* result = (Matrix *)calloc(1, sizeof(Matrix));
    result->rows = m->cols;
    result->cols = m->rows;
    result->in[0] = m;
    result->backward = transpose_backward;

    if (allocate_matrix(result, NULL) != 0) {
        fprintf(stderr, "transpose: GPU allocation failed\n");
        exit(1);
    }

    int n = m->rows * m->cols;
    transpose_kernel<<<(n + 255) / 256, 256>>>(*m, *result);
    return result;
}

__global__ void divide_scalar_backward_kernel(Matrix input, Matrix result) { 
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= input.rows * input.cols) return;

    input.grad[i] += result.grad[i] / result.scalar;
}

static void divide_scalar_backward(Matrix *self) {
    Matrix* input = self->in[0];
    int n = self->rows * self->cols;
    divide_scalar_backward_kernel<<<(n + 255) / 256, 256>>>(*input, *self);
}

__global__ void divide_scalar_kernel(Matrix m, Matrix result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.rows * m.cols) return;
    result.data[i] = m.data[i] / result.scalar;
}

extern "C" Matrix *divide_scalar(Matrix *m, float scalar) {
    Matrix* result = (Matrix *)calloc(1, sizeof(Matrix));
    result->rows = m->rows;
    result->cols = m->cols;
    result->in[0] = m;
    result->backward = divide_scalar_backward;
    result->scalar = scalar;

    if (allocate_matrix(result, NULL) != 0) {
        fprintf(stderr, "transpose: GPU allocation failed\n");
        exit(1);
    }

    int n = m->rows * m->cols;
    divide_scalar_kernel<<<(n + 255) / 256, 256>>>(*m, *result);
    return result;
}

__global__ void add_scalar_kernel(Matrix m, Matrix out) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.rows * m.cols) return;

    out.data[i] = m.data[i] + out.scalar;
}

__global__ void add_scalar_backward_kernel(Matrix m, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m.rows * m.cols) return;

    m.grad[i] += out.grad[i];
}

void add_scalar_backward(Matrix* self) {
    int n = self->cols * self->rows;
    add_scalar_backward_kernel<<<(n + 255) / 256, 256>>>(*self->in[0], *self);
}

extern "C" Matrix *add_scalar(Matrix *m, float scalar) {
    Matrix* result = (Matrix *)calloc(1, sizeof(Matrix));
    result->rows = m->rows;
    result->cols = m->cols;
    result->in[0] = m;
    result->backward = add_scalar_backward;
    result->scalar = scalar;

    if (allocate_matrix(result, NULL) != 0) {
        fprintf(stderr, "transpose: GPU allocation failed\n");
        exit(1);
    }

    int n = m->rows * m->cols;
    add_scalar_kernel<<<(n + 255) / 256, 256>>>(*m, *result);
    return result;
}

__global__ void causal_mask_kernel(Matrix in, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in.rows * in.cols) return;
    int seq = in.cols;                       // scores are rows x seq
    int r = (i / in.cols) % seq;
    int c = i % in.cols;
    out.data[i] = (c > r) ? -1e9f : in.data[i];
}

__global__ void causal_mask_backward_kernel(Matrix in, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in.rows * in.cols) return;
    int seq = in.cols;
    int r = (i / in.cols) % seq;
    int c = i % in.cols;
    if (c <= r) in.grad[i] += out.grad[i];
}

static void causal_mask_backward(Matrix *self) {
    int n = self->rows * self->cols;
    causal_mask_backward_kernel<<<(n + 255) / 256, 256>>>(*self->in[0], *self);
}

extern "C" Matrix *causal_mask(Matrix *m) {
    Matrix *out = (Matrix *)calloc(1, sizeof(Matrix));
    out->rows = m->rows;
    out->cols = m->cols;
    out->in[0] = m;
    out->backward = causal_mask_backward;

    if (allocate_matrix(out, NULL) != 0) {
        fprintf(stderr, "causal_mask: GPU allocation failed\n");
        exit(1);
    }

    int n = m->rows * m->cols;
    causal_mask_kernel<<<(n + 255) / 256, 256>>>(*m, *out);
    return out;
}

// dQ_b += dS_b × K_b,   dK_b += dS_bᵀ × Q_b
void batched_scores_backward(Matrix* self) {
    Matrix *Q = self->in[0], *K = self->in[1];
    int seq = self->cols, d = Q->cols, nb = Q->rows / seq;
    for (int b = 0; b < nb; b++) {
        float *dS = self->grad + b*seq*seq;
        gemm(dS, 0, K->data + b*seq*d, 0, Q->grad + b*seq*d, seq, d, seq, 1.0f);
        gemm(dS, 1, Q->data + b*seq*d, 0, K->grad + b*seq*d, seq, d, seq, 1.0f);
    }
}

// scores_b = Q_b × K_bᵀ   for each sequence b
Matrix* batched_scores(Matrix* Q, Matrix* K, int seq) {
    Matrix* out = (Matrix*)calloc(1, sizeof(Matrix));
    out->rows = Q->rows;
    out->cols = seq;
    out->in[0] = Q;
    out->in[1] = K;
    out->backward = batched_scores_backward;
    if (allocate_matrix(out, NULL) != 0) {
        fprintf(stderr, "batched_scores: GPU allocation failed\n");
        exit(1);
    }

    int d = Q->cols, nb = Q->rows / seq;
    for (int b = 0; b < nb; b++)
        gemm(Q->data + b*seq*d, 0, K->data + b*seq*d, 1, out->data + b*seq*seq, seq, seq, d, 0.0f);
    return out;
}

// dW_b += dOut_b × V_bᵀ,   dV_b += W_bᵀ × dOut_b
void batched_matrix_multiply_backward(Matrix* self) {
    Matrix *W = self->in[0], *V = self->in[1];
    int seq = W->cols, d = V->cols, nb = W->rows / seq;
    for (int b = 0; b < nb; b++) {
        float *dOut = self->grad + b*seq*d;
        gemm(dOut, 0, V->data + b*seq*d, 1, W->grad + b*seq*seq, seq, seq, d, 1.0f);
        gemm(W->data + b*seq*seq, 1, dOut, 0, V->grad + b*seq*d, seq, d, seq, 1.0f);
    }
}

// out_b = W_b × V_b   for each sequence b
Matrix* batched_matrix_multiply(Matrix* W, Matrix* V) {
    Matrix* out = (Matrix*)calloc(1, sizeof(Matrix));
    out->rows = W->rows;
    out->cols = V->cols;
    out->in[0] = W;
    out->in[1] = V;
    out->backward = batched_matrix_multiply_backward;
    if (allocate_matrix(out, NULL) != 0) {
        fprintf(stderr, "batched_matrix_multiply: GPU allocation failed\n");
        exit(1);
    }

    int seq = W->cols, d = V->cols, nb = W->rows / seq;
    for (int b = 0; b < nb; b++)
        gemm(W->data + b*seq*seq, 0, V->data + b*seq*d, 0, out->data + b*seq*d, seq, d, seq, 0.0f);
    return out;
}

extern "C" Matrix *attention(Matrix *E, Matrix *Q_W, Matrix *K_W, Matrix *V_W, int causal, int seq) {
    Matrix *Q = matrix_multiply(E, Q_W);
    Matrix *K = matrix_multiply(E, K_W);
    Matrix *V = matrix_multiply(E, V_W);

    Matrix *scores  = batched_scores(Q, K, seq);
    Matrix *scaled  = divide_scalar(scores, sqrtf((float)K->cols));
    Matrix *masked  = causal ? causal_mask(scaled) : scaled;
    Matrix *weights = softmax(masked);

    return batched_matrix_multiply(weights, V);
}

extern "C" Matrix *one_hot(int *arr, int windowSize, int vocabSize) {
    Matrix *result = (Matrix *)calloc(1, sizeof(Matrix));
    result->rows = windowSize;
    result->cols = vocabSize;

    float *array = (float *)calloc(windowSize * vocabSize, sizeof(float));
    for (int r = 0; r < windowSize; r++) {
        if (arr[r] < 0 || arr[r] >= vocabSize) {
            fprintf(stderr, "one_hot: bad id %d at row %d (vocab %d)\n", arr[r], r, vocabSize);
            exit(1);
        }
        array[r * vocabSize + arr[r]] = 1.0f;
    }
    
    if (allocate_matrix(result, array) != 0) {
        fprintf(stderr, "one_hot: GPU allocation failed\n");
        exit(1);
    }

    free(array);
    return result;
}

__global__ void add_matrix_kernel(Matrix a, Matrix b, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out.rows * out.cols) return;
    out.data[i] = a.data[i] + b.data[i % (b.rows * b.cols)];
}

__global__ void add_backward_kernel(Matrix self, Matrix in1, Matrix in2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= self.rows * self.cols) return;

    in1.grad[i] += self.grad[i];
    atomicAdd(&in2.grad[i % (in2.rows * in2.cols)], self.grad[i]);
}

void add_backward(Matrix* self) {
    int threads = 256;
    int n = self->rows * self->cols;
    int blocks = (n + threads - 1) / threads;
    add_backward_kernel<<<blocks, threads>>>(*self, *self->in[0], *self->in[1]);
}

extern "C" Matrix *add_matrix(Matrix* a, Matrix* b) {
    Matrix *out = (Matrix *)calloc(1, sizeof(Matrix));
    out->rows = a->rows;
    out->cols = a->cols;
    out->in[0] = a;
    out->in[1] = b;
    out->backward = add_backward;

    if (allocate_matrix(out, NULL) != 0) {
        fprintf(stderr, "causal_mask: GPU allocation failed\n");
        exit(1);
    }

    int n = a->rows * a->cols;
    add_matrix_kernel<<<(n + 255) / 256, 256>>>(*a, *b, *out);
    return out;
}

/////////////////////////////////////////////////////////////

__global__ void relu_kernel(Matrix in, Matrix out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out.rows * out.cols) return;
    out.data[i] = in.data[i] > 0.0f ? in.data[i] : 0.0f;
}

__global__ void relu_backward_kernel(Matrix self, Matrix in) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= self.rows * self.cols) return;
    if (in.data[i] > 0.0f) in.grad[i] += self.grad[i];   // gradient passes only where input was positive
}

void relu_backward(Matrix* self) {
    int n = self->rows * self->cols;
    relu_backward_kernel<<<(n + 255) / 256, 256>>>(*self, *self->in[0]);
}

extern "C" Matrix* relu(Matrix* a) {
    Matrix* out = (Matrix*)calloc(1, sizeof(Matrix));
    out->rows = a->rows;
    out->cols = a->cols;
    out->in[0] = a;
    out->in[1] = NULL;
    out->backward = relu_backward;

    if (allocate_matrix(out, NULL) != 0) {
        fprintf(stderr, "relu: GPU allocation failed\n");
        exit(1);
    }

    int n = a->rows * a->cols;
    relu_kernel<<<(n + 255) / 256, 256>>>(*a, *out);
    return out;
}


/////////////////////////////////////////////////////////////
__global__ void adam_kernel(Matrix W, float lr, float c1, float c2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W.rows * W.cols) return;

    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float g = W.grad[i];

    W.m[i] = b1 * W.m[i] + (1.0f - b1) * g;        // average gradient
    W.v[i] = b2 * W.v[i] + (1.0f - b2) * g * g;    // average squared gradient

    float m_hat = W.m[i] / c1;                     // bias correction
    float v_hat = W.v[i] / c2;

    W.data[i] -= lr * m_hat / (sqrtf(v_hat) + eps);
    W.grad[i] = 0.0f;                              // reset for next step
}

extern "C" void adam_step(Matrix* W, float lr, int t) {
    int n = W->rows * W->cols;
    size_t bytes = n * sizeof(float);

    if (W->m == NULL) {                            // first call: allocate state
        cudaMalloc((void**)&W->m, bytes);
        cudaMalloc((void**)&W->v, bytes);
        cudaMemset(W->m, 0, bytes);
        cudaMemset(W->v, 0, bytes);
    }

    float c1 = 1.0f - powf(0.9f, (float)t);
    float c2 = 1.0f - powf(0.999f, (float)t);

    adam_kernel<<<(n + 255) / 256, 256>>>(*W, lr, c1, c2);
}

////////////////////////////////////////////////////////////////////////////////////
__global__ void layer_normalization_backward_kernel(Matrix self, Matrix input) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= self.rows) return;

    float mean = 0;
    for (int c = 0; c < input.cols; c++) {
        mean += input.data[r*input.cols + c];
    }
    mean /= input.cols;

    float var = 0.0f;
    for (int c = 0; c < input.cols; c++) {
        float t = input.data[r*input.cols + c] - mean;
        var += t * t;
    }
    var /= input.cols;
    float sd = sqrtf(var);

    float* y  = self.data  + r*self.cols;   // normalized output
    float* g  = self.grad  + r*self.cols;   // incoming gradient
    float* dx = input.grad + r*input.cols;

    float g_mean = 0, gy_mean = 0;
    for (int c = 0; c < self.cols; c++) {
        g_mean  += g[c];
        gy_mean += g[c] * y[c];
    }
    g_mean  /= self.cols;
    gy_mean /= self.cols;

    for (int c = 0; c < self.cols; c++) {
        dx[c] += (g[c] - g_mean - y[c] * gy_mean) / (sd + 1e-5f);
    }
}

void layer_normalization_backward(Matrix* self) {
    int n = self->rows;
    layer_normalization_backward_kernel<<<(n + 255) / 256, 256>>>(*self, *self->in[0]);
}

__global__ void layer_normalization_kernel(Matrix input, Matrix output) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= input.rows) return;

    float mean = 0;
    for (int c = 0; c < input.cols; c++) {
        mean += input.data[r*input.cols + c];
    }
    mean /= input.cols;

    float var = 0.0f;
    for (int c = 0; c < input.cols; c++) {
        float t = input.data[r*input.cols + c] - mean;
        var += t * t;
    }
    var /= input.cols;

    for (int c = 0; c < input.cols; c++) {
        output.data[r*input.cols + c] = (input.data[r*input.cols + c] - mean) / (sqrtf(var) + 1e-5f);    
    }
}

extern "C" Matrix* layer_normalization(Matrix* m) {
    Matrix* out = (Matrix*)calloc(1, sizeof(Matrix));
    out->rows = m->rows;
    out->cols = m->cols;
    out->in[0] = m;
    out->in[1] = NULL;
    out->backward = layer_normalization_backward;

    if (allocate_matrix(out, NULL) != 0) {
        fprintf(stderr, "relu: GPU allocation failed\n");
        exit(1);
    }

    int n = m->rows;
    layer_normalization_kernel<<<(n + 255) / 256, 256>>>(*m, *out);
    return out;

}

// one thread per metadata value, each writes its (1 + 2*nf) outputs
__global__ void fourier_kernel(Matrix in, Matrix out, int nf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in.rows * in.cols) return;

    float x = in.data[i];
    float* o = out.data + i * (1 + 2 * nf);   // this value's slots

    o[0] = x;                                 // the raw value
    float f = 1.0f;
    for (int k = 0; k < nf; k++) {
        o[1 + k]      = sinf(f * x);          // sines
        o[1 + nf + k] = cosf(f * x);          // cosines
        f *= 2.0f;
    }
}

extern "C" Matrix* fourier(Matrix* m, int nf) {
    Matrix* out = (Matrix*)calloc(1, sizeof(Matrix));
    out->rows = m->rows;
    out->cols = m->cols * (1 + 2 * nf);   // (1 + 2*nf) outputs per input value
    out->in[0] = NULL;                    // no gradient needed, graph stops here
    out->in[1] = NULL;
    out->backward = NULL;

    if (allocate_matrix(out, NULL) != 0) {
        fprintf(stderr, "fourier: GPU allocation failed\n");
        exit(1);
    }

    int n = m->rows * m->cols;
    fourier_kernel<<<(n + 255) / 256, 256>>>(*m, *out, nf);
    return out;
}


__global__ void subtract_average_kernel(Matrix m, Matrix result) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= m.cols) return;

    float sum = 0.0f;
    for (int row = 0; row < m.rows; row++)
        sum += m.data[row * m.cols + col];

    float average = sum / m.rows;

    for (int row = 0; row < m.rows; row++)
        result.data[row * m.cols + col] = m.data[row * m.cols + col] - average;
}

Matrix *subtract_average(Matrix *m) {
    Matrix *result = (Matrix *)calloc(1, sizeof(Matrix));
    result->rows = m->rows;
    result->cols = m->cols;

    if (allocate_matrix(result, NULL) != 0) {
        fprintf(stderr, "subtract_average: GPU allocation failed\n");
        exit(1);
    }

    subtract_average_kernel<<<(m->cols + 255) / 256, 256>>>(*m, *result);
    return result;
}


/////////////////////////////////////////////////////////////////////////////////////

// Copies the matrix back to the CPU and prints it.
void print_matrix(const Matrix m) {
    size_t bytes = (size_t)m.rows * m.cols * sizeof(float);

    float *toPrint = (float *)malloc(bytes);
    if (toPrint == NULL) return;

    cudaMemcpy(toPrint, m.data, bytes, cudaMemcpyDeviceToHost);

    printf("%d rows x %d cols\n", m.rows, m.cols);

    // column numbers
    printf("      ");
    for (int c = 0; c < m.cols; c++) printf("%8d", c);
    printf("\n");

    for (int r = 0; r < m.rows; r++) {
        printf("%4d [", r);                       // row number
        for (int c = 0; c < m.cols; c++) {
            printf("%8.3f", toPrint[r * m.cols + c]);
        }
        printf(" ]\n");
    }
    printf("\n");

    free(toPrint);
}


////////////////////////////////////////////////

__global__ void update_weights_kernel(Matrix w, float lr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.rows * w.cols) return;

    w.data[i] -= lr * w.grad[i];   // step downhill
    w.grad[i] = 0.0f;              // reset for next step
}

extern "C" void update_weights(Matrix* w, float lr) {
    int n = w->rows * w->cols;
    update_weights_kernel<<<(n + 255) / 256, 256>>>(*w, lr);
}


