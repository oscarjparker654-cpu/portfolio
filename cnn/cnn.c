#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct Image* multiply_element_wise(struct Image*, struct Image*);
struct Image* multiply_matrices_v2(struct Image*, struct Image*);


struct Image {
    int height;
    int width;
    int channels;
    float*** data; //[channel][height][width]
};

struct Kernel {
    int height;
    int width;
    int channels; // depth/channels per kernel
    int outChannels; // Number of kernels
    int init;
    int stride;
    struct Tensor* matrices;
    int update; // this is using in testing
};

struct Tensor {
    float*** data; //[channel][height][width]
};

/*
activation function: 0=none 1 = tanh
type: 0 = maxpool, 1 = flatten, 2 = denseLayer, 3 = conv2d, tanh = 4, MSE_LOSS = 5, Softmax = 6, input = -1

*/

struct Tree {
    struct Kernel* kernel;
    struct Image* result;
    struct Tree* prev;
    int type; //maxpool flatten conv2d ect
};



// Protocol
// 0-16 width
// 16-32 height
// 32-40 bpp

void safe_read(char* buffer, int src, size_t size) {
    size_t totalRead = 0;
    ssize_t bytes;

    while (totalRead < size) {
        bytes = read(src, buffer + totalRead, size - totalRead);
        if (bytes < 0) {
            perror("read");
            exit(1);
        } else if (bytes == 0) {
            printf("Safe Read Error: EOF reached\n");
            exit(1);
        }
        totalRead += bytes;
    }
}

struct Tree* read_file(char* path) {

    int fd = open(path, O_RDONLY);
    struct Image* image = malloc(sizeof(struct Image));
    memset(image, 0, sizeof(struct Image));
    read(fd, &image->width, 2);
    read(fd, &image->height, 2);
    read(fd, &image->channels, 1);
    
    char* temp = malloc(sizeof(unsigned char)*image->width*image->height*image->channels);

    safe_read(temp, fd, image->width*image->height*image->channels);

    image->data = malloc(sizeof(float**)*image->channels);
    
    for (int i = 0; i < image->channels; i++) {
        image->data[i] = malloc(sizeof(float*)*image->height);

        for (int j = 0; j < image->height; j++) {
            image->data[i][j] = malloc(sizeof(float)*image->width);

            for (int k = 0; k < image->width; k++) { //might not work for 16 bit 
                image->data[i][j][k] = temp[j*image->width*image->channels + k*image->channels + i];
            }
        }
    }
    struct Tree* tree = malloc(sizeof(struct Tree));
    tree->kernel = NULL;
    tree->result = image;
    tree->prev = NULL;

    return tree;
}

void print_kernel(struct Kernel* kernel) {

    for (int k = 0; k < kernel->outChannels; k++) {
        printf("Kernel %d:\n", k + 1);
        for (int i = 0; i < kernel->channels; i++) {
            printf("\tChannel %d:\n", i +1);

            for (int j = 0; j < kernel->height; j++) {
                printf("\t\t[");

                for (int z = 0; z < kernel->width; z++) {
                    printf("%f, ", kernel->matrices[k].data[i][j][z]);
                }
                printf("]\n");
            }
        }
    }
}

void print_tree_stats(struct Tree* tree) {
    printf("Width: %d\n", tree->result->width);
    printf("Height: %d\n", tree->result->height);
    printf("Channels: %d\n", tree->result->channels);
}

void print_loss(struct Tree* tree) {
    printf("Loss: %f\n", tree->result->data[0][0][0]);
}

void print_matrix(struct Image* image) {
    
    for (int c = 0; c < image->channels; c++) {
        printf("\tMatrix/Image:\n");
        for (int y = 0; y < image->height; y++) {
            printf("\t\t[");

            for (int x = 0; x < image->width; x++) {
                printf("%f, ", image->data[c][y][x]);
            }
            printf("]\n");
        }   
    }
}

// void print_kernel(struct Kernel* weights) {

//     for (int kernel = 0; kernel < weights->outChannels; kernel++) {
//         printf("")
//         for (int c = 0; c < weights->channels; c++) {

//             for (int y = 0; y < weights->height; y++) {
                
//                 for (int x = 0; x < weights->width; x++) {
                    
//                 }
//             }   
//         }
//     }
    
// }

// size is {width, height, depth}

struct Kernel* initialize_kernel(struct Kernel* kernel, int* size) {
    kernel->width = size[0];
    kernel->height = size[1];
    kernel->channels = size[2];
    kernel->outChannels = size[3];
    kernel->stride = size[4];
    kernel->matrices = malloc(sizeof(struct Tensor)*kernel->outChannels);
    kernel->init =1;
    
    for (int k = 0; k < kernel->outChannels; k++) {
        kernel->matrices[k].data = malloc(sizeof(float**)*kernel->channels);

        for (int channel = 0; channel < kernel->channels; channel++) {
            kernel->matrices[k].data[channel] = malloc(sizeof(float*)*kernel->height);

            for (int i = 0; i < kernel->height; i++) {
                kernel->matrices[k].data[channel][i] = malloc(sizeof(float)*kernel->width);

                for (int j = 0; j < kernel->width; j++) {
                    float value = (((float)rand() / RAND_MAX) * 2.0f - 1.0f) * 0.5f;
                    kernel->matrices[k].data[channel][i][j] = value;
                }
            }
        }
    }
    // print_kernel(kernel);
    return kernel;
} 

struct Tree* conv_2d(struct Tree* prev, struct Kernel* kernel, int inChannels, int outChannels, int kernelSize, int stride) {  

    if (kernel->init == 0) {
        kernel = initialize_kernel(kernel, (int[]){kernelSize,kernelSize,inChannels,outChannels, stride});
    }

    struct Image* output = malloc(sizeof(struct Image));

    struct Tree* tree = malloc(sizeof(struct Tree));
    tree->kernel = kernel;
    tree->result = output;
    tree->prev = prev;
    tree->type = 3;

    output->height = ((prev->result->height - kernel->height) / stride) + 1;  
    output->width = ((prev->result->width - kernel->width) / stride) + 1;  
    output->channels = kernel->outChannels;
    output->data = malloc(sizeof(float**)*kernel->outChannels);
    
    for (int k = 0; k < kernel->outChannels; k++) {
        output->data[k] = malloc(sizeof(float*)*output->height);
        int y_out = 0;
        while (y_out < output->height) {
            output->data[k][y_out] = malloc(sizeof(float)*output->width);
            int x_out = 0;
            while (x_out < output->width) {
                float sum = 0;
                int y = y_out * stride;  
                int x = x_out * stride;

                // dot product over all channels and kernel window
                for (int channel = 0; channel < prev->result->channels; channel++) { // (r,g,b) ect
                    for (int ky = 0; ky < kernel->height; ky++) {
                        for (int kx = 0; kx < kernel->width; kx++) {
                            sum += prev->result->data[channel][y + ky][x + kx]
                                * kernel->matrices[k].data[channel][ky][kx];
                        }
                    }
                }   
                output->data[k][y_out][x_out] = sum;
                x_out++;
            }
            y_out++;
        }
    }
    return tree;
}

// struct Image {
//     int height;
//     int width;
//     int channels;
//     float*** data; //[channel][height][width]
// };

// tanh = (e^x  - e^-x) / (e^x + e^-x)

struct Tree* tanh_activation(struct Tree* prev) {
    struct Tree* tree = malloc(sizeof(struct Tree));
    struct Image* output = malloc(sizeof(struct Image));
    tree->kernel = NULL;
    tree->result = output;
    tree->prev = prev;
    tree->type= 4;

    output->width = prev->result->width;
    output->height = prev->result->height;
    output->channels = prev->result->channels;
    output->data = malloc(sizeof(float**)*prev->result->channels);

    for (int channel = 0; channel < prev->result->channels; channel++) {
        output->data[channel] = malloc(sizeof(float*)*prev->result->height);

        for (int y = 0; y < prev->result->height; y++) {
            output->data[channel][y] = malloc(sizeof(float)*prev->result->width);
            for (int x = 0; x < prev->result->width; x++) {
                float pos = exp(prev->result->data[channel][y][x]);
                float neg = exp(-prev->result->data[channel][y][x]);
                output->data[channel][y][x] = (pos-neg) / (pos + neg);
            }
        }
    }
    return tree;
}

// struct Tree* max_pool(struct Tree* prev) {

// }

struct Tree* flatten(struct Tree* prev) {
    struct Image* image = malloc(sizeof(struct Image));
    image->width = prev->result->width * prev->result->height * prev->result->channels;
    image->height = 1;
    image->channels = 1;

    image->data = malloc(sizeof(float**));
    image->data[0] = malloc(sizeof(float*));
    image->data[0][0] = malloc(sizeof(float)*image->width);

    int idx=0;
    for (int channel = 0; channel < prev->result->channels; channel++) {

        for (int y = 0; y < prev->result->height; y++) {
            
            for (int x = 0; x < prev->result->width; x++) {
                image->data[0][0][idx++] = prev->result->data[channel][y][x];
            }
        }
    }
    
    struct Tree* tree = malloc(sizeof(struct Tree));
    tree->kernel = NULL;
    tree->result = image;
    tree->prev = prev;
    tree->type = 1; // type means flatten
    return tree;
}

//Image is Matrix here

struct Image* multiply_matrices(struct Image* layer, struct Kernel* weights) {

    struct Image* result = malloc(sizeof(struct Image));
    result->width = weights->width;
    result->height = layer->height; // should always be 1, but we can handle it if not
    result->channels = 1;
    
    result->data = malloc(sizeof(float**));
    result->data[0] = malloc(sizeof(float*)*result->height);

    for (int i = 0; i < result->height; i++) {
        result->data[0][i] = malloc(sizeof(float)*result->width);
    }

    for (int z = 0 ; z < layer->height; z++) {

        for (int x = 0 ; x < weights->width; x++) {
            float sum = 0;

            for (int y = 0 ; y < weights->height; y++) {
                sum += layer->data[0][z][y]*weights->matrices[0].data[0][y][x];
            }
            // printf("%d\n", z);
            result->data[0][z][x] = sum;
        }
    }
    return result;
}

//I use kernel for weights perfectyl fine to do
struct Tree* dense_layer(struct Tree* prev, struct Kernel* weights, int outSize) {
    
    if (weights->init == 0) {
        weights = initialize_kernel(weights, (int[]){outSize, prev->result->width, 1, 1, 1}); // [width, height, in, out, stride=1]
    }
    struct Tree* tree = malloc(sizeof(struct Tree));
    tree->kernel = weights;
    tree->result = multiply_matrices(prev->result, weights);
    tree->prev = prev;
    tree->type = 2;
    
    return tree;
}

struct Tree* mse_loss(struct Tree* prev, struct Image* trueValue) {

    struct Tree* tree = malloc(sizeof(struct Tree));
    struct Image* image = malloc(sizeof(struct Image));
    image->height = 1;
    image->width = 1;
    image->channels = 1;

    if (trueValue->width != prev->result->width) {
        printf("Widths/size of final layer don't match\n");
        exit(1);
    }

    float sum = 0;

    for (int i = 0; i < prev->result->width; i++) {
        sum += powf(trueValue->data[0][0][i]-prev->result->data[0][0][i],2);
    }

    sum /= prev->result->width;

    image->data = malloc(sizeof(float**));
    image->data[0] = malloc(sizeof(float*));
    image->data[0][0] = malloc(sizeof(float));
    image->data[0][0][0] = sum;

    tree->result = image;
    tree->kernel = NULL;
    tree->prev = prev;
    tree->type = 5; //4 represents MSE_LOSS
    
    return tree;
}

// struct Tree* max_pool(struct Tree* prev, int poolHeight, int poolWidth, int stride) {

//     struct Image* output = malloc(sizeof(struct Image));
//     struct Tree* tree = malloc(sizeof(struct Tree));
//     tree->kernel = NULL;
//     tree->result = output;
//     tree->prev = prev;
//     tree->type = 0; 

//     output->height = prev->result->height - kernel->height + 1;  // shrinks without padding
//     output->width = prev->result->width - kernel->width + 1;
//     output->channels = kernel->outChannels;
//     output->data = malloc(sizeof(float**)*kernel->outChannels);
    
//     for (int k = 0; k < kernel->outChannels; k++) {
//         output->data[k] = malloc(sizeof(float*)*output->height);
//         int y = 0;
//         while (y < output->height) {
//             output->data[k][y] = malloc(sizeof(float)*output->width);
//             int x = 0;
//             while (x < output->width) {
//                 float sum = 0;
//                 // dot product over all channels and kernel window
//                 for (int channel = 0; channel < prev->result->channels; channel++) { // (r,g,b) ect
//                     for (int ky = 0; ky < kernel->height; ky++) {
//                         for (int kx = 0; kx < kernel->width; kx++) {
//                             sum += prev->result->data[channel][y + ky][x + kx]
//                                 * kernel->matrices[k].data[channel][ky][kx];
//                         }
//                     }
//                 }
//                 output->data[k][y][x] = sum;
//                 x++;
//             }
//             y++;
//         }
//     }
//     return tree;
// }

struct Tree* softmax(struct Tree* prev) {
    struct Tree* tree = malloc(sizeof(struct Tree));
    struct Image* image = malloc(sizeof(struct Image));
    
    tree->result = image;
    tree->kernel = NULL;
    tree->type = 6;
    tree->prev = prev;

    image->height = 1;
    image->width = prev->result->width;
    image->channels = 1;
    image->data = malloc(sizeof(float**));
    image->data[0] = malloc(sizeof(float*));
    image->data[0][0] = malloc(sizeof(float)*image->width);

    float max = 0;
    for (int i = 0; i < prev->result->width; i++) {
        if (prev->result->data[0][0][i] > max) {
            max = prev->result->data[0][0][i];
        }
    }

    float sum = 0;
    
    for (int i = 0; i < prev->result->width; i++) {
        sum += exp(prev->result->data[0][0][i] - max);
    }

    for (int i = 0; i < prev->result->width; i++) {
        image->data[0][0][i] = exp(prev->result->data[0][0][i] - max) / sum;
    }

    return tree;
}

struct Image* un_flatten(struct Tree* tree, struct Image* upstreamGradient) {
    struct Image* derivative = malloc(sizeof(struct Image));
    derivative->height = tree->prev->result->height;
    derivative->width = tree->prev->result->width; //tanh is 1 to 1 function so prev>result->width = upstream->width
    derivative->channels = tree->prev->result->channels;

    derivative->data = malloc(sizeof(float**)*derivative->channels);
    int idx = 0;
    
    for (int c = 0; c < derivative->channels; c++) {
        derivative->data[c] = malloc(sizeof(float*)*derivative->height);
        for (int y = 0; y < derivative->height; y++) {
            derivative->data[c][y] = malloc(sizeof(float)*derivative->width);

            for (int x = 0; x < derivative->width; x++) {
                derivative->data[c][y][x] = upstreamGradient->data[0][0][idx++];
            }
        }
    }
    return derivative; 
}

struct Image* mse_loss_derivative(struct Tree* tree, struct Image* trueValue) {
    
    struct Image* derivative = malloc(sizeof(struct Image));
    derivative->height = 1; // hard set this to 1 as it should be 1D always flattened, pytorch prob flattens automatically
    derivative->width = tree->prev->result->width;
    derivative->channels = 1;

    derivative->data = malloc(sizeof(float**));
    derivative->data[0] = malloc(sizeof(float*));
    derivative->data[0][0] = malloc(sizeof(float)*tree->prev->result->width);

    for (int x = 0; x < derivative->width; x++) {
        derivative->data[0][0][x] = 2*(tree->prev->result->data[0][0][x] - trueValue->data[0][0][x]) / derivative->width;
    }

    return derivative; 
}

struct Image* tanh_activation_derivative(struct Tree* tree, struct Image* upstreamGradient) {
    struct Image* derivative = malloc(sizeof(struct Image));
    derivative->height = 1; // hard set this to 1 as it should be 1D always flattened, pytorch prob flattens automatically
    derivative->width = upstreamGradient->width; //tanh is 1 to 1 function so prev>result->width = upstream->width
    derivative->channels = 1;

    derivative->data = malloc(sizeof(float**));
    derivative->data[0] = malloc(sizeof(float*)*derivative->height);

    for (int y = 0; y < derivative->height; y++) {
        derivative->data[0][y] = malloc(sizeof(float)*derivative->width);

        for (int i = 0; i < derivative->width; i++) {
            float value = 1 - tree->result->data[0][y][i]*tree->result->data[0][y][i];
            derivative->data[0][0][i] = value;
        }
    }

    struct Image* result = multiply_element_wise(derivative, upstreamGradient);
    return result; 
}

struct Image* softmax_derivative(struct Tree* tree, struct Image* upstreamGradient) {
    struct Image* jacob = malloc(sizeof(struct Image));
    jacob->height = upstreamGradient->width; 
    jacob->width = upstreamGradient->width; 
    jacob->channels = 1;

    jacob->data = malloc(sizeof(float**));
    jacob->data[0] = malloc(sizeof(float*)*jacob->height);

    for (int i = 0; i < jacob->height; i++) {
        jacob->data[0][i] = malloc(sizeof(float)*jacob->width);
    }

    float sum = 0;

    for (int i = 0; i < tree->prev->result->width; i++) {
        sum += exp(tree->prev->result->data[0][0][i]);
    }

    for (int y = 0; y < jacob->height; y++) {
        float sY = exp(tree->prev->result->data[0][0][y]) / sum;

        for (int x = 0; x < jacob->width; x++) {
            if (x == y) {
                jacob->data[0][y][x] = sY*(1-sY);
            } else {
                float sX = exp(tree->prev->result->data[0][0][x]) / sum;
                jacob->data[0][y][x] = -sY*sX;
            }
        }
    }

    struct Image* result = multiply_matrices_v2(upstreamGradient, jacob);
    return result; 
}

//Just handles 2D matrices not 3D
struct Image* transpose(struct Image* input) {
    struct Image* result = malloc(sizeof(struct Image));
    result->height = input->width;
    result->width = input->height;
    result->channels = 1;
    result->data = malloc(sizeof(float**));
    result->data[0] = malloc(sizeof(float*)*result->height);

    for (int y = 0; y < result->height; y++) {
        result->data[0][y] = malloc(sizeof(float)*result->width);
        
        for (int x = 0; x < result->width; x++) {
            result->data[0][y][x] = input->data[0][x][y];
            
        }
    }
    return result;
}

struct Image* multiply_matrices_v2(struct Image* input1, struct Image* input2) {
    struct Image* result = malloc(sizeof(struct Image));

    result->height = input1->height;
    result->width = input2->width;
    result->channels = 1;

    result->data = malloc(sizeof(float**));
    result->data[0] = malloc(sizeof(float*)*result->height);

    for (int y = 0; y < result->height;y++) {
        result->data[0][y] = malloc(sizeof(float)*result->width);
    }

    for (int z = 0; z < input1->height; z++) {
        
        for (int x = 0; x < input2->width; x++) {
            float sum = 0;
            for (int y = 0; y < input1->width; y++) {
                sum += input1->data[0][z][y] * input2->data[0][y][x];
            }
            result->data[0][z][x] = sum;
        }
    }
    return result;
}

struct Image* multiply_element_wise(struct Image* input1, struct Image* input2) {
    struct Image* result = malloc(sizeof(struct Image));

    result->height = 1; // should I allow on 2D/3D(with channels?)
    result->width = input1->width;
    result->channels = 1;

    result->data = malloc(sizeof(float**));
    result->data[0] = malloc(sizeof(float*));

    for (int y = 0; y < result->height; y++) {
        result->data[0][y] = malloc(sizeof(float)*result->width);

        for (int x = 0; x < result->width; x++) {
            result->data[0][y][x] = input1->data[0][y][x] * input2->data[0][y][x];
           
        }
    }

    return result;
}

struct Image* dense_layer_weight_derivative(struct Tree* tree, struct Image* layerDerivative) {
    
    //might have to do saftety check here later
    struct Image* transposedLayer = transpose(tree->prev->result);
    struct Image* weightDerivative = multiply_matrices_v2(transposedLayer, layerDerivative);
    return  weightDerivative;
}

struct Image* dense_layer_layer_layer_derivative(struct Tree* tree, struct Image* upstreamGradient) {
    
    //might have to do saftety check here later
    struct Image* transposedLayer = transpose(tree->prev->result);
    struct Image* weightDerivative = multiply_matrices_v2(transposedLayer, layerDerivative);
    return  weightDerivative;
}

struct Image** conv_2d_weight_derivative(struct Tree* tree, struct Image* upstreamGradient) {
    struct Image* derivative = malloc(sizeof(struct Image));
 
    derivative->width = tree->kernel->width * tree->kernel->height; // << this is how many weights we have per kernel channel
    derivative->height = tree->result->height*tree->result->width; // << How many things a weight flows through
    derivative->channels = tree->kernel->channels;
    derivative->data = malloc(sizeof(float**)*derivative->channels);
 
    for (int c = 0; c < derivative->channels; c++) {
        derivative->data[c] = malloc(sizeof(float*)*derivative->height);
        for (int y = 0; y < derivative->height; y++) {
            derivative->data[c][y] = calloc(1, sizeof(float)*derivative->width);
        }
    }

    int dx = 0;
    for (int ky = 0; ky < tree->kernel->height; ky++) {
        for (int kx = 0; kx < tree->kernel->width; kx++) {
            for (int c = 0; c < tree->kernel->channels; c++) { //how many channels per kernel
                int y_out = 0;
                int dy = 0;

                while (y_out < tree->result->height) {
                    int x_out = 0;

                    while (x_out < tree->result->width) { 
                        int y = y_out * tree->kernel->stride;  
                        int x = x_out * tree->kernel->stride;

                        derivative->data[c][dy][dx] = tree->prev->result->data[c][y+ky][x+kx]; 
                        // printf("c=%d, y+ky=%d, x+kx=%d, sum=%f\n",c, y+ky,x+kx, derivative->data[c][dy][dx]);
                        dy++;
                        x_out++;
                    }
                    y_out++;
                }
            }
            dx++;
        }
    }

    struct Image** weightDerivatives = malloc(sizeof(struct Image*)*upstreamGradient->channels);

    for (int kernel = 0; kernel < tree->kernel->outChannels; kernel++) { // or tree->kernel->outChannels
        weightDerivatives[kernel] = malloc(sizeof(struct Image));
        weightDerivatives[kernel]->height = tree->kernel->height;
        weightDerivatives[kernel]->width = tree->kernel->width;
        weightDerivatives[kernel]->channels = tree->kernel->channels;
        weightDerivatives[kernel]->data = malloc(sizeof(float**)*weightDerivatives[kernel]->channels);

        for (int c = 0; c < tree->kernel->channels; c++) {
            weightDerivatives[kernel]->data[c] = malloc(sizeof(float*)*tree->kernel->height);

            for (int y = 0; y < derivative->height; y++) {
                weightDerivatives[kernel]->data[c][y] = calloc(1, sizeof(float)*tree->kernel->width);
            }
        }
    }
    
    for (int channel = 0; channel < upstreamGradient->channels; channel++) {

        for (int dc = 0; dc < derivative->channels; dc++) {
            int idx = 0;

            for (int x = 0; x < derivative->width; x++) {
                float sum = 0;
                int gradIdx = 0;

                for (int y = 0; y < derivative->height; y++) {
                    int grad_x = gradIdx % upstreamGradient->width;   
                    int grad_y = gradIdx / upstreamGradient->height;
                    // printf("y: %d, x: %d, value: %f\n", y, x, derivative->data[dc][y][x]);
                    sum += derivative->data[dc][y][x] * upstreamGradient->data[channel][grad_y][grad_x];
                    gradIdx++;
                }
                weightDerivatives[channel]->data[dc][idx / tree->kernel->height][idx % tree->kernel->width] = sum;
                idx++;
            } 
        }
    }

    // printf("%dx%dx%d\n", weightDerivatives[0]->height, weightDerivatives[0]->width, weightDerivatives[0]->channels);
    // print_matrix(derivative);
    // exit(0);
    return weightDerivatives;
}

struct Image* conv_2d_layer_derivative(struct Tree* tree, struct Image* upstreamGradient) {

    struct Image* derivative = malloc(sizeof(struct Image));

    derivative->width = tree->prev->result->width;
    derivative->height = tree->prev->result->height; 
    derivative->channels = tree->prev->result->channels;
    derivative->data = malloc(sizeof(float**)*derivative->channels);
 
    for (int c = 0; c < derivative->channels; c++) {
        derivative->data[c] = malloc(sizeof(float*)*derivative->height);
        for (int y = 0; y < derivative->height; y++) {
            derivative->data[c][y] = calloc(1, sizeof(float)*derivative->width);
        }
    }

    for (int k = 0; k < tree->kernel->outChannels; k++) {
        for (int kc = 0; kc < tree->kernel->channels; kc++) {
            for (int ky = 0; ky < tree->kernel->height; ky++) {
                for (int kx = 0; kx < tree->kernel->width; kx++) {
                    int y = 0;
                    while (y < tree->result->height) {
                        int x = 0;
                        while (x < tree->result->width) { //crazy amount going in this step...., think its right very hard to tell
                            derivative->data[kc][y + ky][x + kx] += tree->kernel->matrices[k].data[kc][ky][kx] * upstreamGradient->data[k][y][x]; \
                            x++;
                        }
                        y++;
                    }
                }
            }
        }
    }

    // print_matrix(derivative);
    // exit(0);
    return derivative;
}

void update_weights(struct Kernel* weights, struct Image* derivative, float lr) {
    
    for (int y = 0; y < weights->height; y++) {
        for (int x = 0; x < weights->width; x++) {
            weights->matrices[0].data[0][y][x] = weights->matrices[0].data[0][y][x] - lr*derivative->data[0][y][x]; //matries weird here 4 dimensions??
        }
    }   
}

void update_cnn_weights(struct Kernel* weights, struct Image** derivative, float lr) {
    if (weights->update == 1) {
        for (int kernel = 0; kernel < weights->outChannels; kernel++) {

            for (int c = 0; c < weights->channels; c++) {

                for (int y = 0; y < weights->height; y++) {
                    
                    for (int x = 0; x < weights->width; x++) {
                        weights->matrices[kernel].data[c][y][x] = weights->matrices[kernel].data[c][y][x] - lr * derivative[kernel]->data[c][y][x]; //matries weird here 4 dimensions??
                    }
                }   
            }
        }
    }
}   

//when doing this work backwards, just test one set of weights minimizing each time.
void back_propagate(struct Tree* tree, struct Image* upstreamGradient, float lr) { //true Value bad name? only trevalue first call

    //UNFLATTEN
    if (tree->type == 1) {
        // printf("Unflattened\n");
        struct Image* derivative = un_flatten(tree, upstreamGradient);
        back_propagate(tree->prev, derivative, lr);
    
    //DENSE LAYER
    } else if (tree->type == 2) {
        struct Image* derivative = dense_layer_weight_derivative(tree, upstreamGradient);
        struct Image* layer = dense_layer_layer_derivative(tree, upstreamGradient);
        update_weights(tree->kernel, derivative, lr);

        back_propagate(tree->prev, derivative, lr); // this is wrong should be derivative of layer, this is derivative of weights
    
    //CONV LAYER
    } else if (tree->type == 3) {
        // printf("At the conv2d tree!!!\n");
        struct Image* layerDerivative = conv_2d_layer_derivative(tree, upstreamGradient); //order matters here 
        struct Image** weightDerivatives = conv_2d_weight_derivative(tree, upstreamGradient);
        update_cnn_weights(tree->kernel, weightDerivatives, lr);
        back_propagate(tree->prev, layerDerivative, lr);
        
    //TANH ACTIVATION
    } else if (tree->type == 4) {
        printf("tanh derivative computed\n");
        struct Image* derivative = tanh_activation_derivative(tree, upstreamGradient);
        back_propagate(tree->prev, derivative, lr);

    //MSE_LOSS    
    } else if (tree->type == 5) {
        // printf("MSE derivative computed\n");
        struct Image* derivative = mse_loss_derivative(tree, upstreamGradient);
        back_propagate(tree->prev, derivative, lr);

    } else if (tree->type == 6) {
        printf("softmax derivative computed\n");
        struct Image* derivative = softmax_derivative(tree, upstreamGradient);
        back_propagate(tree->prev, derivative, lr);
    }
}

struct Tree* get_input() {
    struct Image* image = malloc(sizeof(struct Image));
    image->height = 8;
    image->channels = 3;
    image->width = 8;
    image->data = malloc(sizeof(float**)*image->channels);
    
    float v = 0;
    for (int c = 0; c < image->channels; c++) {
        image->data[c] = malloc(sizeof(float*)*image->height);
        for (int y = 0; y < image->height; y++) {
            image->data[c][y] = malloc(sizeof(float)*image->width);

            for (int x = 0; x < image->width; x++) {
                image->data[c][y][x] = v;
                v += 0.25;
            }
        }
    }

    struct Tree* tree = malloc(sizeof(struct Tree));
    tree->kernel = NULL;
    tree->result = image;
    tree->prev = NULL;
    tree->type = -1;

    return tree;
}

struct Image* get_true_value(int size) {
    struct Image* image = malloc(sizeof(struct Image));
    image->height = 1;
    image->channels = 1;
    image->width = size;
    image->data = malloc(sizeof(float**));
    image->data[0] = malloc(sizeof(float*));
    image->data[0][0] = malloc(sizeof(float)*image->width);

    for (int i = 0; i < image->width; i++) {
        image->data[0][0][i] = (float)i;
    }
    return image;
}

int main() {

    struct Tree* input = get_input();
    struct Image* trueValue = get_true_value(8); // TODO maybe connect all read_file to return a input and trueValue

    struct Kernel* weights1 = malloc(sizeof(struct Kernel));
    weights1->init = 0;
    weights1->update = 1;

    struct Kernel* weights2 = malloc(sizeof(struct Kernel));
    weights2->init = 0;
    weights2->update = 1;

    print_matrix(input->result);

    for (int i = 0; i < 1; i++) {
        // struct Tree* layer1 = conv_2d(input, weights1, 3, 5, 5, 1); //in out size(h,w) stride
        // struct Tree* layer2 = conv_2d(layer1, weights2, 5, 2, 3, 1);

        // struct Tree* flat = flatten(layer2);
        // struct act = tanh_activation(flat);
        // print_tree_stats(flat);
        // print_matrix(flat->result);
        // // exit(0);

        // struct Tree* loss = mse_loss(flat, trueValue);
        // print_matrix(loss->result);
        // back_propagate(loss, trueValue, 0.00000015);



    }

    print_matrix(trueValue);

    return 0;
}