#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>

struct chunkData {
    unsigned int length;
    char type[4];
    char* data;
    char crc[4];
};

struct stats {
    int width;
    int height; 
    int bit_depth; // (1 byte, values 1, 2, 4, 8, or 16)
    int colour_type; // (1 byte, values 0, 2, 3, 4, or 6)
};

struct BitStream {
    unsigned char *data;
    int byte_pos;      // current byte index
    int bit_pos; // bit index inside current byte (0–7)
};

struct Leaf {
    int symbol;
    int length;
    int code;
};

struct Code {
    int* symbols;
    int size;
};

struct BlockResult {
    int** data;
    int BFINAL;
};

struct FilteredImage {
    int height;
    int width;
    int colourType;
    int bitDepth;
    int bpp;
    unsigned char* filterType;
    unsigned char** data;
};

// code length code
int alphabet[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

int length_extras[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};

int length_value[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};

int distance_extras[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

int distance_value[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};

/////////////////////////////////////////////////////////////////////////
//////////////PRINTING////////////////////////////////////////////////////

void print_chunk(struct chunkData result) {
    char type_str[5];
    memcpy(type_str, result.type, 4);
    type_str[4] = '\0';  // null-terminate
    printf("Type: %s, Length: %d\n", type_str, result.length);
}

void print_stats(struct stats result) {
    printf("Image Size: %dx%d\n", result.width, result.height);
    printf("Bit Depth: %d\n", result.bit_depth);
    printf("Colour Type: %d\n", result.colour_type);
}

void print_binary(unsigned char toPrint) {
    for (int i = 7; i >= 0; i--)
        putchar((toPrint & (1 << i)) ? '1' : '0');
    printf("\n");
}

void print_int(unsigned char toPrint) {
    int value = toPrint;
    printf("%d\n", value);
}

void print_hex_int(int value) {
    printf("0x%X\n", value);
}

void print_symbols_and_codes(struct Leaf* leaf, int size) {
    for (int i = 0; i < size; i ++) {
        if (leaf[i].length == 0) {
            continue;
        }
        
        printf("Symbol: %d, ", alphabet[i]);
        for (int j = leaf[i].length-1; j >= 0; j--) {
            putchar((leaf[i].code & (1 << j)) ? '1' : '0');
        }
        printf(" = %d\n", leaf[i].code); 
    }
}

void print_IHDR(struct stats result) {
    printf("Width: %d\n", result.width);
    printf("Height: %d\n", result.height);
    printf("Bit_Depth: %d\n", result.bit_depth);
    printf("Colour-Type: %d\n", result.colour_type);
}

/////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////

char* safe_read(int fd) {

    int capacity = 1000;
    int total = 0;
    char* buffer = malloc(capacity);
    int n;
    while ((n = read(fd, buffer + total, capacity - total)) > 0) {
        total += n;
        if (total == capacity) {
            capacity *= 2;
            buffer = realloc(buffer, capacity);
        }
    }
    return buffer;
}



struct chunkData read_chunk(char* data) {
    unsigned int length = ((unsigned char)data[0] << 24) |
                      ((unsigned char)data[1] << 16) |
                      ((unsigned char)data[2] << 8)  |
                      ((unsigned char)data[3]);
    struct chunkData toFill;
    toFill.length = length;

    toFill.type[0] = data[4];
    toFill.type[1] = data[5];
    toFill.type[2] = data[6];
    toFill.type[3] = data[7];

    char* pixelData = malloc(1);
    int idx = 0;
    while (idx < toFill.length) {
        pixelData = realloc(pixelData, ++idx);
        pixelData[idx - 1] = data[idx - 1 + 8];
    }
    toFill.data = pixelData;

    toFill.crc[0] = data[8 + toFill.length];
    toFill.crc[1] = data[9 + toFill.length];
    toFill.crc[2] = data[10 + toFill.length];
    toFill.crc[3] = data[11 + toFill.length];
    return toFill;
}

struct stats read_IHDR(char* data) {

    struct stats result;
    int width = ((unsigned char)data[0] << 24) |
                      ((unsigned char)data[1] << 16) |
                      ((unsigned char)data[2] << 8)  |
                      ((unsigned char)data[3]);

    int height = ((unsigned char)data[4] << 24) |
                      ((unsigned char)data[5] << 16) |
                      ((unsigned char)data[6] << 8)  |
                      ((unsigned char)data[7]);

    int bit_depth = (unsigned char)data[8];
    int colour_type = (unsigned char)data[9];

    result.width = width;
    result.height = height;
    result.bit_depth = bit_depth;
    result.colour_type = colour_type;
    return result;
}

unsigned int read_bits(struct BitStream* stream, int n) {
    unsigned int result = 0;
    for (int i = 0; i < n; i++) {

        unsigned char byte = stream->data[stream->byte_pos];
        unsigned int bit = (byte >> stream->bit_pos) & 1; // 1 or 0

        result |= (bit << i);
        
        stream->bit_pos++;
        if (stream->bit_pos == 8) {
            stream->bit_pos = 0;
            stream->byte_pos++;
        }
    }
    return result;
}

unsigned char* join_data_stream(struct chunkData* data, int size, int* out_len) {
    int capacity = 1000;
    int used = 0;
    unsigned char* result = malloc(capacity);

    for (int i = 0; i < size; i++) {
        if (!(data[i].type[0] == 'I' && data[i].type[1] == 'D' && data[i].type[2] == 'A' && data[i].type[3] == 'T')) {
            continue;
        } 

        while (used + data[i].length > capacity) {
            capacity*=2;
            result = realloc(result, capacity);
        }

        memcpy(result + used, data[i].data, data[i].length);
        used += data[i].length;
    }
    *out_len = used;
    return result;
}


void get_codes(struct Leaf* leafs, int size /*how many symbols of alphabet used*/, int totalSize /*total no of possible lengths*/) {

    // length -> frequency
    int bl_count[totalSize];
    int next_code[totalSize];

    for (int i = 0; i < totalSize; i++) {
        bl_count[i] = 0;
        next_code[i] = 0;
    }

    for (int i = 0; i < size; i++) {
        bl_count[leafs[i].length]++;
    }
    
    bl_count[0] = 0;

    for (int bits = 1; bits < totalSize; bits++) { 
        next_code[bits] = (next_code[bits - 1] + bl_count[bits - 1]) << 1;
    }

    for (int n = 0; n < size; n++) {
        int len = leafs[n].length;
        if (len != 0) {
            leafs[n].code = next_code[len];
            next_code[len]++;
        } 
    }   
}

int reverse(int value, int length) {
    int result = 0;

    for (int i = 0; i < length; i++) {
        result |= ((value >> i) & 1) << (length-1-i);
    }
    return result;
}

struct Code match_code(struct BitStream* stream, struct Leaf* dictionary, int HCLEN, int last) {
    int current_len = 0;
    int current_code = 0;
    int symbol;
    
    while(1) {
        current_code = current_code | (read_bits(stream, 1) << current_len);
        current_len++; 

        for (int i = 0; i < 19; i++) {
            if (dictionary[i].length == current_len && reverse(dictionary[i].code, dictionary[i].length) == current_code) {  
                symbol = dictionary[i].symbol;
                goto match;
            }
        }

        if (current_len > 15) {
            printf("No Matches 1\n");        
            exit(-1);
        }
    }

    match:
    struct Code code;   
    if (symbol == 16) {
        int repeat = read_bits(stream, 2) + 3; 
        code.symbols = malloc(sizeof(int)*repeat);
        for (int i = 0; i < repeat; i++) {
            code.symbols[i] = last; 
        }
        code.size = repeat;

    } else if (symbol == 17) {
        int repeat = read_bits(stream, 3) + 3;
        code.symbols = calloc(repeat, sizeof(int));
        code.size = repeat;

    } else if (symbol == 18) {
        int repeat = read_bits(stream, 7) + 11;
        code.symbols = calloc(repeat, sizeof(int));
        code.size = repeat;
    } else {
        code.symbols = malloc(sizeof(int)); // 1 int
        code.symbols[0] = symbol;
        code.size = 1;
    }

    return code;
}

int* get_hlit_hdist_lengths(struct BitStream* stream, struct Leaf* get_length_codes, int HCLEN, int HLIT, int HDIST) {
    int noCodes = HLIT + HDIST + 258;
    int idx = 0;
    int* result = malloc((noCodes)*sizeof(int)); 
    int prev = 0;
    

    while (idx < noCodes) {
        struct Code code = match_code(stream, get_length_codes, HCLEN, prev);
        
        if (idx + code.size > noCodes) {
            printf("Overflow in HLIT decode\n");
            exit(1);
        }

        for (int i = 0; i < code.size; i++) {
            result[idx + i] = code.symbols[i];
        }

        idx += code.size;
        prev = result[idx - 1];
    }
    return result;
}

int get_code(struct BitStream* stream, struct Leaf* dictionary, int dictSize) {
    int current_len = 0;
    int current_code = 0;
    int symbol;

    while(1) {
        current_code = current_code | (read_bits(stream, 1) << current_len);
        current_len++; 

        for (int i = 0; i < dictSize; i++) {
            if (dictionary[i].length == current_len && reverse(dictionary[i].code, dictionary[i].length) == current_code) {  
                symbol = dictionary[i].symbol;
                return symbol;
            }
        }

        if (current_len > 15) {
            printf("No Matches 2.\n");        
            exit(-1);
        }
    }
}

int** read_block(struct BitStream* stream, struct Leaf* literal_length_codes, struct Leaf* distance_codes, int lengthDictSize, int distanceDictSize) {
    int** result = malloc(sizeof(int*));
    int idx = 0;

    while (1) {
        int symbol = get_code(stream, literal_length_codes, lengthDictSize);
        
        if (symbol < 256) {
            result[idx] = malloc(sizeof(int)*2);
            result[idx][0] = 0;  // 0 for literal, else 1 for <length, distance>
            result[idx][1] = symbol;
        
        } else if (symbol > 256) {
            symbol = symbol - 257; // idx for length_codes global
            int l_extra = length_extras[symbol];
            int length = length_value[symbol] + read_bits(stream, l_extra);

            symbol = get_code(stream, distance_codes, distanceDictSize);
            int d_extra = distance_extras[symbol];
            int distance = distance_value[symbol] + read_bits(stream, d_extra);

            result[idx] = malloc(sizeof(int)*3);
            result[idx][0] = 1;
            result[idx][1] = length;
            result[idx][2] = distance;
        
            //end of block when 257 so we should repeat this function
        } else {
            printf("Finished Block\n");
            fflush(stdout);
            break;
        }

        result = realloc(result, sizeof(int*)*(++idx + 1));
        result[idx] = NULL; // gets over written if loop runs again
    }
    return result;
}

// stored (uncompressed) blocks
void no_compression(struct BitStream* stream) {

    int length = read_bits(stream, 16);
    int nlength = read_bits(stream, 16); //ones complement of length not going to check

    printf("Length %d\n", length);

}

int** dynamic_huffman(struct BitStream* stream) {

    unsigned int HLIT = read_bits(stream, 5);
    unsigned int HDIST = read_bits(stream, 5);
    unsigned int HCLEN = read_bits(stream, 4);


    //HCLEN
    struct Leaf* code_for_length_and_distance_codes = malloc(sizeof(struct Leaf) * 19);
    for (int i = 0; i < 19; i++) {
        code_for_length_and_distance_codes[i].symbol = i;
        code_for_length_and_distance_codes[i].length = 0;
    }

    for (int i = 0; i < HCLEN + 4; i++) { //16 17 18 0
        int len = read_bits(stream, 3);
        code_for_length_and_distance_codes[alphabet[i]].length = len;
    }

    get_codes(code_for_length_and_distance_codes, 19, 8);

    // LENGTH AND DISTANCE (Lengths)
    int* result = get_hlit_hdist_lengths(stream, code_for_length_and_distance_codes, HCLEN, HLIT, HDIST);

    // Length Codes
    struct Leaf* length_codes = malloc(sizeof(struct Leaf) * (HLIT + 257));
    for (int i = 0; i < HLIT + 257; i++) {
        length_codes[i].symbol = i; 
        length_codes[i].length = result[i]; // this is the 0-15 lengths (not 16/17/18) as thats already reduced (this is symbol not code)
    }
    get_codes(length_codes, HLIT + 257, 16); // only 16 different lengths

    //Distance Codes
    struct Leaf* distance_codes = malloc(sizeof(struct Leaf) * (HDIST + 1));
    for (int i = HLIT + 257; i < HLIT + HDIST + 258; i++) {
        distance_codes[i - (HLIT+257)].symbol = i - (HLIT+257); 
        distance_codes[i - (HLIT+257)].length = result[i];
    }
    get_codes(distance_codes, HDIST + 1, 16); // only 16 different lengths

    // Get compressed data in
    
    read_block(stream, length_codes, distance_codes, HLIT+257, HDIST+1);
}

struct BlockResult decompress(struct BitStream* stream) {
    unsigned int BFINAL = read_bits(stream, 1);
    unsigned int BTYPE = read_bits(stream, 2);

    struct BlockResult block_data;
    block_data.BFINAL = BFINAL;

    if (BTYPE == 0) { // No compression
        no_compression(stream);

    } else if (BTYPE == 1) {
        
    } else if (BTYPE == 2) {
        block_data.data = dynamic_huffman(stream);

    } else if (BTYPE == 3) {

    }

    return block_data;
}

int transfer_data(int* dest, int** src, int destIdx) {
    int srcIdx = 0;
    while (src[srcIdx] != NULL) {
        
        if (src[srcIdx][0] == 0) {
            dest[destIdx] = src[srcIdx][1];
            destIdx++;

        } else if (src[srcIdx][0] == 1) {
            int length = src[srcIdx][1];
            int distance = src[srcIdx][2];

            for (int i = 0; i < length; i++) {
                dest[destIdx] = dest[destIdx - distance];
                destIdx++;
            }
        }
        srcIdx++;
    }
    return destIdx;
}

int modulo_arithmatic(unsigned char input1, unsigned char input2) {
    int sum = input1 + input2;

    if (sum > 255) {
        // overflow occurred for 1 byte
    }

    unsigned char output = sum % 256;
    return output;
}

unsigned char* sub_filter(struct FilteredImage image, int row) {
    
    unsigned char* line = malloc(sizeof(unsigned char) * image.width * image.bpp); 

    for (int i = 0; i < image.width * image.bpp; i++) {
        if (i - image.bpp < 0) {
            line[i] = image.data[row][i];

        } else {
            line[i] =  (unsigned char)(image.data[row][i] + line[i - image.bpp]);
        }
    }
    return line;
}

unsigned char* up_filter(struct FilteredImage image, unsigned char** rawImage, int row) {
    
    unsigned char* line = malloc(sizeof(unsigned char) * image.width * image.bpp); 

    for (int i = 0; i < image.width * image.bpp; i++) {
        if (row == 0) {
            line[i] = image.data[row][i];
        } else {
            line[i] =  (unsigned char)(image.data[row][i] + rawImage[row-1][i]) ;
        }
    }
    return line;
}

unsigned char* average_filter(struct FilteredImage image, unsigned char** rawImage, int row) {
    
    unsigned char* line = malloc(sizeof(unsigned char) * image.width * image.bpp); 

    for (int i = 0; i < image.width * image.bpp; i++) {
        if (row == 0) {
            if (i - image.bpp < 0) {
                line[i] = image.data[row][i];

            } else {
                line[i] = (unsigned char)(image.data[row][i] + line[i - image.bpp] / 2);
            }
        } else {
            if (i - image.bpp < 0) {
                line[i] = (unsigned char)(image.data[row][i] + (rawImage[row][i]) / 2);

            } else {
                line[i] = (unsigned char)(image.data[row][i] + (line[i - image.bpp] + rawImage[row][i]) / 2);
            }
        }
    }
    return line;
}

int paeth_predictor(int left, int up, int up_left) {

    int p = left + up - up_left;
    int pa = abs(p - left);
    int pb = abs(p - up);
    int pc = abs(p - up_left);

    if (pa <= pb && pa <= pc) {
        return left;
    } else if (pb <= pc) {
        return up;
    } else {
        return up_left;
    }
}

unsigned char* paeth_filter(struct FilteredImage image, unsigned char** rawImage, int row) {
    
    unsigned char* line = malloc(sizeof(unsigned char) * image.width * image.bpp); 
    for (int i = 0; i < image.width * image.bpp; i++) {
        if (row == 0) {
            if (i - image.bpp < 0) {
                line[i] = (unsigned char) (image.data[row][i] + paeth_predictor(0, 0, 0));
            } else {
                line[i] = (unsigned char)(image.data[row][i] + paeth_predictor(line[i-image.bpp], 0, 0));
            }
        } else {
            if (i - image.bpp < 0) {
                line[i] = (unsigned char)(image.data[row][i] + paeth_predictor(0, rawImage[row-1][i], 0));

            } else {
                line[i] = (unsigned char)(image.data[row][i] + paeth_predictor(line[i-image.bpp], rawImage[row-1][i], rawImage[row-1][i-image.bpp]));
            }
        }
    }
    return line;
}

unsigned char** reverse_filter(struct FilteredImage image) {

    unsigned char** rawImage = malloc(sizeof(unsigned char) * image.height);

    for (int i = 0; i < image.height; i++) { 
        if (image.filterType[i] == 0) {
            rawImage[i] = image.data[i];

        } else if (image.filterType[i] == 1) {
            rawImage[i] = sub_filter(image, i);

        } else if (image.filterType[i] == 2) {
            rawImage[i] = up_filter(image, rawImage, i);

        } else if (image.filterType[i] == 3) { // average
            rawImage[i] = average_filter(image, rawImage, i);

        }  else if (image.filterType[i] == 4) { // paeth
            rawImage[i] = paeth_filter(image, rawImage, i);
        } 
    }

    return rawImage;
}

struct FilteredImage get_filtered_image(int* dest, struct stats imageInfo) {
    struct FilteredImage image;
    image.height = imageInfo.height;
    image.width = imageInfo.width;
    image.bitDepth = imageInfo.bit_depth;
    image.colourType = imageInfo.colour_type;
    
    int depthsPerPixel;
    if (image.colourType == 2) { // This means 3 bit depths per pixel (R,G,B)
        depthsPerPixel = 3;

    } else {
        printf("Can only handle format in (R,G,B)\n");
        exit(1);
    }

    image.bpp = image.bitDepth % 8 > 0 ? (image.bitDepth / 8 + 1) * depthsPerPixel : (image.bitDepth / 8 ) * depthsPerPixel;
    image.filterType = malloc(sizeof(unsigned char)*image.height);
    image.data = malloc(sizeof(unsigned char*)*image.height);

    for (int i = 0; i < image.height; i++) {
        image.data[i] = malloc(sizeof(unsigned char)*(image.width*image.bpp));
        image.filterType[i] = (unsigned char) dest[i*image.width*image.bpp + i];

        for (int j = 0; j < image.width*image.bpp; j++) {
            image.data[i][j] = (unsigned char) dest[i*image.width*image.bpp + i + 1 + j];
        }
    }
    return image;
}

void write_image(unsigned char** image, struct FilteredImage stats) {

    int fd = open("output.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);

    if (fd == -1) {
        printf("File Failed to Open\n");
        return;
    }
    
    for (int i = 0; i < stats.height; i++) {
        for (int j = 0; j < stats.width * stats.bpp; j++) {
            dprintf(fd, "%d ", image[i][j]);  // Write int value as text
        }
        dprintf(fd, "\n"); // Newline after each row
    }
}

void get_data(char* path) {
    int fd = open(path, O_RDONLY);

    if (fd == -1) {
        printf("File Failed to Open\n");
        return;
    }

    char* buffer = safe_read(fd);

    int idx = 8; // 0-7 png std header skip this know its png

    struct chunkData* data = malloc(sizeof(struct chunkData));
    int size = 0;
    while (1) {
        data = realloc(data, sizeof(struct chunkData)*(++size));
        data[size - 1] = read_chunk(buffer + idx);    
        idx += 12 + data[size - 1].length;

        print_chunk(data[size-1]);

        if (data[size -1].type[0] == 'I' && data[size -1].type[1] == 'E' && data[size -1].type[2] == 'N' && data[size -1].type[3] == 'D') {
            break;
        }
    }

    struct stats imageInfo = read_IHDR(data[0].data);
    print_IHDR(imageInfo);
 
    int compressed_len;
    char* data_stream = join_data_stream(data, size, &compressed_len);


    struct BitStream* stream = malloc(sizeof(struct BitStream));
    stream->data = data_stream;
    stream->byte_pos = 0;
    stream->bit_pos = 0;

    //78 9c https://datatracker.ietf.org/doc/html/rfc1950#page-3 match to IHDR compression method CMF and FLG bytes
    unsigned char type[3];
    type[0] = (unsigned char)read_bits(stream, 8);
    type[1] = (unsigned char)read_bits(stream, 8);
    type[2] = '\0';

    int* dest = malloc(20000000);
    int count = 0;
    while (1) {
        struct BlockResult result = decompress(stream);
        count = transfer_data(dest, result.data, count);
        if (result.BFINAL) {
            break;
        }
    }

    printf("count: %d\n", count);
    struct FilteredImage filteredImage = get_filtered_image(dest, imageInfo);
    unsigned char** rawImage = reverse_filter(filteredImage);
    write_image(rawImage, filteredImage);
    
    printf("%dx%d\n", filteredImage.width, filteredImage.height);
}

int main(int argc, char *argv[]) {
    
    if (argc <= 1) {
        printf("Too few arguments\n");
        return -1;
    } else if (argc > 2) {
        printf("Too many arguments\n");
        return -1;
    }

    get_data(argv[1]);
    return 0;
}
 