# PNG decoder in C

A PNG decoder written from scratch in C, with no image or compression libraries. It reads the PNG chunks, decompresses the image data with its own DEFLATE (zlib) implementation, undoes the PNG row filters and writes out the raw pixels.

## What it implements

- PNG chunk parsing (IHDR, IDAT, IEND) and joining of the IDAT data stream
- A bit reader for the DEFLATE bit stream
- DEFLATE decompression (RFC 1951): stored, fixed and dynamic Huffman blocks
  - building canonical Huffman codes from code lengths
  - the code-length alphabet (symbols 16, 17, 18 for repeats)
  - length / distance back-references
- PNG filter reversal: None, Sub, Up, Average and Paeth
- RGB output, 8 bits per channel

## Build and run

```
make
./png image.png
```

This writes the decoded pixels to `output.txt` (one image row per line, as `R G B R G B ...`). To view the result:

```
python displayImage.py output.txt
```

## Limitations

Written as a learning project: it handles common 8-bit RGB PNGs, but not every colour type, bit depth or interlaced images, and it has not been tested widely.
