// Each CUDA block decodes one bitshuffle block of up to 2048 floats.
__device__ unsigned be32(const unsigned char* p) {
    return (unsigned(p[0]) << 24) | (unsigned(p[1]) << 16) |
           (unsigned(p[2]) << 8) | unsigned(p[3]);
}

__device__ bool unpack_lz4(const unsigned char* p, const unsigned char* end,
                           unsigned char* dst, int capacity) {
    int out = 0;
    while (p < end) {
        unsigned token = *p++;
        int lit = token >> 4;
        if (lit == 15) {
            unsigned v;
            do {
                if (p == end || lit > capacity) return false;
                v = *p++;
                lit += v;
            } while (v == 255);
        }
        if (lit > end - p || lit > capacity - out) return false;
        for (int i = 0; i < lit; ++i) dst[out++] = *p++;
        if (p == end) return out == capacity;
        if (end - p < 2) return false;
        int distance = p[0] | (p[1] << 8);
        p += 2;
        if (distance == 0 || distance > out) return false;
        int len = (token & 15) + 4;
        if ((token & 15) == 15) {
            unsigned v;
            do {
                if (p == end || len > capacity) return false;
                v = *p++;
                len += v;
            } while (v == 255);
        }
        if (len > capacity - out) return false;
        for (int i = 0; i < len; ++i, ++out) dst[out] = dst[out - distance];
    }
    return false; // LZ4's final sequence must end with literals.
}

template<unsigned row_elements>
__device__ __forceinline__ void decode_row(const unsigned char* data, const int* offsets,
                                           unsigned* pixels, int* invalid_row) {
    __shared__ unsigned char decoded[8192];
    __shared__ int ok;
    unsigned row = blockIdx.y, block = blockIdx.x;
    unsigned tail = row_elements % 8;
    constexpr unsigned partial = (row_elements % 2048) - (row_elements % 8);
    constexpr unsigned last_block = (row_elements - row_elements % 8 - 1) / 2048;
    unsigned elements = partial && block == last_block ? partial : 2048;
    unsigned* dst = pixels + (unsigned long long)row * row_elements + block * 2048;
    if (threadIdx.x == 0) {
        const unsigned char* p = data + offsets[row];
        const unsigned char* end = data + offsets[row + 1];
        ok = 0;
        if (end - p >= 12 && be32(p) == 0 && be32(p + 4) == row_elements * 4 && be32(p + 8) == 8192) {
            p += 12;
            for (unsigned j = 0; j <= block && end - p >= 4; ++j) {
                unsigned size = be32(p);
                p += 4;
                if (size > end - p) break;
                if (j == block) {
                    const bool last = block == last_block;
                    ok = (!last || end - (p + size) == tail * 4)
                         && unpack_lz4(p, p + size, decoded, elements * 4);
                    // Bitshuffle stores the final 0..7 floats verbatim after the last LZ4 block.
                    if (ok && last) {
                        unsigned char* tail_dst = reinterpret_cast<unsigned char*>(dst + elements);
                        for (unsigned i = 0; i < tail * 4; ++i) tail_dst[i] = p[size + i];
                    }
                    break;
                }
                p += size;
            }
        }
        if (!ok) atomicMax(invalid_row, int(row + 1));
    }
    __syncthreads();
    if (!ok) return;
    for (unsigned i = threadIdx.x; i < elements; i += blockDim.x) {
        unsigned value = 0;
        for (unsigned bit = 0; bit < 32; ++bit)
            value |= ((unsigned(decoded[bit * (elements / 8) + i / 8]) >> (i % 8)) & 1u) << bit;
        dst[i] = value;
    }
}

extern "C" __global__ void decode_images(const unsigned char* data, const int* offsets,
                                         unsigned* pixels, int* invalid_row) {
    decode_row<5 * 64 * 64>(data, offsets, pixels, invalid_row);
}

extern "C" __global__ void decode_images_127(const unsigned char* data, const int* offsets,
                                             unsigned* pixels, int* invalid_row) {
    decode_row<5 * 127 * 127>(data, offsets, pixels, invalid_row);
}
