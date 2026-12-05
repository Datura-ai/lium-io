// Checks the growing part size the s3fs patch adds (s3fs-growing-part-size.patch, src/s3fs_partsize.h). Built and run
// in the Dockerfile's s3fs stage, so a failure fails the image build.
#include <cassert>
#include <cstdio>

#include "s3fs_partsize.h"

static constexpr off_t MiB            = 1024LL * 1024LL;
static constexpr off_t S3_MAX_OBJECT  = 5LL * 1024LL * 1024LL * MiB;  // 5 TiB
static constexpr off_t S3_MIN_PART    = 5 * MiB;
static constexpr off_t S3_MAX_PART    = 5LL * 1024LL * MiB;
static constexpr int   S3_MAX_PARTS   = 10000;
static constexpr off_t DEFAULT_PART   = 10 * MiB;                    // s3fs multipart_size default, the one we mount with

int main()
{
    for(off_t base : {S3_MIN_PART, DEFAULT_PART, 64 * MiB}){
        // the greedy split s3fs makes of one S3_MAX_OBJECT file
        int   parts = 0;
        off_t pos   = 0;
        off_t prev  = 0;
        for(; pos < S3_MAX_OBJECT; ++parts){
            off_t part = s3fs_part_size_at(pos, base);
            assert(part >= S3_MIN_PART && part >= base);
            assert(2 * part <= S3_MAX_PART);                                 // a merged tail still fits one part
            assert(part >= prev);                                            // never shrinks
            assert(parts >= PARTS_PER_TIER || part == base);                 // the first 500 parts keep multipart_size
            prev = part;
            pos += part;
        }
        assert(parts <= S3_MAX_PARTS);
        assert(s3fs_fits_part_count(S3_MAX_OBJECT, base, S3_MAX_PARTS));
        // every file size up to 5 TiB fits; sampled every 1 GiB plus the old 10 MB x 10,000 cap and its neighbours
        for(off_t size = 0; size <= S3_MAX_OBJECT; size += 1024 * MiB){
            assert(s3fs_fits_part_count(size, base, S3_MAX_PARTS));
        }
        for(off_t size : {S3_MAX_PARTS * base - 1, S3_MAX_PARTS * base, S3_MAX_PARTS * base + 1}){
            assert(s3fs_fits_part_count(size, base, S3_MAX_PARTS));
        }
        std::printf("multipart_size %lld MiB: 5 TiB in %d parts, largest part %lld MiB\n",
                    static_cast<long long>(base / MiB), parts, static_cast<long long>(prev / MiB));
    }
    // a file of up to 500 parts splits exactly as before the patch
    for(off_t pos = 0; pos < PARTS_PER_TIER * DEFAULT_PART; pos += DEFAULT_PART){
        assert(s3fs_part_size_at(pos, DEFAULT_PART) == DEFAULT_PART);
    }
    // the refusal still refuses what S3 cannot take
    assert(!s3fs_fits_part_count(S3_MAX_PARTS * MAX_GROWN_PART_SIZE, DEFAULT_PART, S3_MAX_PARTS));
    // a multipart_size above the cap is used as set
    assert(s3fs_part_size_at(0, 3 * MAX_GROWN_PART_SIZE) == 3 * MAX_GROWN_PART_SIZE);
    std::puts("ok");
    return 0;
}
