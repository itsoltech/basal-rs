// Appended to Candle 0.11's mlx_gemm.metal. Only M may be partial.
// Both configurations use two threads per row. Clamp the source row
// before the reduction and discard the extra results at the store.
template <int BM>
[[kernel, max_total_threads_per_threadgroup(BM * 2)]] void mini_tail(
    device const half *x [[buffer(0)]], device const half *w [[buffer(1)]],
    device half *out [[buffer(3)]], constant GEMMParams &p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]],
    uint3 tile [[threadgroup_position_in_grid]]) {
    using G = GEMMKernel<half, half, BM, 32, 32, BM / 32, 2, false, true, true, true, float>;
    using A = typename G::loader_a_t;
    static_assert(A::n_rows == 1, "each loader must read only one row");
    const int y = (tile.y << p.swizzle_log) + (tile.x & ((1u << p.swizzle_log) - 1));
    const int x_tile = tile.x >> p.swizzle_log;
    if (y >= p.tiles_m || x_tile >= p.tiles_n) return;
    const int row = BM * y, col = 32 * x_tile;

    threadgroup half a[G::tgp_mem_size_a];
    threadgroup half b[G::tgp_mem_size_b];
    // Zero source stride leaves only the column offset in la.src. K
    // advances by 32 on every iteration independently of this stride.
    A la(x, 0, a, group, lane);
    la.src += size_t(min(row + int(la.bi), p.M - 1)) * p.lda;
    typename G::loader_b_t lb(w + size_t(col) * p.ldb, p.ldb, b, group, lane);
    typename G::mma_t mma(group, lane);
    const short height = min(BM, p.M - row);
    const short width = 32, tail = 0;
    G::template gemm_loop<true, true, true>(
        a, b, p.gemm_k_iterations_aligned, la, lb, mma, height, width, tail);
    mma.store_result_safe(out + size_t(row) * p.ldd + col, p.ldd, short2(width, height));
}

#define MINI_TAIL(M) \
    template [[host_name("mini_tail_" #M)]] [[kernel]] void mini_tail<M>( \
        device const half *, device const half *, device half *, constant GEMMParams &, uint, uint, uint3);
MINI_TAIL(32)
MINI_TAIL(64)
