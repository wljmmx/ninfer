#include "ops/softmax_attention/qsa/kv_stream.h"
#include "ops/softmax_attention/qsa/kv_stream_plan.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>
#include <memory>
#include <random>
#include <cstdint>

using namespace ninfer::ops::detail::qsa;
#define CK(x) do { auto e=(x); if(e!=cudaSuccess){ std::fprintf(stderr,"cuda %s\n",cudaGetErrorString(e)); return 2; } } while(0)

int main() {
    const int n_blocks = 64, n_slots = 12;
    std::vector<int32_t> page_table(n_blocks, -1), slot_block(n_slots, -1), slot_ref(n_slots, 0), slot_stamp(n_slots, 0);
    std::vector<int32_t> seen(n_blocks, 0), ctl(8, 0), miss_block(n_slots, 0), miss_slot(n_slots, 0);
    int32_t *d_pt=nullptr,*d_sb=nullptr,*d_ref=nullptr,*d_ss=nullptr,*d_seen=nullptr,*d_ctl=nullptr,*d_mb=nullptr,*d_ms=nullptr;
    CK(cudaMalloc(&d_pt, n_blocks*4)); CK(cudaMalloc(&d_sb,n_slots*4)); CK(cudaMalloc(&d_ref,n_slots*4));
    CK(cudaMalloc(&d_ss,n_slots*4)); CK(cudaMalloc(&d_seen,n_blocks*4)); CK(cudaMalloc(&d_ctl,8*4));
    CK(cudaMalloc(&d_mb,n_slots*4)); CK(cudaMalloc(&d_ms,n_slots*4));
    KvStreamPlanner cpu({n_blocks,n_slots});
    KvStreamDeviceMap map{d_pt,d_sb,d_ref,d_ss,d_seen,d_ctl,d_mb,d_ms,n_blocks,n_slots};
    CK(cudaMemcpy(d_pt,page_table.data(),n_blocks*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sb,slot_block.data(),n_slots*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ref,slot_ref.data(),n_slots*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ss,slot_stamp.data(),n_slots*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_seen,seen.data(),n_blocks*4,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ctl,ctl.data(),8*4,cudaMemcpyHostToDevice));
    auto run_step = [&](std::vector<std::vector<int32_t>> q, int stamp, bool expect_overflow) -> int {
        const int n_q=q.size(); int cap=0; for(auto&r:q) cap=std::max(cap,(int)r.size());
        std::vector<int32_t> ids(cap*n_q,0), counts(n_q,0);
        for(int qi=0;qi<n_q;++qi){ counts[qi]=q[qi].size(); for(int i=0;i<(int)q[qi].size();++i) ids[i*n_q+qi]=q[qi][i]; }
        int32_t *d_ids=nullptr,*d_cnt=nullptr; CK(cudaMalloc(&d_ids,ids.size()*4)); CK(cudaMalloc(&d_cnt,n_q*4));
        CK(cudaMemcpy(d_ids,ids.data(),ids.size()*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_cnt,counts.data(),n_q*4,cudaMemcpyHostToDevice));
        kv_stream_resolve_serial(map,d_ids,d_cnt,n_q,cap,stamp,0); CK(cudaDeviceSynchronize());
        cudaFree(d_ids); cudaFree(d_cnt);
        auto p=cpu.plan(q);
        std::vector<int32_t> hpt(n_blocks),hsb(n_slots),hss(n_slots),href(n_slots),hctl(8),hmb(n_slots),hms(n_slots);
        CK(cudaMemcpy(hpt.data(),d_pt,n_blocks*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hsb.data(),d_sb,n_slots*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hss.data(),d_ss,n_slots*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(href.data(),d_ref,n_slots*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hctl.data(),d_ctl,8*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hmb.data(),d_mb,n_slots*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hms.data(),d_ms,n_slots*4,cudaMemcpyDeviceToHost));
        assert((hctl[3]!=0)==p.overflow); assert(p.overflow==expect_overflow); assert(hctl[4]==p.hits);
        for(int b=0;b<n_blocks;++b) assert(hpt[b]==cpu.slot_of(b));
        for(int s=0;s<n_slots;++s) assert(hsb[s]==cpu.block_at(s));
        if(!p.overflow){ assert(hctl[2]==p.misses()); for(int i=0;i<p.misses();++i){ assert(hmb[i]==p.miss_blocks[i]); assert(hms[i]==p.miss_slots[i]); } }
        // compare stamp/hand against the CPU internal state indirectly through next steps (page table enough)
        return 0;
    };
    if(run_step({{0,3,7,7,9}},1,false)!=0) return 2;
    if(run_step({{0,3,7}},2,false)!=0) return 2;
    if(run_step({{1,2,4,5,6,8,10,11,12,13,14,15,16,17}},3,false)!=0) return 2;
    if(run_step({{0,1,2,3,4,5,6,7,8,9,10,11}},4,false)!=0) return 2;
    if(run_step({{0,20,21,22,23,24,25,26,27,28,29,30,31,32}},5,true)!=0) return 2;
    // round 5: pinned/mapped host 4-token block upload for the last non-overflow step.
    constexpr int kBlockBytes = 256;
    std::uint8_t* h_blocks = nullptr; std::uint8_t* d_blocks_view = nullptr; std::uint8_t* d_slots = nullptr;
    CK(cudaHostAlloc(&h_blocks, std::size_t(n_blocks) * kBlockBytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer((void**)&d_blocks_view, h_blocks, 0));
    for (int b = 0; b < n_blocks; ++b) for (int i = 0; i < kBlockBytes; ++i) h_blocks[b * kBlockBytes + i] = std::uint8_t((b * 37 + i) & 0xFF);
    CK(cudaMalloc(&d_slots, std::size_t(n_slots) * kBlockBytes));
    CK(cudaMemset(d_slots, 0xEE, std::size_t(n_slots) * kBlockBytes));
    // step with misses: blocks 40..43, slots pre-filled pattern per CPU plan
    const int stamp = 6;
    std::vector<int32_t> ids = {40, 41, 42, 43, 43}, counts = {5};
    int32_t *d_ids = nullptr, *d_cnt = nullptr;
    CK(cudaMalloc(&d_ids, 5 * 4)); CK(cudaMalloc(&d_cnt, 4));
    CK(cudaMemcpy(d_ids, ids.data(), 5 * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_cnt, counts.data(), 4, cudaMemcpyHostToDevice));
    kv_stream_resolve_serial(map, d_ids, d_cnt, 1, 5, stamp, 0);
    kv_stream_upload_missed(map, d_blocks_view, d_slots, kBlockBytes, 0);
    CK(cudaDeviceSynchronize());
    cudaFree(d_ids); cudaFree(d_cnt);
    std::vector<std::uint8_t> hts(std::size_t(n_slots) * kBlockBytes);
    std::vector<std::int32_t> hpt(n_blocks);
    CK(cudaMemcpy(hts.data(), d_slots, hts.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hpt.data(), d_pt, n_blocks * 4, cudaMemcpyDeviceToHost));
    for (int b = 40; b <= 43; ++b) {
        int slot = hpt[b]; assert(slot >= 0);
        for (int i = 0; i < kBlockBytes; ++i) assert(hts[slot * kBlockBytes + i] == std::uint8_t((b * 37 + i) & 0xFF));
    }
    cudaFreeHost(h_blocks); cudaFree(d_slots);
    // round 6: parallel upload timing at the 4-lane/10-layer worst-case block budget: 2048 distinct
    // 4-token blocks x 21,760B = 44.6MB (pinned UVA host -> device slots; one layer's K/V slice
    // per block is 2,176B, but this copies the whole all-layer 21,760B block to model the transfer).
    {
        const int nb = 2048, ns = 2048; const std::uint64_t bb = 21760;
        KvStreamHostPool pool(nb, bb);
        std::uint8_t *hpd=pool.device_view();
        CK(cudaMemset(pool.data(), 0x5A, std::size_t(nb)*bb));
        std::uint8_t *ds=nullptr; std::int32_t *pt=nullptr,*sb=nullptr,*sr=nullptr,*ss=nullptr,*seen=nullptr,*ctl=nullptr,*mb=nullptr,*ms=nullptr,*di=nullptr,*dc=nullptr;
        // Verify the CPU write view and the UVA device view share one allocation: a host write is
        // visible through the device pointer (upload parity below) and a device upload writes back.
        assert(pool.block(7)[0] == 0x5A && pool.n_blocks() == std::uint64_t(nb));
        CK(cudaMalloc(&ds,std::size_t(ns)*bb)); CK(cudaMalloc(&pt,nb*4)); CK(cudaMalloc(&sb,ns*4)); CK(cudaMalloc(&sr,ns*4)); CK(cudaMalloc(&ss,ns*4)); CK(cudaMalloc(&seen,nb*4)); CK(cudaMalloc(&ctl,8*4)); CK(cudaMalloc(&mb,ns*4)); CK(cudaMalloc(&ms,ns*4)); CK(cudaMalloc(&di,nb*4)); CK(cudaMalloc(&dc,4));
        CK(cudaMemset(pt,0xFF,nb*4)); CK(cudaMemset(sb,0xFF,ns*4)); CK(cudaMemset(sr,0,ns*4)); CK(cudaMemset(ss,0,ns*4)); CK(cudaMemset(seen,0,nb*4)); CK(cudaMemset(ctl,0,8*4));
        std::vector<std::int32_t> ids(nb); for(int i=0;i<nb;++i) ids[i]=i; int32_t cnt=nb;
        CK(cudaMemcpy(di,ids.data(),nb*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dc,&cnt,4,cudaMemcpyHostToDevice));
        KvStreamDeviceMap bm{pt,sb,sr,ss,seen,ctl,mb,ms,nb,ns};
        kv_stream_resolve_serial(bm,di,dc,1,nb,1,0);
        cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for(int i=0;i<3;++i) kv_stream_upload_missed(bm,hpd,ds,bb,0);
        CK(cudaStreamSynchronize(0));
        CK(cudaEventRecord(e0)); const int reps=20; for(int i=0;i<reps;++i) kv_stream_upload_missed(bm,hpd,ds,bb,0); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float elapsed_ms=0; CK(cudaEventElapsedTime(&elapsed_ms,e0,e1)); elapsed_ms/=reps;
        std::printf("upload 2048 blocks x 21760B: %.3f ms (%.2f GB/s)\n", elapsed_ms, (double(nb)*bb)/(elapsed_ms*1e6));
        // round 10: cost of the serial resolve planner at the same 2048-distinct-block worst case.
        CK(cudaMemset(pt,0xFF,nb*4)); CK(cudaMemset(sb,0xFF,ns*4)); CK(cudaMemset(sr,0,ns*4)); CK(cudaMemset(ss,0,ns*4)); CK(cudaMemset(seen,0,nb*4)); CK(cudaMemset(ctl,0,8*4));
        CK(cudaEventRecord(e0)); kv_stream_resolve_serial(bm,di,dc,1,nb,1,0); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float resolve_ms=0; CK(cudaEventElapsedTime(&resolve_ms,e0,e1));
        std::printf("resolve_serial 2048 distinct blocks: %.3f ms\n", resolve_ms);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(ds); cudaFree(pt); cudaFree(sb); cudaFree(sr); cudaFree(ss); cudaFree(seen); cudaFree(ctl); cudaFree(mb); cudaFree(ms); cudaFree(di); cudaFree(dc);
    }
    // round 8: RAII device state owns map arrays + slots and resets to cold state.
    {
        KvStreamDeviceState st(16, 4, 64);
        auto m = st.map();
        std::vector<std::int32_t> hpt(16), hsb(4), hctl(8);
        CK(cudaMemcpy(hpt.data(), m.page_table, 16 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hsb.data(), m.slot_block, 4 * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hctl.data(), m.ctl, 8 * 4, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 16; ++i) assert(hpt[i] == -1);
        for (int i = 0; i < 4; ++i) assert(hsb[i] == -1);
        for (int i = 0; i < 8; ++i) assert(hctl[i] == 0);
        assert(st.n_slots() == 4 && st.block_bytes() == 64 && st.slots() != nullptr);
    }
    // round 9: end-to-end per-layer step API composes device state + host pool + resolve + upload.
    {
        KvStreamDeviceState st(32, 8, 128);
        KvStreamHostPool hp(32, 128);
        for (int b = 0; b < 32; ++b) for (int i = 0; i < 128; ++i) hp.block(b)[i] = std::uint8_t((b * 13 + i) & 0xFF);
        std::vector<int32_t> ids = {2, 5, 9, 17, 3, 2}, counts = {4, 2};
        int32_t *di = nullptr, *dc = nullptr;
        CK(cudaMalloc(&di, ids.size()*4)); CK(cudaMalloc(&dc, counts.size()*4));
        CK(cudaMemcpy(di, ids.data(), ids.size()*4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dc, counts.data(), counts.size()*4, cudaMemcpyHostToDevice));
        kv_stream_resolve_step(st, hp, di, dc, 2, 4, 1, 0);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> hpt(32), hsb(8); std::vector<std::uint8_t> slots(8*128);
        CK(cudaMemcpy(hpt.data(), st.map().page_table, 32*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hsb.data(), st.map().slot_block, 8*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(slots.data(), st.slots(), slots.size(), cudaMemcpyDeviceToHost));
        for (int b : {2,5,9,17,3}) { int slot = hpt[b]; assert(slot >= 0); for (int i=0;i<128;++i) assert(slots[slot*128+i]==hp.block(b)[i]); }
        cudaFree(di); cudaFree(dc);
    }
    // round 12: realistic all-10-QSA-layer per-step budget at c=4: each layer has 2048 distinct
    // selected blocks (4 x 512) of its own 2,176B per-layer K/V slice -> 10 resolve_steps.
    {
        const int nlayers = 10, nb = 2048, ns = 2048; const std::uint64_t lb = 2176;
        std::vector<std::unique_ptr<KvStreamHostPool>> hp; std::vector<std::unique_ptr<KvStreamDeviceState>> st;
        for (int l = 0; l < nlayers; ++l) { hp.push_back(std::make_unique<KvStreamHostPool>(nb, lb)); st.push_back(std::make_unique<KvStreamDeviceState>(nb, ns, lb)); }
        std::vector<std::int32_t> ids(nb), counts = {nb};
        for (int i = 0; i < nb; ++i) ids[i] = i;
        int32_t *di=nullptr,*dc=nullptr; CK(cudaMalloc(&di,nb*4)); CK(cudaMalloc(&dc,4));
        CK(cudaMemcpy(di,ids.data(),nb*4,cudaMemcpyHostToDevice)); CK(cudaMemcpy(dc,counts.data(),4,cudaMemcpyHostToDevice));
        cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        // warm once, then reset device states (host patterns are arbitrary) and time 20 steps.
        for (int l = 0; l < nlayers; ++l) kv_stream_resolve_step(*st[l], *hp[l], di, dc, 1, nb, 1, 0);
        CK(cudaDeviceSynchronize());
        for (int l = 0; l < nlayers; ++l) st[l]->reset(nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        const int reps = 10;
        for (int r = 0; r < reps; ++r) {
            for (int l = 0; l < nlayers; ++l) st[l]->reset(nullptr);
            for (int l = 0; l < nlayers; ++l) kv_stream_resolve_step(*st[l], *hp[l], di, dc, 1, nb, r + 2, 0);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float layer_ms=0; CK(cudaEventElapsedTime(&layer_ms,e0,e1)); layer_ms/=reps;
        std::printf("10-layer 4-lane step (2048 blocks/layer x 2176B): %.3f ms\n", layer_ms);
        // round 13: grouped resolve across the 10 layers in one kernel launch (one CTA/thread per
        // layer) + per-layer uploads, same workload.
        KvStreamLayerGroup grp{};
        grp.n_layers = nlayers; grp.n_q = 1; grp.cap = nb; grp.block_bytes = lb;
        for (int l = 0; l < nlayers; ++l) {
            grp.layers[l].map = st[l]->map();
            grp.layers[l].ids = di; grp.layers[l].counts = dc;
            grp.layers[l].host_blocks_device = hp[l]->device_view();
            grp.layers[l].device_slots = st[l]->slots();
        }
        for (int l = 0; l < nlayers; ++l) st[l]->reset(nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) {
            for (int l = 0; l < nlayers; ++l) st[l]->reset(nullptr);
            for (int l = 0; l < nlayers; ++l) grp.layers[l].stamp = r + 1;
            kv_stream_resolve_layers(grp, 0);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float group_ms=0; CK(cudaEventElapsedTime(&group_ms,e0,e1)); group_ms/=reps;
        std::printf("10-layer grouped resolve+upload: %.3f ms\n", group_ms);
        // round 16: warm step — the same selection is already resident in all layers (decode steps
        // with a stable hot set): grouped resolve is all hits and upload has zero misses.
        CK(cudaEventRecord(e0));
        for (int r = 0; r < reps; ++r) {
            for (int l = 0; l < nlayers; ++l) grp.layers[l].stamp = 100 + r;
            kv_stream_resolve_layers(grp, 0);
        }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float warm_ms=0; CK(cudaEventElapsedTime(&warm_ms,e0,e1)); warm_ms/=reps;
        std::printf("10-layer grouped warm-hit step: %.3f ms\n", warm_ms);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(di); cudaFree(dc);
    }
    // round 14: grouped multi-layer path must match two independent CPU planners (different
    // selections) slot-for-slot and miss-list-for-miss-list.
    {
        KvStreamDeviceState s0(32, 8, 64), s1(32, 8, 64);
        KvStreamHostPool h0(32, 64), h1(32, 64);
        for (int b=0;b<32;++b) for(int i=0;i<64;++i){ h0.block(b)[i]=std::uint8_t((b*3+i)&0xFF); h1.block(b)[i]=std::uint8_t((b*5+i+1)&0xFF); }
        KvStreamPlanner c0({32,8}), c1({32,8});
        std::vector<std::vector<int32_t>> q0={{1,4,9,20}}, q1={{2,4,7,11,25}};
        std::int32_t *i0=nullptr,*n0=nullptr,*i1=nullptr,*n1=nullptr;
        CK(cudaMalloc(&i0,16)); CK(cudaMalloc(&n0,4)); CK(cudaMalloc(&i1,20)); CK(cudaMalloc(&n1,4));
        std::vector<int32_t> a0=q0[0], b1=q1[0]; int32_t cnt0=4, cnt1=5;
        CK(cudaMemcpy(i0,a0.data(),16,cudaMemcpyHostToDevice)); CK(cudaMemcpy(n0,&cnt0,4,cudaMemcpyHostToDevice));
        CK(cudaMemcpy(i1,b1.data(),20,cudaMemcpyHostToDevice)); CK(cudaMemcpy(n1,&cnt1,4,cudaMemcpyHostToDevice));
        KvStreamLayerGroup grp{}; grp.n_layers=2; grp.n_q=1; grp.cap=5; grp.block_bytes=64;
        grp.layers[0]={s0.map(),i0,n0,h0.device_view(),s0.slots(),1};
        grp.layers[1]={s1.map(),i1,n1,h1.device_view(),s1.slots(),1};
        kv_stream_resolve_layers(grp,0); CK(cudaDeviceSynchronize());
        auto p0=c0.plan(q0), p1=c1.plan(q1);
        std::vector<int32_t> pt0(32),pt1(32), sb0(8),sb1(8), ctl0(8),ctl1(8);
        CK(cudaMemcpy(pt0.data(),s0.map().page_table,32*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(pt1.data(),s1.map().page_table,32*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sb0.data(),s0.map().slot_block,8*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sb1.data(),s1.map().slot_block,8*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ctl0.data(),s0.map().ctl,8*4,cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ctl1.data(),s1.map().ctl,8*4,cudaMemcpyDeviceToHost));
        for(int b=0;b<32;++b){ assert(pt0[b]==c0.slot_of(b)); assert(pt1[b]==c1.slot_of(b)); }
        for(int s=0;s<8;++s){ assert(sb0[s]==c0.block_at(s)); assert(sb1[s]==c1.block_at(s)); }
        assert(ctl0[2]==p0.misses() && ctl1[2]==p1.misses());
        assert(ctl0[4]==p0.hits && ctl1[4]==p1.hits);
        cudaFree(i0);cudaFree(n0);cudaFree(i1);cudaFree(n1);
    }
    // round 15: write-path helper: device staging block -> pinned/mapped host pool block (D2H).
    {
        KvStreamHostPool hp(8, 256);
        std::uint8_t* dsrc = nullptr; CK(cudaMalloc(&dsrc, 256));
        std::vector<std::uint8_t> pat(256); for (int i=0;i<256;++i) pat[i]=std::uint8_t((i*29+7)&0xFF);
        CK(cudaMemcpy(dsrc, pat.data(), 256, cudaMemcpyHostToDevice));
        kv_stream_store_host_block(hp, 3, dsrc, 0); CK(cudaStreamSynchronize(0));
        for (int i=0;i<256;++i) assert(hp.block(3)[i]==pat[i]);
        bool outside=false; try { kv_stream_store_host_block(hp, 8, dsrc, 0); } catch (const std::out_of_range&) { outside=true; }
        assert(outside);
        cudaFree(dsrc);
    }
    // round 20: realistic churn benchmark — 10 layers, union 1135 blocks/layer, 240 new blocks per
    // step (round 18 measurements), n_slots=2048. Selection buffers for all timed steps are built
    // and copied BEFORE the timed region so the GPU event measures only resolve+upload.
    {
        const int nlayers=10, nb=4096, ns=2048, nsel=1135, nnew=240, reps=10; const std::uint64_t bb=2176;
        std::vector<std::unique_ptr<KvStreamHostPool>> hp; std::vector<std::unique_ptr<KvStreamDeviceState>> st;
        for(int l=0;l<nlayers;++l){ hp.push_back(std::make_unique<KvStreamHostPool>(nb,bb)); st.push_back(std::make_unique<KvStreamDeviceState>(nb,ns,bb)); }
        std::mt19937 rng(12345); std::vector<std::vector<std::int32_t>> cur(nlayers);
        for(int l=0;l<nlayers;++l){ cur[l].resize(nsel); for(int i=0;i<nsel;++i) cur[l][i]=i; std::shuffle(cur[l].begin(),cur[l].end(),rng); }
        std::vector<std::vector<std::vector<int32_t>>> steps(reps, std::vector<std::vector<int32_t>>(nlayers));
        for(int r=0;r<reps;++r){ for(int l=0;l<nlayers;++l){ for(int k=0;k<nnew;++k) cur[l][nsel-1-k]=(nb-1)-((r*nnew+k+l*7)%(nb-nsel)); std::shuffle(cur[l].begin(),cur[l].end(),rng); steps[r][l]=cur[l]; } }
        KvStreamLayerGroup grp{}; grp.n_layers=nlayers; grp.n_q=1; grp.cap=nsel; grp.block_bytes=bb;
        std::vector<std::vector<int32_t*>> di(reps, std::vector<int32_t*>(nlayers)); std::vector<int32_t*> dc(nlayers);
        for(int l=0;l<nlayers;++l){ int32_t c=nsel; CK(cudaMalloc(&dc[l],4)); CK(cudaMemcpy(dc[l],&c,4,cudaMemcpyHostToDevice)); }
        for(int r=0;r<reps;++r) for(int l=0;l<nlayers;++l){ CK(cudaMalloc(&di[r][l],nsel*4)); CK(cudaMemcpy(di[r][l],steps[r][l].data(),nsel*4,cudaMemcpyHostToDevice)); }
        auto bind=[&](int r){ for(int l=0;l<nlayers;++l){ grp.layers[l].map=st[l]->map(); grp.layers[l].ids=di[r][l]; grp.layers[l].counts=dc[l]; grp.layers[l].host_blocks_device=hp[l]->device_view(); grp.layers[l].device_slots=st[l]->slots(); grp.layers[l].stamp=r+1; } };
        bind(0); kv_stream_resolve_layers(grp,0); CK(cudaDeviceSynchronize());
        cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventRecord(e0));
        for(int r=1;r<reps;++r){ bind(r); kv_stream_resolve_layers(grp,0); }
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); float ms=0; CK(cudaEventElapsedTime(&ms,e0,e1)); ms/=(reps-1);
        std::printf("10-layer c4 realistic churn step (1135 sel/layer, 240 new/layer): %.3f ms\n", ms);
        for(int r=0;r<reps;++r) for(int l=0;l<nlayers;++l) cudaFree(di[r][l]);
        for(int l=0;l<nlayers;++l) cudaFree(dc[l]); cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    // round 22: exercise KvStreamHostPool at the actual Qwen4 target geometry for one layer:
    // 4 lanes x 65536 4-token blocks x 2176 B = 570,425,344 B (~544 MiB).
    {
        KvStreamHostPool big(262144, 2176);
        assert(big.n_blocks() == 262144 && big.block_bytes() == 2176);
        assert(big.bytes() == 570425344ULL);
        big.block(0)[0] = 0x11; big.block(262143)[2175] = 0x22;
        assert(big.data()[0] == 0x11 && big.block(262143)[2175] == 0x22);
        assert(big.device_view() != nullptr);
    }
    std::puts("qsa_kv_stream_resolve_serial: ok (upload parity)");
    return 0;
}
