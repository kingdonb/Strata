// engine/src/cascade3/metal/c3_metal_bridge.mm - the Objective-C++ side of c3_metal_bridge.hpp:
// the device, the run-time compiled kernel library, the pipelines, the shared buffers and the
// one-command-buffer run.  Compiled with ARC; the handles the header exposes as void* are
// kept alive by the context's own arrays, so a C3MetalBuffer / C3MetalKernel is a plain
// value a caller may copy.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "c3_metal_bridge.hpp"

#include <cstdio>
#include <cstdlib>
#include <unistd.h>

// The kernel source, embedded by the build (metal/CMakeLists.txt writes c3_metal_msl.inc
// from c3_metal.metal as one raw string literal).
static const char kC3MetalEmbeddedSource[] =
#include "c3_metal_msl.inc"
    ;

namespace strata::cascade3::metal {

struct C3MetalContext::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    std::string origin;
    NSMutableArray<id<MTLComputePipelineState>>* pipelines = [NSMutableArray array];
    NSMutableSet<id<MTLBuffer>>* buffers = [NSMutableSet set];
};

C3MetalContext::C3MetalContext() : impl_(new Impl) {}

C3MetalContext::~C3MetalContext() { delete impl_; }

bool C3MetalContext::init(std::string& err) {
    err.clear();
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            // A process with no window server connection can get nil from the default-device
            // call while a device exists; the device list is the second look.
            NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
            if (all.count > 0) dev = all[0];
        }
        if (dev == nil) {
            err = "no Metal device on this machine";
            return false;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (queue == nil) {
            err = "the Metal device gave no command queue";
            return false;
        }
        impl_->dev = dev;
        impl_->queue = queue;
    }
    return true;
}

std::string C3MetalContext::device_name() const {
    if (impl_->dev == nil) return "";
    return std::string([[impl_->dev name] UTF8String]);
}

bool C3MetalContext::compile_source(const std::string& msl, std::string& err) {
    err.clear();
    if (impl_->dev == nil) {
        err = "compile before init";
        return false;
    }
    @autoreleasepool {
        MTLCompileOptions* o = [MTLCompileOptions new];
        // Safe math: no reassociation, NaN and infinity honoured.  The kernels write the
        // contractions they want as explicit fma.
        if (@available(macOS 15.0, *)) {
            o.mathMode = MTLMathModeSafe;
            // exp / log / sqrt from metal::precise: the softmax, the softplus and the norms
            // are held to the CPU references' libm.
            o.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            o.fastMathEnabled = NO;  // the pre-macOS 15 spelling of the same switch
#pragma clang diagnostic pop
        }
        NSError* nserr = nil;
        NSString* src = [[NSString alloc] initWithBytes:msl.data() length:msl.size() encoding:NSUTF8StringEncoding];
        if (src == nil) {
            err = "the kernel source is not UTF-8";
            return false;
        }
        id<MTLLibrary> lib = [impl_->dev newLibraryWithSource:src options:o error:&nserr];
        if (lib == nil) {
            err = "the kernel library did not compile: ";
            err += nserr ? [[nserr localizedDescription] UTF8String] : "unknown error";
            return false;
        }
        impl_->lib = lib;
        impl_->origin = "source given by the caller, compiled at run time";
    }
    return true;
}

bool C3MetalContext::load_metallib(const std::string& path, std::string& err) {
    err.clear();
    if (impl_->dev == nil) {
        err = "load before init";
        return false;
    }
    @autoreleasepool {
        NSError* nserr = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        id<MTLLibrary> lib = [impl_->dev newLibraryWithURL:url error:&nserr];
        if (lib == nil) {
            err = "the metallib " + path + " did not load: ";
            err += nserr ? [[nserr localizedDescription] UTF8String] : "unknown error";
            return false;
        }
        impl_->lib = lib;
        impl_->origin = "metallib " + path + " (compiled offline)";
    }
    return true;
}

std::string C3MetalContext::library_origin() const { return impl_->origin; }

bool C3MetalContext::compile_default(std::string& err) {
    if (const char* path = std::getenv("STRATA_C3_METAL_KERNELS"); path != nullptr && *path != '\0') {
        std::FILE* f = std::fopen(path, "rb");
        if (f == nullptr) {
            err = std::string("STRATA_C3_METAL_KERNELS: cannot read ") + path;
            return false;
        }
        std::string src;
        char buf[65536];
        size_t got = 0;
        while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) src.append(buf, got);
        std::fclose(f);
        if (!compile_source(src, err)) return false;
        impl_->origin = std::string("source file ") + path + ", compiled at run time";
        return true;
    }
    if (const char* lib = std::getenv("STRATA_C3_METAL_LIB"); lib != nullptr && *lib != '\0')
        return load_metallib(lib, err);
    if (!compile_source(std::string(kC3MetalEmbeddedSource, sizeof kC3MetalEmbeddedSource - 1), err)) return false;
    impl_->origin = "embedded source, compiled at run time";
    return true;
}

bool C3MetalContext::kernel(const std::string& fn, C3MetalKernel& out, std::string& err) {
    err.clear();
    if (impl_->lib == nil) {
        err = "kernel '" + fn + "': no compiled library";
        return false;
    }
    @autoreleasepool {
        id<MTLFunction> f = [impl_->lib newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()]];
        if (f == nil) {
            err = "kernel '" + fn + "' is not in the compiled library";
            return false;
        }
        NSError* nserr = nil;
        MTLComputePipelineReflection* refl = nil;
        id<MTLComputePipelineState> ps = [impl_->dev newComputePipelineStateWithFunction:f
                                                                                 options:MTLPipelineOptionBindingInfo
                                                                              reflection:&refl
                                                                                   error:&nserr];
        if (ps == nil) {
            err = "kernel '" + fn + "': no pipeline: ";
            err += nserr ? [[nserr localizedDescription] UTF8String] : "unknown error";
            return false;
        }
        int arg_min = 0;
        for (id<MTLBinding> b in refl.bindings) {
            if (b.type == MTLBindingTypeBuffer && static_cast<int>(b.index) + 1 > arg_min)
                arg_min = static_cast<int>(b.index) + 1;
        }
        [impl_->pipelines addObject:ps];
        out.handle = (__bridge void*)ps;
        out.max_threads = static_cast<int>(ps.maxTotalThreadsPerThreadgroup);
        out.simd_width = static_cast<int>(ps.threadExecutionWidth);
        out.arg_min = arg_min;
        out.name = fn;
    }
    return true;
}

size_t C3MetalContext::page_size() { return static_cast<size_t>(getpagesize()); }

C3MetalBuffer C3MetalContext::alloc(size_t bytes) {
    C3MetalBuffer b;
    if (impl_->dev == nil || bytes == 0) return b;
    @autoreleasepool {
        // A new shared buffer's contents are zero.
        id<MTLBuffer> mb = [impl_->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (mb == nil) return b;
        [impl_->buffers addObject:mb];
        b.handle = (__bridge void*)mb;
        b.ptr = [mb contents];
        b.bytes = bytes;
    }
    return b;
}

C3MetalBuffer C3MetalContext::wrap(void* page_aligned, size_t bytes) {
    C3MetalBuffer b;
    const size_t page = page_size();
    if (impl_->dev == nil || page_aligned == nullptr || bytes == 0) return b;
    if (reinterpret_cast<uintptr_t>(page_aligned) % page != 0 || bytes % page != 0) return b;
    @autoreleasepool {
        id<MTLBuffer> mb = [impl_->dev newBufferWithBytesNoCopy:page_aligned
                                                         length:bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (mb == nil) return b;
        [impl_->buffers addObject:mb];
        b.handle = (__bridge void*)mb;
        b.ptr = page_aligned;
        b.bytes = bytes;
    }
    return b;
}

void C3MetalContext::release(C3MetalBuffer& b) {
    if (b.handle != nullptr) [impl_->buffers removeObject:(__bridge id<MTLBuffer>)b.handle];
    b = C3MetalBuffer();
}

bool C3MetalContext::run(const C3MetalDispatch* ds, size_t n, std::string& err, double* gpu_seconds) {
    err.clear();
    if (impl_->queue == nil) {
        err = "run before init";
        return false;
    }
    // Every dispatch is checked before anything is encoded.  Metal reports none of these: a
    // threadgroup over the pipeline's limit simply does not run, and an unbound slot reads
    // as zeros - both give silent wrong answers.
    for (size_t i = 0; i < n; ++i) {
        const C3MetalDispatch& d = ds[i];
        if (d.kernel == nullptr || d.kernel->handle == nullptr) {
            err = "dispatch " + std::to_string(i) + " has no kernel";
            return false;
        }
        const std::string& name = d.kernel->name;
        if (d.n_args > kC3MetalMaxArgs) {
            err = "kernel '" + name + "': more than " + std::to_string(kC3MetalMaxArgs) + " arguments";
            return false;
        }
        if (d.n_args < d.kernel->arg_min) {
            err = "kernel '" + name + "' takes " + std::to_string(d.kernel->arg_min) + " arguments, the dispatch binds " +
                  std::to_string(d.n_args);
            return false;
        }
        const uint64_t threads = static_cast<uint64_t>(d.tg[0]) * d.tg[1] * d.tg[2];
        if (threads == 0 || threads > static_cast<uint64_t>(d.kernel->max_threads)) {
            err = "kernel '" + name + "': a threadgroup of " + std::to_string(threads) + " threads, the pipeline allows " +
                  std::to_string(d.kernel->max_threads);
            return false;
        }
        if (d.grid[0] == 0 || d.grid[1] == 0 || d.grid[2] == 0) {
            err = "kernel '" + name + "': an empty grid";
            return false;
        }
        for (int a = 0; a < d.n_args; ++a) {
            const C3MetalArg& arg = d.args[a];
            if (arg.buf != nullptr) {
                if (arg.buf->handle == nullptr || arg.off >= arg.buf->bytes) {
                    err = "kernel '" + name + "': argument " + std::to_string(a) + " is an empty buffer or an offset past its end";
                    return false;
                }
            } else if (arg.val_len == 0) {
                err = "kernel '" + name + "': argument " + std::to_string(a) + " is unset";
                return false;
            }
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
        if (cb == nil || enc == nil) {
            err = "the queue gave no command buffer or encoder";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const C3MetalDispatch& d = ds[i];
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)d.kernel->handle];
            for (int a = 0; a < d.n_args; ++a) {
                const C3MetalArg& arg = d.args[a];
                if (arg.buf != nullptr) {
                    [enc setBuffer:(__bridge id<MTLBuffer>)arg.buf->handle offset:arg.off atIndex:static_cast<NSUInteger>(a)];
                } else {
                    [enc setBytes:arg.val length:arg.val_len atIndex:static_cast<NSUInteger>(a)];
                }
            }
            [enc dispatchThreadgroups:MTLSizeMake(d.grid[0], d.grid[1], d.grid[2])
                threadsPerThreadgroup:MTLSizeMake(d.tg[0], d.tg[1], d.tg[2])];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = "the command buffer failed: ";
            err += cb.error ? [[cb.error localizedDescription] UTF8String] : "no error object";
            return false;
        }
        if (gpu_seconds != nullptr) *gpu_seconds = cb.GPUEndTime - cb.GPUStartTime;
    }
    return true;
}

bool c3_metal_load_kernels(C3MetalContext& ctx, C3MetalKernels& k, std::string& err) {
    struct Want {
        const char* fn;
        C3MetalKernel* out;
        int tg_threads;  // the largest threadgroup the bridge's builders dispatch it with by default
    };
    const Want wants[] = {
        {"c3_rmsnorm", &k.rmsnorm, 256},
        {"c3_rmsnorm_add", &k.rmsnorm_add, 256},
        {"c3_q4g32_gemv", &k.q4g32_gemv, 32},
        {"c3_dense_gemv", &k.dense_gemv, 32},
        {"c3_dense_gemm", &k.dense_gemm, 32},
        {"c3_q4g32_gemm", &k.q4g32_gemm, 32},
        {"c3_mamba2_conv1d_decode", &k.mamba2_conv1d_decode, 32},
        {"c3_mamba2_dt_decay", &k.mamba2_dt_decay, 32},
        {"c3_mamba2_ssm_decode", &k.mamba2_ssm_decode, 32},
        {"c3_mamba2_gated_norm", &k.mamba2_gated_norm, 256},
        {"c3_attn_decode", &k.attn_decode, 32},
        {"c3_attn_decode_chunk", &k.attn_decode_chunk, 32},
        {"c3_attn_decode_seg", &k.attn_decode_seg, 32},
        {"c3_attn_decode_merge", &k.attn_decode_merge, 32},
        {"c3_attn_kv_append", &k.attn_kv_append, 32},
        {"c3_moe_combine", &k.moe_combine, 32},
        {"c3_argmax_stage1", &k.argmax_stage1, 32},
        {"c3_argmax_stage2", &k.argmax_stage2, 32},
    };
    for (const Want& w : wants) {
        if (!ctx.kernel(w.fn, *w.out, err)) return false;
        if (w.out->simd_width != kC3MetalLanes) {
            err = std::string("kernel '") + w.fn + "': this device's simdgroup is " + std::to_string(w.out->simd_width) +
                  " threads, the kernels are written for " + std::to_string(kC3MetalLanes);
            return false;
        }
        if (w.out->max_threads < w.tg_threads) {
            err = std::string("kernel '") + w.fn + "': the pipeline allows " + std::to_string(w.out->max_threads) +
                  " threads per threadgroup, the kernel is dispatched with " + std::to_string(w.tg_threads);
            return false;
        }
    }
    return true;
}

}  // namespace strata::cascade3::metal
