//===- Plugin.cpp - CerebrasStableHLO PJRT plugin (S0) --------------------===//
//
// The minimum PJRT plugin needed for JAX to:
//   (a) load libPJRTCerebrasStableHLO via xb.register_plugin(...);
//   (b) call PJRT_Plugin_Initialize + PJRT_Client_Create;
//   (c) discover one device through PJRT_Client_Devices /
//       PJRT_Client_AddressableDevices.
//
// Compile + Execute (S0c+) are intentionally still stubs that return
// UNIMPLEMENTED — they will land alongside the first --stablehlo-to-fabric
// implementation. DESIGN.md §6 sequences this.
//
// Ported in shape (not language) from MetalHLO/Sources/PJRTMetalHLO/.
//===----------------------------------------------------------------------===//

#include "pjrt_types.h"

#include "Simulator.h"
#include "cerebrasstablehlo/Dialect/StablehloImport/IR/StablehloImport.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <cstring>
#include <csignal>
#include <execinfo.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <sys/wait.h>
#include <dlfcn.h>
#include <unistd.h>
#include <unistd.h>
#include <vector>

namespace {

// Static identifying strings — JAX surfaces these to user code via
// jax.devices(...)[0].platform / .device_kind.
constexpr const char *kPlatformName = "cerebrasstablehlo";
constexpr const char *kPlatformVersion = "0.0.1 (S0)";
constexpr const char *kDeviceKind = "WSE-2 simulator";

// Lightweight stderr trace, gated on CEREBRASSTABLEHLO_TRACE=1. Used to
// surface which PJRT entry point JAX invoked when the plugin segfaults.
inline void traceFn(const char *name) {
  static const bool on = []() {
    const char *e = std::getenv("CEREBRASSTABLEHLO_TRACE");
    return e && *e == '1';
  }();
  if (on) std::fprintf(stderr, "[cerebrasstablehlo] %s\n", name);
}
#define TRACE(name) traceFn(name)

//===----------------------------------------------------------------------===//
// Implementation types — these back the opaque PJRT_* pointers.
// Each lives behind a `void* impl` field in the matching PJRT struct
// (see third_party/pjrt_types.h).
//===----------------------------------------------------------------------===//

// Forward-declared so HostInstruction can hold shared_ptr<ProgramFragment>
// for the nested cond/body regions used by While. Defined further below.
struct ProgramFragment;

struct ErrorImpl {
  PJRT_Error_Code code;
  std::string message;
};

struct MemoryImpl {
  int id;
  std::string kind;
  int kind_id;
  std::string debug_string;
  std::string to_string;
  // Devices that can address this memory. Filled in by the client at
  // construction so the pointer array has the lifetime of the client.
  std::vector<PJRT_Device *> devices;
};

struct DeviceDescriptionImpl {
  int id;
  int process_index;
  std::string kind;
  std::string debug_string;
  std::string to_string;
};

struct DeviceImpl {
  DeviceDescriptionImpl description;
  // Stable handle handed out by PJRT_Device_GetDescription. Points at this
  // device's own description for the device's whole lifetime (DeviceImpl is
  // held via unique_ptr in ClientImpl::device_storage and never moves), so
  // repeated calls return the same handle and different devices never
  // alias each other's descriptions.
  PJRT_DeviceDescription description_handle{nullptr};
  // Memories this device can address. Owned by the client.
  std::vector<PJRT_Memory *> addressable_memories;
  PJRT_Memory *default_memory = nullptr;
};

// Topology description handed back from PJRT_Client_TopologyDescription.
// Owned by the client; stays alive for the client's lifetime.
struct TopologyDescriptionImpl {
  // PJRT_DeviceDescription handles aliasing the client's device descriptions.
  std::vector<PJRT_DeviceDescription> desc_handles;
  std::vector<PJRT_DeviceDescription *> desc_ptrs;
};

struct ClientImpl {
  std::vector<std::unique_ptr<DeviceImpl>> device_storage;
  std::vector<std::unique_ptr<MemoryImpl>> memory_storage;

  // Stable PJRT_Device*/PJRT_Memory* arrays exposed back to JAX. JAX expects
  // the same pointers across calls and dereferences them via PJRT_Device_*.
  std::vector<PJRT_Device> device_handles;
  std::vector<PJRT_Memory> memory_handles;
  std::vector<PJRT_Device *> device_ptrs;
  std::vector<PJRT_Memory *> memory_ptrs;

  // Topology: one handle owned by the client.
  std::unique_ptr<TopologyDescriptionImpl> topology;
  PJRT_TopologyDescription topology_handle{nullptr};

  ClientImpl() {
    // One device, one memory space. Single-device is C6 in DESIGN.md.
    auto dev = std::make_unique<DeviceImpl>();
    dev->description.id = 0;
    dev->description.process_index = 0;
    dev->description.kind = kDeviceKind;
    dev->description.debug_string = "CerebrasStableHLO device 0";
    dev->description.to_string = "CerebrasStableHLODevice(id=0)";
    dev->description_handle.impl = &dev->description;

    auto mem = std::make_unique<MemoryImpl>();
    mem->id = 0;
    mem->kind = "device";
    mem->kind_id = 0;
    mem->debug_string = "CerebrasStableHLO memory 0";
    mem->to_string = "CerebrasStableHLOMemory(id=0)";

    device_storage.push_back(std::move(dev));
    memory_storage.push_back(std::move(mem));

    device_handles.push_back({device_storage[0].get()});
    memory_handles.push_back({memory_storage[0].get()});
    device_ptrs.push_back(&device_handles[0]);
    memory_ptrs.push_back(&memory_handles[0]);

    // Cross-link: device.addressable_memories[0] = &memory_handles[0];
    //             memory.devices[0]              = &device_handles[0].
    device_storage[0]->addressable_memories.push_back(&memory_handles[0]);
    device_storage[0]->default_memory = &memory_handles[0];
    memory_storage[0]->devices.push_back(&device_handles[0]);

    // Build the topology — one device description per device.
    topology = std::make_unique<TopologyDescriptionImpl>();
    topology->desc_handles.reserve(device_storage.size());
    topology->desc_ptrs.reserve(device_storage.size());
    for (auto &dev : device_storage) {
      topology->desc_handles.push_back({&dev->description});
    }
    for (auto &h : topology->desc_handles)
      topology->desc_ptrs.push_back(&h);
    topology_handle.impl = topology.get();
  }
};

// Synchronous-only event. Execute and host-transfer are blocking in S0, so an
// event handed back to JAX is always already-ready with no error. This stub
// keeps PJRT's async contract honest without a real scheduler.
struct EventImpl {
  bool is_ready = true;
  PJRT_Error_Code error_code = PJRT_Error_Code_OK;
  std::string error_message;
};

// Host-backed device buffer. In S0 there is no actual on-fabric residency —
// "device buffer" just means bytes the runtime owns. Fabric-resident buffers
// land in S1+ when CerebrasHLO's SdkRuntime memcpy gets wired in.
struct BufferImpl {
  std::vector<int64_t> dims;
  PJRT_Buffer_Type element_type;
  std::vector<uint8_t> data;
  // Sync state is atomic: PJRT clients call into the plugin from multiple
  // threads (e.g. DLPack export/import racing buffer teardown), and the
  // header contract ties the raw data's lifetime to the external reference
  // count.
  std::atomic<bool> deleted{false};
  PJRT_Device *device = nullptr;
  PJRT_Memory *memory = nullptr;
  std::atomic<int> external_refs{0};
  // Set once the bytes have been released after Delete; guards against a
  // double release when Delete and the final Decrease race.
  std::atomic<bool> data_released{false};

  // Atomics are neither copyable nor movable, so BufferImpl gets an
  // explicit move constructor. The only by-value move in the file is
  // convertToF32's return of a fresh, unshared temporary, so transferring
  // the loaded sync state is safe; copies are deleted outright.
  BufferImpl() = default;
  BufferImpl(BufferImpl &&o) noexcept
      : dims(std::move(o.dims)),
        element_type(o.element_type),
        data(std::move(o.data)),
        deleted(o.deleted.load()),
        device(o.device),
        memory(o.memory),
        external_refs(o.external_refs.load()),
        data_released(o.data_released.load()) {}
  BufferImpl &operator=(BufferImpl &&) = delete;
  BufferImpl(const BufferImpl &) = delete;
  BufferImpl &operator=(const BufferImpl &) = delete;
};

// Release a deleted buffer's bytes exactly once, and only when no external
// references remain. Called from Delete and from Decrease when the count
// reaches zero. With default (seq_cst) ordering the two callers cannot both
// skip: Delete stores deleted before reading refs, Decrease fetch_subs
// before reading deleted, so "Delete saw refs==1" and "Decrease saw
// deleted==false" would form a cycle in the total order. The exchange
// guarantees at most one release even when they race.
void releaseBufferDataIfOrphaned(BufferImpl *buf) {
  if (!buf->deleted.load()) return;
  if (buf->external_refs.load() != 0) return;
  if (buf->data_released.exchange(true)) return;
  buf->data.clear();
  buf->data.shrink_to_fit();
}

// Bytes of buffers destroyed while external references were still
// outstanding. Destroy frees the buffer object, but the header contract
// says the raw data "should not be deleted" while shared with another
// framework (NumPy/DLPack may hold pointers into it), so the bytes are
// parked here and released at process exit rather than left dangling.
std::mutex g_orphaned_buffer_data_mu;
std::vector<std::vector<uint8_t>> g_orphaned_buffer_data;
// BufferImpl objects parked by Destroy when external references were
// outstanding. Freeing them would cause a use-after-free if a late
// DecreaseExternalReferenceCount dereferences the impl. They are small
// (~200 bytes each) and released at process exit.
std::vector<BufferImpl *> g_orphaned_buffer_impls;

// Host-side bytecode the executable carries. Each `HostInstruction` names a
// recognized stablehlo op kind plus the SSA indices it reads/writes. The
// SSA-index space starts with the function's block arguments (0..N-1) and
// grows as each instruction emits a new result. Execute walks this list on
// host. S1c covers `stablehlo.add` and `stablehlo.multiply` (f32 only).
//
// This is a deliberate intermediate stop: it isolates the IR-walking work
// (S1c, here) from the Fabric/CSL lowering (S1d) — once the bytecode shape
// is right, replacing the interpreter with a Fabric-driven runtime is a
// drop-in change of the Execute body.
enum class HostOp {
  // Zero-operand: materialize an inline DenseElementsAttr.
  Constant,
  // Layout-only: broadcast a lower-rank tensor up to a higher-rank shape per
  // the 'broadcast_dimensions' attribute. No compute, just index mapping.
  BroadcastInDim,
  // Cast: read each element as one dtype, write it as another. Shape-
  // preserving. v1 supports {F32, F64, S32, S64, PRED} on either side.
  Convert,
  // Layout-only: reshape preserves bytes in row-major order. The operand and
  // result have the same element count and dtype, just different shapes.
  Reshape,
  // Permute axes per a 'permutation' DenseI64ArrayAttr.
  // result_axis[i] reads operand_axis[permutation[i]].
  Transpose,
  // Extract a strided rectangular sub-tensor. Three DenseI64ArrayAttrs
  // (start_indices, limit_indices, strides) of length == rank.
  Slice,
  // Reduction along one or more axes. The body region picks the binary
  // accumulator op; v1 recognizes add / multiply / maximum / minimum bodies
  // (one HostOp variant each so the executor doesn't carry op state).
  ReduceAdd,
  ReduceMul,
  ReduceMax,
  ReduceMin,
  // Generic variadic reduce: N inputs + N inits, body returns N values.
  // Used for JAX's argmax/argmin (paired value + index reduction) and any
  // other reduce whose body isn't one of the four shapes above. The body
  // is a stored ProgramFragment with 2N scalar inputs and N outputs.
  ReduceVariadic,
  // Generate [0, 1, 2, ..., N-1] along iota_dimension; the other axes are
  // broadcast copies.
  Iota,
  // Variadic concat along a single dimension.
  Concatenate,
  // Generalized matrix multiplication. v1 reads the four dot_dimension_numbers
  // arrays as separate DenseI64ArrayAttrs (lhs_batching_dimensions /
  // rhs_batching_dimensions / lhs_contracting_dimensions /
  // rhs_contracting_dimensions). JAX emits these inside a single
  // `#stablehlo.dot<...>` attribute; bytecode_to_text.py will rewrite that
  // form into the four attrs.
  DotGeneral,
  // Pad with a scalar value on the low/high edges of each axis. v1 supports
  // edge padding only (interior_padding must be zeros).
  Pad,
  // Like Slice but the per-axis start index comes from runtime scalar
  // operands (1 + R of them). Each start is clamped to [0, in_dim - slice].
  DynamicSlice,
  // Like DynamicSlice's inverse: copy input then overwrite a slice with
  // `update` at runtime-clamped start indices. 2 + R operands.
  DynamicUpdateSlice,
  // General gather. The full StableHLO op exposes a large attribute set;
  // we read its sub-fields as separate DenseI64ArrayAttrs (offset_dims,
  // collapsed_slice_dims, start_index_map, slice_sizes) + an i64
  // index_vector_dim attribute. Most JAX embedding lookups land here.
  Gather,
  // Sort along an axis. v1 = single-tensor; body must be one stablehlo.compare
  // + return. Direction baked into HostOp variant.
  SortAsc,
  SortDesc,
  // Sort along an axis with an arbitrary body. The body is stored as a
  // ProgramFragment that takes 2 scalar operands and returns a PRED
  // scalar; the executor runs it for every pairwise comparison. Used
  // when the body has more than a single stablehlo.compare (e.g. JAX's
  // NaN-canonicalizing total-order sort body).
  SortByBody,
  // Variadic sort: N inputs, N outputs, body takes 2N scalar args (a_0,
  // b_0, a_1, b_1, …) returning a PRED. Used by jnp.argsort (sorts
  // values + carries indices) and other multi-key sorts. The body is
  // stored in body_program; result_ssas has N entries.
  SortVariadic,
  // Variadic-state loop: while cond(state) { state = body(state) }. Both
  // regions execute as nested ProgramFragments. v1 supports any state arity.
  While,
  // Inverse of gather: write `updates` into `input` at `scatter_indices`.
  // The body picks the combine function — v1 recognizes (a) `return arg1`
  // for replacement and (b) `add(arg0, arg1)` for accumulation; each maps
  // to a distinct HostOp variant so the executor doesn't carry op state.
  ScatterReplace,
  ScatterAdd,
  // Branching control flow. One i32/i64 scalar index operand selects one of
  // the N branch regions. Branches have no block args; values from the outer
  // SSA scope flow in via implicit captures (collected at lowering time).
  Case,
  // Windowed reduction (pooling). Body region picks the combine op like
  // reduce: add/multiply/maximum/minimum → one HostOp variant each.
  ReduceWindowAdd,
  ReduceWindowMul,
  ReduceWindowMax,
  ReduceWindowMin,
  // General N-D convolution. v1 supports 2D conv with no padding / no
  // dilation / no batching / feature_group_count = 1. Dimension layouts
  // are read from the dimension_numbers sub-attributes; the executor maps
  // logical (batch, feature, spatial) axes to physical operand axes.
  Convolution,
  // Binary same-type elementwise (f32 in S1c).
  Add,
  Multiply,
  Subtract,
  Divide,
  Maximum,
  Minimum,
  Power,
  // Unary same-type elementwise (f32 in S1c).
  Negate,
  Abs,
  Exponential,
  Log,
  Tanh,
  Rsqrt,
  Sqrt,
  Sign,
  Floor,
  Ceil,
  Sine,
  Cosine,
  Logistic,
  // Ternary: select(pred, true_value, false_value).
  // pred is PRED (i1), true/false are the same f32 tensor as the result.
  Select,
  // Binary compare: operands are f32, result is PRED. The direction is
  // baked into the HostOp variant so the executor doesn't need extra state.
  // S1c-format note: we read the direction from a StringAttr named
  // 'comparison_direction' on the op (values "EQ", "NE", "LT", "LE",
  // "GT", "GE"). JAX-side bytecode_to_text.py will eventually translate
  // `#stablehlo<comparison_direction EQ>` into this StringAttr form.
  CompareEq,
  CompareNe,
  CompareLt,
  CompareLe,
  CompareGt,
  CompareGe,
  // Logical ops on PRED (i1) tensors. Same elementwise shape as the f32
  // binary/unary ops; the validators allow PRED operands instead of f32 for
  // these kinds specifically.
  And,
  Or,
  Xor,
  Not,
  // f32 → PRED, true where the element is finite (not NaN/Inf).
  IsFinite,
  // Same byte count, possibly different dtype. Bytes are copied as-is.
  BitcastConvert,
  // Reverse along one or more axes (layout-only).
  Reverse,
  // More common math.
  Atan2,
  Cosh,
  Sinh,
  Expm1,
  Log1p,
  Erf,
  // Bitwise shifts on integer dtypes. Right-arithmetic preserves the sign
  // bit; right-logical fills with zeros. All three are binary with both
  // operands and the result sharing the same integer dtype.
  ShiftLeft,
  ShiftRightArithmetic,
  ShiftRightLogical,
  // Ternary clamp: clamp(min, x, max) elementwise, all four (incl. result)
  // sharing the same shape and numeric dtype.
  Clamp,
  // Round helpers: banker's rounding (even) and away-from-zero rounding.
  RoundNearestEven,
  RoundNearestAfz,
  // a % b — float fmod / integer remainder. Same shape and dtype
  // constraints as the other BinarySameType ops.
  Remainder,
};

// Whether the operand+result dtype for this elementwise op kind is PRED
// rather than a float type. Drives the type check in BinarySameType /
// UnarySameType.
bool kindExpectsPredOperand(HostOp k) {
  return k == HostOp::And || k == HostOp::Or || k == HostOp::Xor ||
         k == HostOp::Not;
}

bool isFloatLike(PJRT_Buffer_Type t) {
  return t == PJRT_Buffer_Type_F32 || t == PJRT_Buffer_Type_F64 ||
         t == PJRT_Buffer_Type_F16 || t == PJRT_Buffer_Type_BF16;
}

bool isIntegerLike(PJRT_Buffer_Type t) {
  return t == PJRT_Buffer_Type_S8  || t == PJRT_Buffer_Type_U8  ||
         t == PJRT_Buffer_Type_S16 || t == PJRT_Buffer_Type_U16 ||
         t == PJRT_Buffer_Type_S32 || t == PJRT_Buffer_Type_U32 ||
         t == PJRT_Buffer_Type_S64 || t == PJRT_Buffer_Type_U64;
}

// Forward declarations of half-precision packers (defined later, near the
// executors). Used by lowerOp's stablehlo.constant materialization.
inline uint16_t f32ToBF16(float f);
inline uint16_t f32ToF16(float f);

struct HostInstruction {
  HostOp kind;
  std::vector<int> operand_ssa;
  int result_ssa;
  // Result shape + dtype (kept here so Execute can allocate without
  // re-walking the source IR). For elementwise ops these match every operand.
  std::vector<int64_t> dims;
  PJRT_Buffer_Type elem_type;
  // For HostOp::Constant: the raw little-endian bytes of the inline value
  // attribute, sized to elementCount(dims) * elementBytes(elem_type). Empty
  // for every other op.
  std::vector<uint8_t> constant_data;
  // For HostOp::BroadcastInDim: the input tensor's shape and the
  // broadcast_dimensions mapping (length == rank of input; each entry is the
  // result dimension that the corresponding input dim maps to).
  std::vector<int64_t> input_dims;
  std::vector<int64_t> broadcast_dimensions;
  // For HostOp::Transpose: permutation attribute. result_axis[i] reads
  // operand_axis[permutation[i]].
  std::vector<int64_t> permutation;
  // For HostOp::Slice: per-axis start index and stride. The limit is implied
  // by `dims` (result shape).
  std::vector<int64_t> start_indices;
  std::vector<int64_t> strides;
  // For HostOp::Reduce*: sorted set of input axes to reduce over. Together
  // with the input's dims this determines the output shape (input dims with
  // reduce_dimensions removed, in order).
  std::vector<int64_t> reduce_dimensions;
  // For HostOp::Iota: which axis carries the 0..N-1 progression.
  int64_t iota_dimension = 0;
  // For HostOp::Concatenate: which axis to concat along (input/output dims
  // along the other axes must match across all operands).
  int64_t concat_dimension = 0;
  // For HostOp::DotGeneral: the four dimension lists (read from the four
  // DenseI64ArrayAttrs).
  std::vector<int64_t> lhs_batching_dimensions;
  std::vector<int64_t> rhs_batching_dimensions;
  std::vector<int64_t> lhs_contracting_dimensions;
  std::vector<int64_t> rhs_contracting_dimensions;
  // For HostOp::Pad: low/high edges per axis. interior_padding is rejected
  // unless all zero (v1).
  std::vector<int64_t> edge_padding_low;
  std::vector<int64_t> edge_padding_high;
  // For HostOp::DynamicSlice: result extent along each axis. The actual
  // start indices arrive at runtime as operands 1..R.
  std::vector<int64_t> slice_sizes;
  // For HostOp::Gather. Names match the StableHLO attribute names.
  std::vector<int64_t> offset_dims;
  std::vector<int64_t> collapsed_slice_dims;
  std::vector<int64_t> start_index_map;
  int64_t index_vector_dim = 0;
  // Batched gather: operand dims at `operand_batching_dims[k]` are matched
  // 1:1 with start_indices dims at `start_indices_batching_dims[k]`. The
  // executor copies the batching position from start_indices into the
  // operand index instead of reading it from the index vector. Empty in
  // the non-batched case.
  std::vector<int64_t> operand_batching_dims;
  std::vector<int64_t> start_indices_batching_dims;
  // For HostOp::Sort{Asc,Desc}: which axis to sort along.
  int64_t sort_dimension = -1;
  // For HostOp::Scatter{Replace,Add}. Names mirror StableHLO.
  std::vector<int64_t> update_window_dims;
  std::vector<int64_t> inserted_window_dims;
  std::vector<int64_t> scatter_dims_to_operand_dims;
  int64_t scatter_index_vector_dim = 0;
  // Batched scatter (StableHLO ≥ 1.0): operand dims in
  // `input_batching_dims` are matched 1:1 with scatter_indices dims in
  // `scatter_indices_batching_dims`. The executor copies the batching
  // position from scatter_indices into the operand index instead of
  // reading it from the index vector. Empty in the non-batched case.
  std::vector<int64_t> input_batching_dims;
  std::vector<int64_t> scatter_indices_batching_dims;
  // For HostOp::ReduceWindow*: per-axis window shape and stride. v1
  // requires same rank as input and no dilation. Padding is supported as
  // pairs of (low, high) per axis; padded positions contribute the init
  // value (read from the dedicated init buffer below).
  std::vector<int64_t> window_dimensions;
  std::vector<int64_t> window_strides;
  std::vector<int64_t> window_padding_low;
  std::vector<int64_t> window_padding_high;
  // For HostOp::Convolution. Layout info — physical axis indices in the
  // input/kernel/output. spatial_dims are in canonical order; window_strides
  // is per-spatial-dim.
  int64_t conv_input_batch_dim = 0;
  int64_t conv_input_feature_dim = 0;
  std::vector<int64_t> conv_input_spatial_dims;
  int64_t conv_kernel_input_feature_dim = 0;
  int64_t conv_kernel_output_feature_dim = 0;
  std::vector<int64_t> conv_kernel_spatial_dims;
  int64_t conv_output_batch_dim = 0;
  int64_t conv_output_feature_dim = 0;
  std::vector<int64_t> conv_output_spatial_dims;
  // Per-spatial-axis padding (low, high). Empty (or all zero) means no
  // padding. The executor walks the padded input coordinate space and
  // treats out-of-range positions as 0 (they contribute nothing to the
  // dot product).
  std::vector<int64_t> conv_padding_low;
  std::vector<int64_t> conv_padding_high;
  // For HostOp::Reverse: axes to reverse along.
  std::vector<int64_t> reverse_dimensions;
  // For HostOp::While. Variadic state: N operand_ssa = initial state, N
  // result_ssas = final state. cond_program returns 1 PRED scalar; body
  // returns N updated state values.
  std::vector<int> result_ssas;
  // Nested sub-programs (used only by While; std::shared_ptr to avoid huge
  // inline storage and to keep HostInstruction copyable).
  std::shared_ptr<ProgramFragment> cond_program;
  std::shared_ptr<ProgramFragment> body_program;
  // Implicit captures of the cond/body regions of While. Each entry is an
  // outer SSA index; the executor pre-fills inner SSA slots
  // 0..cond_captures.size()-1 (resp. body_captures.size()-1) with the
  // outer values before binding state at the next N slots.
  std::vector<int> while_cond_captures;
  std::vector<int> while_body_captures;
  // For HostOp::ReduceVariadic: per-result dtype + dims (each output is the
  // input shape with reduce_dimensions removed). The body lives in
  // body_program; operand_ssa is [N inputs, N inits] (2N entries).
  std::vector<PJRT_Buffer_Type> per_result_elem;
  std::vector<std::vector<int64_t>> per_result_dims;
  // For HostOp::Case: one ProgramFragment per branch. Each branch lowers
  // its own captures; `case_captures[i]` is the parallel list of outer SSA
  // indices the i-th branch reads from (block-arg-style: filled into the
  // branch's local SSA slots 0..K_i-1 at runtime).
  std::vector<std::shared_ptr<ProgramFragment>> case_branches;
  std::vector<std::vector<int>> case_captures;
};

// A sequence of HostInstructions sharing one SSA index space. The outer
// executable carries one ProgramFragment; region-bearing ops (while, case,
// ...) carry their own for the body / branches.
struct ProgramFragment {
  std::vector<HostInstruction> instructions;
  std::vector<int> output_ssa;
  int num_ssa = 0;
};

// "Compiled" program. Compile populates input/output metadata + the
// bytecode list; Execute interprets it. Real Fabric IR + CSL + cslc lands
// in S1d.
struct ExecutableImpl {
  std::string name = "cerebrasstablehlo-executable";
  std::vector<std::vector<int64_t>> input_dims;
  std::vector<PJRT_Buffer_Type> input_types;
  std::vector<std::vector<int64_t>> output_dims;
  std::vector<PJRT_Buffer_Type> output_types;
  size_t num_outputs = 0;
  // Lowered host bytecode for the top-level function body.
  ProgramFragment program;
  // Identity for PJRT compile caches, derived from the program source at
  // compile time. The old constant fingerprint ("cerebrasstablehlo-s0")
  // made every executable look identical to JAX's persistent compilation
  // cache, so a cached executable could be served for a different program.
  std::string fingerprint;
  // Replica/partition counts from the client's compile options (v1
  // supports exactly 1/1; anything else is rejected at compile time).
  int num_replicas = 1;
  int num_partitions = 1;
};

struct LoadedExecutableImpl {
  std::unique_ptr<ExecutableImpl> executable;
  // Devices the LoadedExecutable runs on. v1 = single-device, always {0}.
  std::vector<PJRT_Device *> devices;
  // Atomic like BufferImpl::deleted: Delete and Execute/IsDeleted can race
  // from different host threads (JAX dispatches asynchronously).
  std::atomic<bool> deleted{false};
  // Simulator backend (`CEREBRASSTABLEHLO_BACKEND=simulator`): non-empty
  // when the program was compiled through the Fabric → cslc chain. The
  // `executable` field above stays empty in that case; Execute reads from
  // the artifact instead.
  bool simulator_backend = false;
  cerebrasstablehlo::simulator::Artifact sim_artifact;
};

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

PJRT_Error *makeError(PJRT_Error_Code code, std::string message) {
  auto *impl = new ErrorImpl{code, std::move(message)};
  auto *err = new PJRT_Error{impl};
  return err;
}

template <typename T>
T *getImpl(void *handle) {
  return static_cast<T *>(handle);
}

#define CHECK_ARGS(args)                                                       \
  do {                                                                         \
    if (!(args))                                                               \
      return makeError(PJRT_Error_Code_INVALID_ARGUMENT, "null args");         \
  } while (0)

//===----------------------------------------------------------------------===//
// Error
//===----------------------------------------------------------------------===//

void pjrt_error_destroy(PJRT_Error_Destroy_Args *args) {
  if (!args || !args->error) return;
  delete getImpl<ErrorImpl>(args->error->impl);
  delete args->error;
}

void pjrt_error_message(PJRT_Error_Message_Args *args) {
  if (!args || !args->error) return;
  auto *impl = getImpl<ErrorImpl>(args->error->impl);
  args->message = impl->message.c_str();
  args->message_size = impl->message.size();
}

PJRT_Error *pjrt_error_get_code(PJRT_Error_GetCode_Args *args) {
  CHECK_ARGS(args);
  if (!args->error)
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT, "null error");
  auto *impl = getImpl<ErrorImpl>(args->error->impl);
  args->code = impl->code;
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Plugin
//===----------------------------------------------------------------------===//

static void crashHandler(int sig, siginfo_t *info, void *) {
  std::fprintf(stderr,
               "[cerebrasstablehlo] SIGNAL %d at addr=%p code=%d\n", sig,
               info ? info->si_addr : nullptr, info ? info->si_code : -1);
  void *frames[40];
  int n = backtrace(frames, 40);
  backtrace_symbols_fd(frames, n, 2);
  std::fflush(stderr);
  std::_Exit(139);
}

static void installCrashHandler() {
  static bool once = false;
  if (once) return;
  once = true;
  if (const char *e = std::getenv("CEREBRASSTABLEHLO_TRACE");
      !e || *e != '1')
    return;
  struct sigaction sa{};
  sa.sa_sigaction = crashHandler;
  sa.sa_flags = SA_SIGINFO;
  sigaction(SIGSEGV, &sa, nullptr);
  sigaction(SIGBUS, &sa, nullptr);
  sigaction(SIGABRT, &sa, nullptr);
}

PJRT_Error *pjrt_plugin_initialize(PJRT_Plugin_Initialize_Args *) {
  installCrashHandler();
  return nullptr;
}

PJRT_Error *pjrt_plugin_attributes(PJRT_Plugin_Attributes_Args *args) {
  CHECK_ARGS(args);
  args->num_attributes = 0;
  args->attributes = nullptr;
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Client
//===----------------------------------------------------------------------===//

PJRT_Error *pjrt_client_create(PJRT_Client_Create_Args *args) {
  TRACE("Client_Create");
  CHECK_ARGS(args);
  auto *impl = new ClientImpl();
  args->client = new PJRT_Client{impl};
  return nullptr;
}

PJRT_Error *pjrt_client_destroy(PJRT_Client_Destroy_Args *args) {
  if (!args || !args->client) return nullptr;
  delete getImpl<ClientImpl>(args->client->impl);
  delete args->client;
  return nullptr;
}

PJRT_Error *pjrt_client_platform_name(PJRT_Client_PlatformName_Args *args) {
  CHECK_ARGS(args);
  args->platform_name = kPlatformName;
  args->platform_name_size = std::strlen(kPlatformName);
  return nullptr;
}

PJRT_Error *
pjrt_client_platform_version(PJRT_Client_PlatformVersion_Args *args) {
  CHECK_ARGS(args);
  args->platform_version = kPlatformVersion;
  args->platform_version_size = std::strlen(kPlatformVersion);
  return nullptr;
}

PJRT_Error *pjrt_client_process_index(PJRT_Client_ProcessIndex_Args *args) {
  CHECK_ARGS(args);
  args->process_index = 0;
  return nullptr;
}

PJRT_Error *pjrt_client_devices(PJRT_Client_Devices_Args *args) {
  TRACE("Client_Devices");
  CHECK_ARGS(args);
  auto *client = getImpl<ClientImpl>(args->client->impl);
  args->devices = client->device_ptrs.data();
  args->num_devices = client->device_ptrs.size();
  return nullptr;
}

PJRT_Error *
pjrt_client_addressable_devices(PJRT_Client_AddressableDevices_Args *args) {
  TRACE("Client_AddressableDevices");
  CHECK_ARGS(args);
  auto *client = getImpl<ClientImpl>(args->client->impl);
  args->addressable_devices = client->device_ptrs.data();
  args->num_addressable_devices = client->device_ptrs.size();
  return nullptr;
}

PJRT_Error *
pjrt_client_addressable_memories(PJRT_Client_AddressableMemories_Args *args) {
  TRACE("Client_AddressableMemories");
  CHECK_ARGS(args);
  auto *client = getImpl<ClientImpl>(args->client->impl);
  args->addressable_memories = client->memory_ptrs.data();
  args->num_addressable_memories = client->memory_ptrs.size();
  return nullptr;
}

PJRT_Error *pjrt_client_lookup_device(PJRT_Client_LookupDevice_Args *args) {
  CHECK_ARGS(args);
  auto *client = getImpl<ClientImpl>(args->client->impl);
  for (size_t i = 0; i < client->device_storage.size(); ++i) {
    if (client->device_storage[i]->description.id == args->id) {
      args->device = client->device_ptrs[i];
      return nullptr;
    }
  }
  return makeError(PJRT_Error_Code_NOT_FOUND,
                   "device id " + std::to_string(args->id) + " not found");
}

PJRT_Error *pjrt_client_lookup_addressable_device(
    PJRT_Client_LookupAddressableDevice_Args *args) {
  CHECK_ARGS(args);
  auto *client = getImpl<ClientImpl>(args->client->impl);
  int idx = args->local_hardware_id;
  if (idx < 0 || static_cast<size_t>(idx) >= client->device_ptrs.size())
    return makeError(PJRT_Error_Code_NOT_FOUND,
                     "local hardware id " + std::to_string(idx) +
                         " not found");
  args->addressable_device = client->device_ptrs[idx];
  return nullptr;
}

PJRT_Error *pjrt_client_default_device_assignment(
    PJRT_Client_DefaultDeviceAssignment_Args *args) {
  CHECK_ARGS(args);
  int total = args->num_replicas * args->num_partitions;
  if (args->default_assignment) {
    for (int i = 0; i < total; ++i) args->default_assignment[i] = 0;
  }
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Device + DeviceDescription
//===----------------------------------------------------------------------===//

PJRT_Error *pjrt_device_get_description(PJRT_Device_GetDescription_Args *args) {
  TRACE("Device_GetDescription");
  CHECK_ARGS(args);
  auto *device = getImpl<DeviceImpl>(args->device->impl);
  // Each device owns a stable description handle (this API version has no
  // DeviceDescription_Destroy; the description is borrowed from the device).
  // The old code returned a single static thread_local handle whose impl was
  // overwritten on every call, so two live handles aliased and the first
  // caller's handle silently pointed at the second device's description.
  args->device_description = &device->description_handle;
  return nullptr;
}

PJRT_Error *pjrt_device_is_addressable(PJRT_Device_IsAddressable_Args *args) {
  CHECK_ARGS(args);
  args->is_addressable = true;
  return nullptr;
}

PJRT_Error *
pjrt_device_local_hardware_id(PJRT_Device_LocalHardwareId_Args *args) {
  CHECK_ARGS(args);
  auto *device = getImpl<DeviceImpl>(args->device->impl);
  args->local_hardware_id = device->description.id;
  return nullptr;
}

PJRT_Error *
pjrt_device_addressable_memories(PJRT_Device_AddressableMemories_Args *args) {
  TRACE("Device_AddressableMemories");
  CHECK_ARGS(args);
  auto *device = getImpl<DeviceImpl>(args->device->impl);
  args->memories = device->addressable_memories.data();
  args->num_memories = device->addressable_memories.size();
  return nullptr;
}

PJRT_Error *pjrt_device_default_memory(PJRT_Device_DefaultMemory_Args *args) {
  TRACE("Device_DefaultMemory");
  CHECK_ARGS(args);
  auto *device = getImpl<DeviceImpl>(args->device->impl);
  if (!device->default_memory)
    return makeError(PJRT_Error_Code_NOT_FOUND, "no default memory");
  args->memory = device->default_memory;
  return nullptr;
}

PJRT_Error *pjrt_device_memory_stats(PJRT_Device_MemoryStats_Args *args) {
  CHECK_ARGS(args);
  // All "_is_set" fields default to false; we don't track stats yet.
  args->bytes_in_use = 0;
  return nullptr;
}

PJRT_Error *pjrt_device_description_id(PJRT_DeviceDescription_Id_Args *args) {
  TRACE("DeviceDescription_Id");
  CHECK_ARGS(args);
  auto *desc = getImpl<DeviceDescriptionImpl>(args->device_description->impl);
  args->id = desc->id;
  return nullptr;
}

PJRT_Error *pjrt_device_description_process_index(
    PJRT_DeviceDescription_ProcessIndex_Args *args) {
  CHECK_ARGS(args);
  auto *desc = getImpl<DeviceDescriptionImpl>(args->device_description->impl);
  args->process_index = desc->process_index;
  return nullptr;
}

PJRT_Error *pjrt_device_description_attributes(
    PJRT_DeviceDescription_Attributes_Args *args) {
  CHECK_ARGS(args);
  args->num_attributes = 0;
  args->attributes = nullptr;
  return nullptr;
}

PJRT_Error *
pjrt_device_description_kind(PJRT_DeviceDescription_Kind_Args *args) {
  TRACE("DeviceDescription_Kind");
  CHECK_ARGS(args);
  auto *desc = getImpl<DeviceDescriptionImpl>(args->device_description->impl);
  args->device_kind = desc->kind.c_str();
  args->device_kind_size = desc->kind.size();
  return nullptr;
}

PJRT_Error *pjrt_device_description_debug_string(
    PJRT_DeviceDescription_DebugString_Args *args) {
  TRACE("DeviceDescription_DebugString");
  CHECK_ARGS(args);
  auto *desc = getImpl<DeviceDescriptionImpl>(args->device_description->impl);
  args->debug_string = desc->debug_string.c_str();
  args->debug_string_size = desc->debug_string.size();
  return nullptr;
}

PJRT_Error *pjrt_device_description_to_string(
    PJRT_DeviceDescription_ToString_Args *args) {
  TRACE("DeviceDescription_ToString");
  CHECK_ARGS(args);
  auto *desc = getImpl<DeviceDescriptionImpl>(args->device_description->impl);
  args->to_string = desc->to_string.c_str();
  args->to_string_size = desc->to_string.size();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Memory
//===----------------------------------------------------------------------===//

PJRT_Error *pjrt_memory_id(PJRT_Memory_Id_Args *args) {
  TRACE("Memory_Id");
  CHECK_ARGS(args);
  auto *mem = getImpl<MemoryImpl>(args->memory->impl);
  args->id = mem->id;
  return nullptr;
}

PJRT_Error *pjrt_memory_kind(PJRT_Memory_Kind_Args *args) {
  TRACE("Memory_Kind");
  CHECK_ARGS(args);
  auto *mem = getImpl<MemoryImpl>(args->memory->impl);
  args->kind = mem->kind.c_str();
  args->kind_size = mem->kind.size();
  return nullptr;
}

PJRT_Error *pjrt_memory_kind_id(PJRT_Memory_Kind_Id_Args *args) {
  TRACE("Memory_Kind_Id");
  CHECK_ARGS(args);
  auto *mem = getImpl<MemoryImpl>(args->memory->impl);
  args->kind_id = mem->kind_id;
  return nullptr;
}

PJRT_Error *pjrt_memory_debug_string(PJRT_Memory_DebugString_Args *args) {
  TRACE("Memory_DebugString");
  CHECK_ARGS(args);
  auto *mem = getImpl<MemoryImpl>(args->memory->impl);
  args->debug_string = mem->debug_string.c_str();
  args->debug_string_size = mem->debug_string.size();
  return nullptr;
}

PJRT_Error *pjrt_memory_to_string(PJRT_Memory_ToString_Args *args) {
  TRACE("Memory_ToString");
  CHECK_ARGS(args);
  auto *mem = getImpl<MemoryImpl>(args->memory->impl);
  args->to_string = mem->to_string.c_str();
  args->to_string_size = mem->to_string.size();
  return nullptr;
}

PJRT_Error *
pjrt_memory_addressable_by_devices(PJRT_Memory_AddressableByDevices_Args *args) {
  TRACE("Memory_AddressableByDevices");
  CHECK_ARGS(args);
  auto *mem = getImpl<MemoryImpl>(args->memory->impl);
  args->devices = mem->devices.data();
  args->num_devices = mem->devices.size();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// TopologyDescription — JAX queries this after Client_Create to learn the
// device topology. The topology handle is owned by the client; the
// description-side methods read from it. v1: trivially one device.
//===----------------------------------------------------------------------===//

PJRT_Error *pjrt_client_topology_description(
    PJRT_Client_TopologyDescription_Args *args) {
  TRACE("Client_TopologyDescription");
  CHECK_ARGS(args);
  auto *client = getImpl<ClientImpl>(args->client->impl);
  args->topology = &client->topology_handle;
  return nullptr;
}

PJRT_Error *pjrt_topology_description_platform_name(
    PJRT_TopologyDescription_PlatformName_Args *args) {
  CHECK_ARGS(args);
  args->platform_name = kPlatformName;
  args->platform_name_size = std::strlen(kPlatformName);
  return nullptr;
}

PJRT_Error *pjrt_topology_description_platform_version(
    PJRT_TopologyDescription_PlatformVersion_Args *args) {
  CHECK_ARGS(args);
  args->platform_version = kPlatformVersion;
  args->platform_version_size = std::strlen(kPlatformVersion);
  return nullptr;
}

PJRT_Error *pjrt_topology_description_get_device_descriptions(
    PJRT_TopologyDescription_GetDeviceDescriptions_Args *args) {
  TRACE("Topology_GetDeviceDescriptions");
  CHECK_ARGS(args);
  auto *topo = getImpl<TopologyDescriptionImpl>(args->topology->impl);
  args->descriptions = topo->desc_ptrs.data();
  args->num_descriptions = topo->desc_ptrs.size();
  return nullptr;
}

PJRT_Error *pjrt_topology_description_attributes(
    PJRT_TopologyDescription_Attributes_Args *args) {
  CHECK_ARGS(args);
  args->num_attributes = 0;
  args->attributes = nullptr;
  return nullptr;
}

PJRT_Error *pjrt_topology_description_serialize(
    PJRT_TopologyDescription_Serialize_Args *args) {
  CHECK_ARGS(args);
  return makeError(PJRT_Error_Code_UNIMPLEMENTED,
                   "TopologyDescription_Serialize not implemented (v1)");
}

//===----------------------------------------------------------------------===//
// Event — all events are synchronous "already ready" in S0 (the Execute and
// host-transfer paths are blocking). Real async-ness lands when CerebrasHLO's
// SdkRuntime kicks off real device work in S1+.
//===----------------------------------------------------------------------===//

PJRT_Event *makeReadyEvent() {
  return new PJRT_Event{new EventImpl{}};
}

PJRT_Error *pjrt_event_destroy(PJRT_Event_Destroy_Args *args) {
  if (!args || !args->event) return nullptr;
  delete getImpl<EventImpl>(args->event->impl);
  delete args->event;
  return nullptr;
}

PJRT_Error *pjrt_event_is_ready(PJRT_Event_IsReady_Args *args) {
  CHECK_ARGS(args);
  args->is_ready = getImpl<EventImpl>(args->event->impl)->is_ready;
  return nullptr;
}

PJRT_Error *pjrt_event_error(PJRT_Event_Error_Args *args) {
  CHECK_ARGS(args);
  auto *impl = getImpl<EventImpl>(args->event->impl);
  if (impl->error_code == PJRT_Error_Code_OK) return nullptr;
  return makeError(impl->error_code, impl->error_message);
}

PJRT_Error *pjrt_event_await(PJRT_Event_Await_Args *args) {
  CHECK_ARGS(args);
  // Already-ready, no waiting; just surface any stored error.
  auto *impl = getImpl<EventImpl>(args->event->impl);
  if (impl->error_code == PJRT_Error_Code_OK) return nullptr;
  return makeError(impl->error_code, impl->error_message);
}

PJRT_Error *pjrt_event_on_ready(PJRT_Event_OnReady_Args *args) {
  CHECK_ARGS(args);
  // Fire immediately on the calling thread — every event is already ready.
  // The callback owns the PJRT_Error* we hand it (per the header contract).
  auto *impl = getImpl<EventImpl>(args->event->impl);
  PJRT_Error *err = (impl->error_code == PJRT_Error_Code_OK)
                        ? nullptr
                        : makeError(impl->error_code, impl->error_message);
  if (args->callback) args->callback(err, args->user_arg);
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Buffer — host-backed bytes. PJRT_Buffer_Type → element-size translation
// covers the dtypes JAX hands us in v1.
//===----------------------------------------------------------------------===//

size_t elementBytes(PJRT_Buffer_Type t) {
  switch (t) {
  case PJRT_Buffer_Type_PRED:
  case PJRT_Buffer_Type_S8:
  case PJRT_Buffer_Type_U8:
  case PJRT_Buffer_Type_F8E4M3FN:
  case PJRT_Buffer_Type_F8E5M2:
  // Unpacked: JAX hands sub-byte arrays over one element per byte.
  case PJRT_Buffer_Type_F4E2M1FN:
    return 1;
  case PJRT_Buffer_Type_S16:
  case PJRT_Buffer_Type_U16:
  case PJRT_Buffer_Type_F16:
  case PJRT_Buffer_Type_BF16:
    return 2;
  case PJRT_Buffer_Type_S32:
  case PJRT_Buffer_Type_U32:
  case PJRT_Buffer_Type_F32:
    return 4;
  case PJRT_Buffer_Type_S64:
  case PJRT_Buffer_Type_U64:
  case PJRT_Buffer_Type_F64:
    return 8;
  default:
    return 0;
  }
}

size_t elementCount(const std::vector<int64_t> &dims) {
  size_t n = 1;
  for (int64_t d : dims) n *= static_cast<size_t>(d);
  return n;
}

// XLA-compatible scalar helpers for the host interpreter.
// XLA's maximum/minimum propagate NaN and treat -0.0 < +0.0; std::max/min
// are operand-order dependent for NaN and ignore signed zero.
static float xlaMaxF32(float a, float b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  if (a == 0.0f && b == 0.0f)
    return std::signbit(a) ? b : a;  // -0.0 < +0.0
  return a > b ? a : b;
}

static float xlaMinF32(float a, float b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  if (a == 0.0f && b == 0.0f)
    return std::signbit(a) ? a : b;  // -0.0 wins for min
  return a < b ? a : b;
}

static double xlaMaxF64(double a, double b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  if (a == 0.0 && b == 0.0)
    return std::signbit(a) ? b : a;
  return a > b ? a : b;
}

static double xlaMinF64(double a, double b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  if (a == 0.0 && b == 0.0)
    return std::signbit(a) ? a : b;
  return a < b ? a : b;
}

// XLA's sign: NaN propagates, -0.0 maps to -0.0, +0.0 maps to +0.0.
static float xlaSignF32(float x) {
  if (std::isnan(x)) return x;
  if (x == 0.0f) return x;  // preserves -0.0
  return x > 0.0f ? 1.0f : -1.0f;
}

static double xlaSignF64(double x) {
  if (std::isnan(x)) return x;
  if (x == 0.0) return x;
  return x > 0.0 ? 1.0 : -1.0;
}

// Explicit ties-to-even rounding, independent of the process FP rounding
// mode (std::nearbyint honors the caller's rounding mode).
static float roundTiesEvenF32(float x) {
  if (!std::isfinite(x)) return x;
  // Round the magnitude and restore the sign with copysign. The previous
  // floor-based approach computed -1 + 1 = +0 for x = -0.5, losing the
  // negative-zero sign that IEEE 754 roundTiesToEven preserves.
  float ax = std::fabs(x);
  float r = std::floor(ax);
  float diff = ax - r;
  float result;
  if (diff > 0.5f) result = r + 1.0f;
  else if (diff < 0.5f) result = r;
  else result = std::fmod(r, 2.0f) == 0.0f ? r : r + 1.0f;
  return std::copysign(result, x);
}

static double roundTiesEvenF64(double x) {
  if (!std::isfinite(x)) return x;
  double ax = std::fabs(x);
  double r = std::floor(ax);
  double diff = ax - r;
  double result;
  if (diff > 0.5) result = r + 1.0;
  else if (diff < 0.5) result = r;
  else result = std::fmod(r, 2.0) == 0.0 ? r : r + 1.0;
  return std::copysign(result, x);
}

PJRT_Buffer *makeBuffer(ClientImpl *client, std::vector<int64_t> dims,
                        PJRT_Buffer_Type type, std::vector<uint8_t> data) {
  auto *impl = new BufferImpl();
  impl->dims = std::move(dims);
  impl->element_type = type;
  impl->data = std::move(data);
  impl->device = client->device_ptrs[0];
  impl->memory = client->memory_ptrs[0];
  return new PJRT_Buffer{impl};
}

PJRT_Error *pjrt_client_buffer_from_host_buffer(
    PJRT_Client_BufferFromHostBuffer_Args *args) {
  TRACE("BufferFromHostBuffer");
  CHECK_ARGS(args);
  size_t bytes_per = elementBytes(args->type);
  if (bytes_per == 0)
    return makeError(PJRT_Error_Code_UNIMPLEMENTED,
                     "unsupported PJRT_Buffer_Type in BufferFromHostBuffer");

  if (args->num_dims > 0 && args->dims == nullptr)
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                     "BufferFromHostBuffer: num_dims > 0 but dims is null");

  std::vector<int64_t> dims(args->dims, args->dims + args->num_dims);
  // Client-provided dims are untrusted: negative values would wrap to huge
  // size_t in elementCount, and an unchecked product can overflow into an
  // undersized allocation followed by an overflowing memcpy.
  size_t count = 1;
  for (int64_t d : dims) {
    if (d < 0)
      return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                       "BufferFromHostBuffer: negative dimension " +
                           std::to_string(d));
    if (d != 0 && count > std::numeric_limits<size_t>::max() /
                             static_cast<size_t>(d))
      return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                       "BufferFromHostBuffer: dimension product overflows");
    count *= static_cast<size_t>(d);
  }
  if (count > std::numeric_limits<size_t>::max() / bytes_per)
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                     "BufferFromHostBuffer: byte size overflows");

  // If byte_strides describes a row-major dense layout, treat as default.
  // Anything more exotic (transposed views, padded layouts) is S1+ work.
  if (args->num_byte_strides != 0 && args->byte_strides != nullptr) {
    int64_t expected = (int64_t)bytes_per;
    bool row_major = true;
    for (int64_t i = (int64_t)args->num_byte_strides - 1; i >= 0; --i) {
      if (args->byte_strides[i] != expected) { row_major = false; break; }
      expected *= dims[i];
    }
    if (!row_major)
      return makeError(
          PJRT_Error_Code_UNIMPLEMENTED,
          "non-row-major byte_strides not supported in BufferFromHostBuffer "
          "(v1)");
  }

  size_t total = count * bytes_per;
  if (total > 0 && args->data == nullptr)
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                     "BufferFromHostBuffer: data is null for a non-empty "
                     "buffer");
  std::vector<uint8_t> data(total);
  if (total > 0) std::memcpy(data.data(), args->data, total);

  auto *client = getImpl<ClientImpl>(args->client->impl);
  args->buffer = makeBuffer(client, std::move(dims), args->type, std::move(data));
  args->done_with_host_buffer = makeReadyEvent();
  return nullptr;
}

PJRT_Error *pjrt_buffer_increase_external_reference_count(
    PJRT_Buffer_IncreaseExternalReferenceCount_Args *args) {
  TRACE("Buffer_IncreaseExternalReferenceCount");
  CHECK_ARGS(args);
  getImpl<BufferImpl>(args->buffer->impl)->external_refs.fetch_add(1);
  return nullptr;
}

PJRT_Error *pjrt_buffer_decrease_external_reference_count(
    PJRT_Buffer_DecreaseExternalReferenceCount_Args *args) {
  TRACE("Buffer_DecreaseExternalReferenceCount");
  CHECK_ARGS(args);
  auto *buf = getImpl<BufferImpl>(args->buffer->impl);
  if (buf->external_refs.load() <= 0)
    return makeError(PJRT_Error_Code_FAILED_PRECONDITION,
                     "external reference count already zero");
  buf->external_refs.fetch_sub(1);
  // If this was the last external reference and the buffer was already
  // deleted, the deferred data release happens now.
  releaseBufferDataIfOrphaned(buf);
  return nullptr;
}

PJRT_Error *pjrt_buffer_opaque_device_memory_data_pointer(
    PJRT_Buffer_OpaqueDeviceMemoryDataPointer_Args *args) {
  TRACE("Buffer_OpaqueDeviceMemoryDataPointer");
  CHECK_ARGS(args);
  args->device_memory_ptr = getImpl<BufferImpl>(args->buffer->impl)->data.data();
  return nullptr;
}

PJRT_Error *pjrt_buffer_unsafe_pointer(PJRT_Buffer_UnsafePointer_Args *args) {
  TRACE("Buffer_UnsafePointer");
  CHECK_ARGS(args);
  args->buffer_pointer = reinterpret_cast<uintptr_t>(
      getImpl<BufferImpl>(args->buffer->impl)->data.data());
  return nullptr;
}

PJRT_Error *pjrt_buffer_destroy(PJRT_Buffer_Destroy_Args *args) {
  if (!args || !args->buffer) return nullptr;
  auto *impl = getImpl<BufferImpl>(args->buffer->impl);
  // Destroy frees the buffer object. If external references are still
  // outstanding the client is violating the API contract (Decrease must
  // come first), but the raw bytes may still be pointed at by NumPy /
  // DLPack users — park them until process exit rather than leave them
  // dangling.
  //
  // CRITICAL: do NOT delete `impl` while external references remain. A
  // later DecreaseExternalReferenceCount on this buffer would dereference
  // the freed impl (use-after-free). Instead, park both the data and the
  // impl until process exit. The impl is small (~200 bytes); leaking it
  // in this contract-violation case is safer than a UAF.
  if (impl->external_refs.load() > 0) {
    TRACE("Buffer_Destroy with outstanding external references — parking data and impl");
    std::lock_guard<std::mutex> lk(g_orphaned_buffer_data_mu);
    // Atomically claim the data release: exchange(true) returns the
    // previous value, so only one of {Delete, Decrease, Destroy} wins the
    // race to move/clear the data. A load()+store() pair would be a
    // check-then-act race against releaseBufferDataIfOrphaned's exchange.
    if (!impl->data_released.exchange(true)) {
      g_orphaned_buffer_data.push_back(std::move(impl->data));
    }
    g_orphaned_buffer_impls.push_back(impl);
    delete args->buffer;
    return nullptr;
  }
  delete impl;
  delete args->buffer;
  return nullptr;
}

PJRT_Error *pjrt_buffer_delete(PJRT_Buffer_Delete_Args *args) {
  CHECK_ARGS(args);
  auto *buf = getImpl<BufferImpl>(args->buffer->impl);
  buf->deleted.store(true);
  // The header contract: while external references are outstanding the raw
  // data "should not be deleted or moved" (NumPy/DLPack may hold pointers
  // into it). Defer the release until the count drops to zero — done here
  // when unreferenced, or in Decrease when the last reference goes away.
  releaseBufferDataIfOrphaned(buf);
  return nullptr;
}

PJRT_Error *pjrt_buffer_is_deleted(PJRT_Buffer_IsDeleted_Args *args) {
  CHECK_ARGS(args);
  args->is_deleted = getImpl<BufferImpl>(args->buffer->impl)->deleted;
  return nullptr;
}

PJRT_Error *pjrt_buffer_element_type(PJRT_Buffer_ElementType_Args *args) {
  CHECK_ARGS(args);
  args->type = getImpl<BufferImpl>(args->buffer->impl)->element_type;
  return nullptr;
}

PJRT_Error *pjrt_buffer_dimensions(PJRT_Buffer_Dimensions_Args *args) {
  CHECK_ARGS(args);
  auto *buf = getImpl<BufferImpl>(args->buffer->impl);
  args->dims = buf->dims.data();
  args->num_dims = buf->dims.size();
  return nullptr;
}

PJRT_Error *
pjrt_buffer_unpadded_dimensions(PJRT_Buffer_UnpaddedDimensions_Args *args) {
  CHECK_ARGS(args);
  auto *buf = getImpl<BufferImpl>(args->buffer->impl);
  args->unpadded_dims = buf->dims.data();
  args->num_dims = buf->dims.size();
  return nullptr;
}

PJRT_Error *pjrt_buffer_dynamic_dimension_indices(
    PJRT_Buffer_DynamicDimensionIndices_Args *args) {
  CHECK_ARGS(args);
  args->dynamic_dim_indices = nullptr;
  args->num_dynamic_dims = 0;
  return nullptr;
}

PJRT_Error *pjrt_buffer_on_device_size_in_bytes(
    PJRT_Buffer_OnDeviceSizeInBytes_Args *args) {
  CHECK_ARGS(args);
  auto *buf = getImpl<BufferImpl>(args->buffer->impl);
  args->on_device_size_in_bytes = buf->data.size();
  return nullptr;
}

PJRT_Error *pjrt_buffer_device(PJRT_Buffer_Device_Args *args) {
  CHECK_ARGS(args);
  args->device = getImpl<BufferImpl>(args->buffer->impl)->device;
  return nullptr;
}

PJRT_Error *pjrt_buffer_memory(PJRT_Buffer_Memory_Args *args) {
  CHECK_ARGS(args);
  args->memory = getImpl<BufferImpl>(args->buffer->impl)->memory;
  return nullptr;
}

PJRT_Error *pjrt_buffer_is_on_cpu(PJRT_Buffer_IsOnCpu_Args *args) {
  CHECK_ARGS(args);
  // The S0 buffer is just bytes on the host. Once SdkRuntime moves data onto
  // the fabric, we'll need to distinguish host vs. device storage.
  args->is_on_cpu = true;
  return nullptr;
}

PJRT_Error *pjrt_buffer_ready_event(PJRT_Buffer_ReadyEvent_Args *args) {
  CHECK_ARGS(args);
  args->event = makeReadyEvent();
  return nullptr;
}

PJRT_Error *pjrt_buffer_to_host_buffer(PJRT_Buffer_ToHostBuffer_Args *args) {
  CHECK_ARGS(args);
  auto *buf = getImpl<BufferImpl>(args->src->impl);
  if (buf->deleted)
    return makeError(PJRT_Error_Code_FAILED_PRECONDITION,
                     "ToHostBuffer on a deleted buffer");
  // Two-call protocol: if dst is null, the caller is asking for the required
  // size; we set dst_size and return without copying.
  if (args->dst == nullptr) {
    args->dst_size = buf->data.size();
    args->event = makeReadyEvent();
    return nullptr;
  }
  if (args->dst_size < buf->data.size())
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                     "ToHostBuffer dst_size too small");
  std::memcpy(args->dst, buf->data.data(), buf->data.size());
  args->event = makeReadyEvent();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Compile — parse stablehlo MLIR text, recognize the shape of the program,
// populate executable metadata. S1a: only identity (`return %arg0`) is
// recognized; everything else is a loud, source-mapped UNIMPLEMENTED (C3).
//===----------------------------------------------------------------------===//

// Convert an MLIR RankedTensorType element type into a PJRT_Buffer_Type.
// Anything we can't map → INVALID, which the caller treats as a loud-fail.
// Integer signedness must be preserved: `isInteger(w)` is width-only and
// would map ui32/ui64 onto S32/S64, silently reinterpreting every unsigned
// buffer (RNG keys, threefry state) as signed.
PJRT_Buffer_Type mlirElementToPjrtType(mlir::Type t) {
  if (t.isF32()) return PJRT_Buffer_Type_F32;
  if (t.isF16()) return PJRT_Buffer_Type_F16;
  if (t.isBF16()) return PJRT_Buffer_Type_BF16;
  if (t.isF64()) return PJRT_Buffer_Type_F64;
  if (auto it = mlir::dyn_cast<mlir::IntegerType>(t)) {
    unsigned w = it.getWidth();
    if (w == 1) return PJRT_Buffer_Type_PRED;
    // StableHLO spells signed integers signless (i32) and unsigned with a
    // ui prefix (ui32); explicit siN is accepted too. Both signed spellings
    // map to the S types.
    bool uns = it.isUnsigned();
    switch (w) {
    case 8:  return uns ? PJRT_Buffer_Type_U8  : PJRT_Buffer_Type_S8;
    case 16: return uns ? PJRT_Buffer_Type_U16 : PJRT_Buffer_Type_S16;
    case 32: return uns ? PJRT_Buffer_Type_U32 : PJRT_Buffer_Type_S32;
    case 64: return uns ? PJRT_Buffer_Type_U64 : PJRT_Buffer_Type_S64;
    default: return PJRT_Buffer_Type_INVALID;
    }
  }
  return PJRT_Buffer_Type_INVALID;
}

// Pretty-print an MLIR location for an error message. Falls back to the
// op's name when there's no real source location.
std::string locString(mlir::Operation *op) {
  std::string buf;
  llvm::raw_string_ostream os(buf);
  if (!mlir::isa<mlir::UnknownLoc>(op->getLoc()))
    op->getLoc().print(os);
  else
    os << op->getName().getStringRef();
  return os.str();
}

// Walk a parsed module and lower it to host bytecode. The CompileResult
// carries function-level metadata (input/output dtypes + shapes) and the
// top-level ProgramFragment. Region-bearing ops produce additional nested
// ProgramFragments that get stored on the HostInstruction.
struct CompileResult {
  std::vector<std::vector<int64_t>> input_dims;
  std::vector<PJRT_Buffer_Type> input_types;
  std::vector<std::vector<int64_t>> output_dims;
  std::vector<PJRT_Buffer_Type> output_types;
  ProgramFragment program;
};

// Extract tensor shape + element type from an MLIR type. Returns false on
// anything that isn't a ranked, statically-shaped tensor of a supported
// dtype — those are loud-fails in S1.
bool extractTensor(mlir::Type t, std::vector<int64_t> &dims,
                   PJRT_Buffer_Type &pjrt_t, std::string &err) {
  auto rt = mlir::dyn_cast<mlir::RankedTensorType>(t);
  if (!rt) {
    err = "argument or result is not a ranked tensor";
    return false;
  }
  if (!rt.hasStaticShape()) {
    err = "dynamic shapes not supported (v1)";
    return false;
  }
  pjrt_t = mlirElementToPjrtType(rt.getElementType());
  if (pjrt_t == PJRT_Buffer_Type_INVALID) {
    err = "unsupported tensor element type";
    return false;
  }
  dims.assign(rt.getShape().begin(), rt.getShape().end());
  return true;
}

// What kind of operand-arity pattern an op uses. Drives shape validation
// inside lowerOp without per-op duplication.
enum class OpShape {
  Constant,         // 0 operands, result materialized from a 'value' attr
  Broadcast,        // 1 operand, result has rank >= operand; broadcast_dimensions attr
  Convert,          // 1 operand, same shape, possibly different dtype
  Reshape,          // 1 operand, same element count + dtype, different shape
  Transpose,        // 1 operand, axes permuted per a 'permutation' attribute
  Slice,            // 1 operand, strided sub-tensor extraction
  Reduce,           // 2 operands (input, init), body region, dimensions attr
  Iota,             // 0 operands, with iota_dimension : i64 attribute
  Concatenate,      // 2+ operands of matching rank/dtype, with 'dimension'
  DotGeneral,       // 2 operands, four dim-list attributes
  Pad,              // 2 operands, three DenseI64ArrayAttrs (low/high/interior)
  DynamicSlice,     // 1 + R operands, slice_sizes DenseI64ArrayAttr
  DynamicUpdateSlice, // 2 + R operands; result shape = input shape
  Gather,             // 2 operands + multiple attrs (see HostOp::Gather doc)
  Sort,               // 1 operand + body region, dimension + is_stable attrs
  Scatter,            // 3 operands + body region + 4 dim-list + 1 i64 attrs
  Case,               // 1 index operand + N branch regions (implicit captures)
  ReduceWindow,       // 2 operands + body, window_dimensions + window_strides
  Convolution,        // 2 operands, dimension_numbers + many attributes
  IsFinite,           // 1 f32 operand, PRED result of same shape
  BitcastConvert,     // 1 operand, same byte count, possibly different dtype
  Reverse,            // 1 operand, dimensions DenseI64ArrayAttr
  BinarySameType,   // 2 same-type operands, same-type result (add/sub/mul)
  UnarySameType,    // 1 operand, same-type result (negate)
  TernarySelect,    // (pred:PRED, t:T, f:T) -> T
  BinaryCompare,    // (a:T, b:T) -> PRED, with a comparison_direction attr
};

struct OpRecognized {
  HostOp kind;
  OpShape shape;
};

// Map an MLIR op name to a HostOp + arity pattern. For `stablehlo.compare`
// the kind depends on the comparison_direction attribute; we resolve that
// inside lowerOp after this call.
std::optional<OpRecognized> recognizeOp(llvm::StringRef name) {
  if (name == "stablehlo.constant")
    return OpRecognized{HostOp::Constant, OpShape::Constant};
  if (name == "stablehlo.broadcast_in_dim")
    return OpRecognized{HostOp::BroadcastInDim, OpShape::Broadcast};
  if (name == "stablehlo.convert")
    return OpRecognized{HostOp::Convert, OpShape::Convert};
  if (name == "stablehlo.reshape")
    return OpRecognized{HostOp::Reshape, OpShape::Reshape};
  if (name == "stablehlo.transpose")
    return OpRecognized{HostOp::Transpose, OpShape::Transpose};
  if (name == "stablehlo.slice")
    return OpRecognized{HostOp::Slice, OpShape::Slice};
  if (name == "stablehlo.reduce")
    return OpRecognized{HostOp::ReduceAdd /* placeholder */, OpShape::Reduce};
  if (name == "stablehlo.iota")
    return OpRecognized{HostOp::Iota, OpShape::Iota};
  if (name == "stablehlo.concatenate")
    return OpRecognized{HostOp::Concatenate, OpShape::Concatenate};
  if (name == "stablehlo.dot_general")
    return OpRecognized{HostOp::DotGeneral, OpShape::DotGeneral};
  if (name == "stablehlo.pad")
    return OpRecognized{HostOp::Pad, OpShape::Pad};
  if (name == "stablehlo.dynamic_slice")
    return OpRecognized{HostOp::DynamicSlice, OpShape::DynamicSlice};
  if (name == "stablehlo.dynamic_update_slice")
    return OpRecognized{HostOp::DynamicUpdateSlice,
                        OpShape::DynamicUpdateSlice};
  if (name == "stablehlo.gather")
    return OpRecognized{HostOp::Gather, OpShape::Gather};
  if (name == "stablehlo.sort")
    return OpRecognized{HostOp::SortAsc /* placeholder */, OpShape::Sort};
  if (name == "stablehlo.scatter")
    return OpRecognized{HostOp::ScatterReplace /* placeholder */,
                        OpShape::Scatter};
  if (name == "stablehlo.reduce_window")
    return OpRecognized{HostOp::ReduceWindowAdd /* placeholder */,
                        OpShape::ReduceWindow};
  if (name == "stablehlo.convolution")
    return OpRecognized{HostOp::Convolution, OpShape::Convolution};
  // Binary same-type
  if (name == "stablehlo.add")
    return OpRecognized{HostOp::Add, OpShape::BinarySameType};
  if (name == "stablehlo.multiply")
    return OpRecognized{HostOp::Multiply, OpShape::BinarySameType};
  if (name == "stablehlo.subtract")
    return OpRecognized{HostOp::Subtract, OpShape::BinarySameType};
  if (name == "stablehlo.divide")
    return OpRecognized{HostOp::Divide, OpShape::BinarySameType};
  if (name == "stablehlo.maximum")
    return OpRecognized{HostOp::Maximum, OpShape::BinarySameType};
  if (name == "stablehlo.minimum")
    return OpRecognized{HostOp::Minimum, OpShape::BinarySameType};
  if (name == "stablehlo.power")
    return OpRecognized{HostOp::Power, OpShape::BinarySameType};
  // Unary same-type
  if (name == "stablehlo.negate")
    return OpRecognized{HostOp::Negate, OpShape::UnarySameType};
  if (name == "stablehlo.abs")
    return OpRecognized{HostOp::Abs, OpShape::UnarySameType};
  if (name == "stablehlo.exponential")
    return OpRecognized{HostOp::Exponential, OpShape::UnarySameType};
  if (name == "stablehlo.log")
    return OpRecognized{HostOp::Log, OpShape::UnarySameType};
  if (name == "stablehlo.tanh")
    return OpRecognized{HostOp::Tanh, OpShape::UnarySameType};
  if (name == "stablehlo.rsqrt")
    return OpRecognized{HostOp::Rsqrt, OpShape::UnarySameType};
  if (name == "stablehlo.sqrt")
    return OpRecognized{HostOp::Sqrt, OpShape::UnarySameType};
  if (name == "stablehlo.sign")
    return OpRecognized{HostOp::Sign, OpShape::UnarySameType};
  if (name == "stablehlo.floor")
    return OpRecognized{HostOp::Floor, OpShape::UnarySameType};
  if (name == "stablehlo.ceil")
    return OpRecognized{HostOp::Ceil, OpShape::UnarySameType};
  if (name == "stablehlo.sine")
    return OpRecognized{HostOp::Sine, OpShape::UnarySameType};
  if (name == "stablehlo.cosine")
    return OpRecognized{HostOp::Cosine, OpShape::UnarySameType};
  if (name == "stablehlo.logistic")
    return OpRecognized{HostOp::Logistic, OpShape::UnarySameType};
  // PRED-typed logical ops share BinarySameType/UnarySameType but the
  // validators allow PRED operands when the kind says so.
  if (name == "stablehlo.and")
    return OpRecognized{HostOp::And, OpShape::BinarySameType};
  if (name == "stablehlo.or")
    return OpRecognized{HostOp::Or, OpShape::BinarySameType};
  if (name == "stablehlo.xor")
    return OpRecognized{HostOp::Xor, OpShape::BinarySameType};
  if (name == "stablehlo.not")
    return OpRecognized{HostOp::Not, OpShape::UnarySameType};
  if (name == "stablehlo.is_finite")
    return OpRecognized{HostOp::IsFinite, OpShape::IsFinite};
  if (name == "stablehlo.bitcast_convert")
    return OpRecognized{HostOp::BitcastConvert, OpShape::BitcastConvert};
  if (name == "stablehlo.reverse")
    return OpRecognized{HostOp::Reverse, OpShape::Reverse};
  // Additional math
  if (name == "stablehlo.atan2")
    return OpRecognized{HostOp::Atan2, OpShape::BinarySameType};
  if (name == "stablehlo.cosh")
    return OpRecognized{HostOp::Cosh, OpShape::UnarySameType};
  if (name == "stablehlo.sinh")
    return OpRecognized{HostOp::Sinh, OpShape::UnarySameType};
  if (name == "stablehlo.exponential_minus_one")
    return OpRecognized{HostOp::Expm1, OpShape::UnarySameType};
  if (name == "stablehlo.log_plus_one")
    return OpRecognized{HostOp::Log1p, OpShape::UnarySameType};
  // stablehlo doesn't have erf as a primitive but JAX may emit it; accept
  // both `stablehlo.erf` and the longer-form just in case.
  if (name == "stablehlo.erf")
    return OpRecognized{HostOp::Erf, OpShape::UnarySameType};
  // Bitwise shifts (integer-only). Same BinarySameType shape; the
  // validator (which already accepts integer dtypes for non-pred ops)
  // takes care of operand/result agreement.
  if (name == "stablehlo.shift_left")
    return OpRecognized{HostOp::ShiftLeft, OpShape::BinarySameType};
  if (name == "stablehlo.shift_right_arithmetic")
    return OpRecognized{HostOp::ShiftRightArithmetic,
                        OpShape::BinarySameType};
  if (name == "stablehlo.shift_right_logical")
    return OpRecognized{HostOp::ShiftRightLogical, OpShape::BinarySameType};
  // Ternary clamp(min, x, max): three operands sharing shape+dtype with
  // the result. Reuse TernarySelect's shape; the validator then takes a
  // clamp-specific path that doesn't require a PRED first operand.
  if (name == "stablehlo.clamp")
    return OpRecognized{HostOp::Clamp, OpShape::TernarySelect};
  if (name == "stablehlo.round_nearest_even")
    return OpRecognized{HostOp::RoundNearestEven, OpShape::UnarySameType};
  if (name == "stablehlo.round_nearest_afz")
    return OpRecognized{HostOp::RoundNearestAfz, OpShape::UnarySameType};
  if (name == "stablehlo.remainder")
    return OpRecognized{HostOp::Remainder, OpShape::BinarySameType};
  // Ternary / compare
  if (name == "stablehlo.select")
    return OpRecognized{HostOp::Select, OpShape::TernarySelect};
  if (name == "stablehlo.compare")
    return OpRecognized{HostOp::CompareEq /* placeholder */,
                        OpShape::BinaryCompare};
  return std::nullopt;
}

// One canonical list of supported op names, kept next to recognizeOp so the
// loud-fail error message and the recognizer can't drift apart.
constexpr const char *kSupportedOpsMsg =
    "S1c: identity + stablehlo.{constant, broadcast_in_dim, convert, reshape, "
    "transpose, slice, reduce, iota, concatenate, dot_general, pad, "
    "dynamic_slice, dynamic_update_slice, gather, sort, scatter, while, case, reduce_window, convolution, add, multiply, "
    "subtract, divide, maximum, minimum, power, negate, abs, exponential, "
    "log, tanh, rsqrt, sqrt, sign, floor, ceil, sine, cosine, logistic, "
    "select, compare, and, or, xor, not, is_finite, bitcast_convert, "
    "reverse, atan2, cosh, sinh, exponential_minus_one, log_plus_one, erf}";

// stablehlo.compare's comparison_direction string → HostOp variant.
// Returns nullopt for an unknown direction.
std::optional<HostOp> compareDirectionToKind(llvm::StringRef d) {
  if (d == "EQ") return HostOp::CompareEq;
  if (d == "NE") return HostOp::CompareNe;
  if (d == "LT") return HostOp::CompareLt;
  if (d == "LE") return HostOp::CompareLe;
  if (d == "GT") return HostOp::CompareGt;
  if (d == "GE") return HostOp::CompareGe;
  return std::nullopt;
}

// Try to lower one MLIR op into a HostInstruction. Returns "" on success,
// or an error message ready to be reported to the caller.
//
// On success, the op's result Value is registered in `ssa` with the next
// available SSA index and the instruction is appended to `result`.
// Forward declaration so lowerOp can dispatch to lowerWhile.
std::string lowerOp(mlir::Operation &op,
                    llvm::DenseMap<mlir::Value, int> &ssa,
                    const std::string &funcName,
                    ProgramFragment &program);

// Walk a region; collect each Value that the region reads but that is
// defined outside it. Order is "first-use" within the region's op walk and
// is deduplicated. Used by region-bearing ops that admit implicit captures
// (case/if). The caller maps each captured Value to an inner SSA index.
std::vector<mlir::Value> collectRegionCaptures(mlir::Region &region) {
  std::vector<mlir::Value> caps;
  llvm::DenseSet<mlir::Value> seen;
  region.walk([&](mlir::Operation *op) {
    for (mlir::Value operand : op->getOperands()) {
      // Is `operand` defined inside `region`? Walk from its defining
      // op/block-arg up the region tree.
      mlir::Region *defRegion = nullptr;
      if (mlir::Operation *defOp = operand.getDefiningOp())
        defRegion = defOp->getParentRegion();
      else if (auto ba = mlir::dyn_cast<mlir::BlockArgument>(operand))
        defRegion = ba.getOwner()->getParent();
      bool insideRegion = false;
      for (mlir::Region *r = defRegion; r; r = r->getParentRegion()) {
        if (r == &region) {
          insideRegion = true;
          break;
        }
      }
      if (!insideRegion && seen.insert(operand).second)
        caps.push_back(operand);
    }
  });
  return caps;
}

// Lower an MLIR region (a single block, possibly with block args) into a
// ProgramFragment. The block args become SSA 0..N-1 in the fragment's own
// SSA space; subsequent ops emit successive indices. The terminator must be
// stablehlo.return; its operands populate `out.output_ssa`.
//
// `context` is used for error messages — it should be a bare function-name-
// like string (e.g. "main while cond"); lowerOp adds the "@" prefix.
// Inline a func.call into the current ProgramFragment by lowering the
// callee body with the callee's block args bound to the call's operand
// SSA indices, then publishing the callee's return values into the caller
// map at the call's result Values. Returns "" on success. This is shared
// between the top-level @main walker and lowerRegion so func.call works
// inside while/case/reduce bodies too.
// `depth` bounds recursive inlining: a recursive func.call cycle would
// otherwise recurse until stack exhaustion instead of producing a typed
// error.
//
// A thread_local counter is shared between inlineFuncCall and the
// stablehlo.composite decomposition path inside lowerOp, so that
// func.call/composite cycles cannot reset the budget by alternating
// between the two paths.
thread_local int g_inlineDepth = 0;
constexpr int kMaxInlineDepth = 64;

struct InlineDepthGuard {
  InlineDepthGuard() { ++g_inlineDepth; }
  ~InlineDepthGuard() { --g_inlineDepth; }
  bool exceeded() const { return g_inlineDepth > kMaxInlineDepth; }
};

std::string inlineFuncCall(mlir::func::CallOp call,
                           llvm::DenseMap<mlir::Value, int> &localSsa,
                           const std::string &fname,
                           ProgramFragment &program,
                           int depth = 0);

// Like lowerRegion but also accepts implicit captures: the region may
// reference outer SSA values. Captures get pre-bound to inner SSA slots
// 0..K-1, and `caps_outer` is populated with their outer SSA indices in
// parallel. Block args land at slots K..K+N-1.
std::string lowerRegionWithCaptures(mlir::Region &region,
                                    const std::string &context,
                                    const llvm::DenseMap<mlir::Value, int> &outer_ssa,
                                    ProgramFragment &out,
                                    std::vector<int> &caps_outer);

std::string lowerRegion(mlir::Region &region,
                        const std::string &context,
                        ProgramFragment &out) {
  if (region.getBlocks().size() != 1)
    return "@" + context + ": region must be a single block";
  mlir::Block &block = region.front();
  llvm::DenseMap<mlir::Value, int> ssa;
  for (mlir::BlockArgument arg : block.getArguments())
    ssa[arg] = out.num_ssa++;
  // Iterate ops; treat stablehlo.return as the terminator. Block::
  // without_terminator() / getTerminator() rely on the op being registered
  // as a terminator, which isn't true for our unregistered stablehlo dialect.
  mlir::Operation *term = nullptr;
  for (mlir::Operation &op : block.getOperations()) {
    if (op.getName().getStringRef() == "stablehlo.return") {
      term = &op;
      break;
    }
    if (auto call = mlir::dyn_cast<mlir::func::CallOp>(&op)) {
      if (auto e = inlineFuncCall(call, ssa, context, out); !e.empty())
        return e;
      continue;
    }
    std::string err = lowerOp(op, ssa, context, out);
    if (!err.empty()) return err;
  }
  if (!term)
    return "@" + context + ": region missing stablehlo.return terminator";
  for (mlir::Value v : term->getOperands()) {
    auto it = ssa.find(v);
    if (it == ssa.end())
      return "@" + context + ": return operand is not a known SSA value at " +
             locString(term);
    out.output_ssa.push_back(it->second);
  }
  return "";
}

std::string lowerRegionWithCaptures(
    mlir::Region &region, const std::string &context,
    const llvm::DenseMap<mlir::Value, int> &outer_ssa,
    ProgramFragment &out, std::vector<int> &caps_outer) {
  if (region.getBlocks().size() != 1)
    return "@" + context + ": region must be a single block";
  mlir::Block &block = region.front();
  // Collect implicit captures (values used inside but defined outside).
  auto caps = collectRegionCaptures(region);
  caps_outer.clear();
  caps_outer.reserve(caps.size());
  llvm::DenseMap<mlir::Value, int> ssa;
  for (mlir::Value v : caps) {
    auto it = outer_ssa.find(v);
    if (it == outer_ssa.end())
      return "@" + context + ": captured value not in outer SSA at " +
             locString(region.getParentOp());
    caps_outer.push_back(it->second);
    ssa[v] = out.num_ssa++;
  }
  // Block args follow the captures in the inner SSA space.
  for (mlir::BlockArgument arg : block.getArguments())
    ssa[arg] = out.num_ssa++;
  mlir::Operation *term = nullptr;
  for (mlir::Operation &op : block.getOperations()) {
    if (op.getName().getStringRef() == "stablehlo.return") {
      term = &op;
      break;
    }
    if (auto call = mlir::dyn_cast<mlir::func::CallOp>(&op)) {
      if (auto e = inlineFuncCall(call, ssa, context, out); !e.empty())
        return e;
      continue;
    }
    if (auto e = lowerOp(op, ssa, context, out); !e.empty()) return e;
  }
  if (!term)
    return "@" + context + ": region missing stablehlo.return terminator";
  for (mlir::Value v : term->getOperands()) {
    auto it = ssa.find(v);
    if (it == ssa.end())
      return "@" + context + ": return operand is not a known SSA value at " +
             locString(term);
    out.output_ssa.push_back(it->second);
  }
  return "";
}

std::string inlineFuncCall(mlir::func::CallOp call,
                           llvm::DenseMap<mlir::Value, int> &localSsa,
                           const std::string &fname,
                           ProgramFragment &program,
                           int depth) {
  // Bound recursive inlining using the shared thread_local counter. This
  // covers both direct func.call recursion and func.call/composite cycles
  // (the composite path inside lowerOp uses the same counter).
  InlineDepthGuard depthGuard;
  if (depthGuard.exceeded())
    return "@" + fname + ": func.call inlining depth exceeds " +
           std::to_string(kMaxInlineDepth) + " (recursive "
           "or mutually recursive functions are not supported) at " +
           locString(call.getOperation());
  // Walk up to the enclosing module to look up the callee by symbol.
  mlir::Operation *parent = call.getOperation();
  while (parent && !mlir::isa<mlir::ModuleOp>(parent))
    parent = parent->getParentOp();
  if (!parent)
    return "@" + fname + ": func.call has no enclosing module at " +
           locString(call.getOperation());
  auto module = mlir::cast<mlir::ModuleOp>(parent);
  auto callee = module.lookupSymbol<mlir::func::FuncOp>(call.getCallee());
  if (!callee)
    return "@" + fname + ": func.call to unknown callee '@" +
           call.getCallee().str() + "' at " + locString(call.getOperation());
  if (callee.getBlocks().size() != 1)
    return "@" + fname + ": callee '@" + callee.getName().str() +
           "' must have exactly one block at " + locString(call.getOperation());
  if (callee.getNumArguments() != call.getNumOperands())
    return "@" + fname + ": func.call to '@" + callee.getName().str() +
           "' operand count mismatch at " + locString(call.getOperation());
  llvm::DenseMap<mlir::Value, int> calleeSsa;
  for (mlir::BlockArgument carg : callee.getArguments()) {
    mlir::Value v = call.getOperand(carg.getArgNumber());
    auto it = localSsa.find(v);
    if (it == localSsa.end())
      return "@" + fname + ": func.call operand " +
             std::to_string(carg.getArgNumber()) +
             " is not a known SSA value at " + locString(call.getOperation());
    calleeSsa[carg] = it->second;
  }
  mlir::Block &calleeBlk = callee.getBlocks().front();
  // Process the callee body — inlining nested func.calls recursively.
  mlir::Operation *term = nullptr;
  for (mlir::Operation &cop : calleeBlk.getOperations()) {
    if (mlir::isa<mlir::func::ReturnOp>(&cop)) { term = &cop; break; }
    if (auto nested = mlir::dyn_cast<mlir::func::CallOp>(&cop)) {
      if (auto e = inlineFuncCall(nested, calleeSsa,
                                  callee.getName().str(), program,
                                  depth + 1);
          !e.empty()) return e;
      continue;
    }
    if (auto e = lowerOp(cop, calleeSsa, callee.getName().str(), program);
        !e.empty()) return e;
  }
  if (!term)
    return "@" + fname + ": callee '@" + callee.getName().str() +
           "' must end in func.return at " + locString(call.getOperation());
  auto cret = mlir::cast<mlir::func::ReturnOp>(term);
  if (cret.getNumOperands() != call.getNumResults())
    return "@" + fname + ": func.call result count mismatch with "
           "callee return at " + locString(call.getOperation());
  for (unsigned r = 0; r < call.getNumResults(); ++r) {
    mlir::Value rv = cret.getOperand(r);
    auto it = calleeSsa.find(rv);
    if (it == calleeSsa.end())
      return "@" + fname + ": callee return operand " + std::to_string(r) +
             " is not a known SSA value at " + locString(call.getOperation());
    localSsa[call.getResult(r)] = it->second;
  }
  return "";
}

// stablehlo.while: N state operands, N results, cond+body regions sharing
// the state's types. Handled separately from the single-result flow.
std::string lowerWhile(mlir::Operation &op,
                       llvm::DenseMap<mlir::Value, int> &ssa,
                       const std::string &funcName,
                       ProgramFragment &program) {
  unsigned N = op.getNumOperands();
  if (N == 0)
    return "@" + funcName + ": 'stablehlo.while' needs at least 1 state "
           "operand at " + locString(&op);
  if (op.getNumResults() != N)
    return "@" + funcName + ": 'stablehlo.while' result arity (" +
           std::to_string(op.getNumResults()) + ") != operand arity (" +
           std::to_string(N) + ") at " + locString(&op);
  if (op.getNumRegions() != 2)
    return "@" + funcName + ": 'stablehlo.while' needs 2 regions (cond, "
           "body) at " + locString(&op);
  // State element types must match between operand and result.
  for (unsigned i = 0; i < N; ++i) {
    if (op.getOperand(i).getType() != op.getResult(i).getType())
      return "@" + funcName + ": 'stablehlo.while' state[" +
             std::to_string(i) + "] type mismatch between operand and "
             "result at " + locString(&op);
  }
  // Each state slot must be a ranked tensor with a supported dtype. The
  // executor reads/writes state via byte-copy so any element type works.
  for (unsigned i = 0; i < N; ++i) {
    std::vector<int64_t> dims;
    PJRT_Buffer_Type elem;
    std::string err;
    if (!extractTensor(op.getOperand(i).getType(), dims, elem, err))
      return "@" + funcName + ": 'stablehlo.while' state[" +
             std::to_string(i) + "]: " + err + " at " + locString(&op);
    if (!isFloatLike(elem) && !isIntegerLike(elem) &&
        elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.while' state[" +
             std::to_string(i) + "] has unsupported dtype at " + locString(&op);
  }

  HostInstruction ins;
  ins.kind = HostOp::While;
  // Record operand SSAs (= initial state).
  for (mlir::Value operand : op.getOperands()) {
    auto it = ssa.find(operand);
    if (it == ssa.end())
      return "@" + funcName + ": 'stablehlo.while' operand is not a known "
             "SSA value at " + locString(&op);
    ins.operand_ssa.push_back(it->second);
  }
  // Lower cond + body regions. Each region's captures (outer values it
  // references implicitly) get pre-bound to inner SSA 0..K-1, then block
  // args (the state) land at K..K+N-1.
  ins.cond_program = std::make_shared<ProgramFragment>();
  ins.body_program = std::make_shared<ProgramFragment>();
  std::string ctx = funcName + " while cond";
  if (auto e = lowerRegionWithCaptures(op.getRegion(0), ctx, ssa,
                                       *ins.cond_program,
                                       ins.while_cond_captures); !e.empty())
    return e;
  ctx = funcName + " while body";
  if (auto e = lowerRegionWithCaptures(op.getRegion(1), ctx, ssa,
                                       *ins.body_program,
                                       ins.while_body_captures); !e.empty())
    return e;
  // Validate cond returns 1 scalar PRED; body returns N values matching state.
  if (ins.cond_program->output_ssa.size() != 1)
    return "@" + funcName + ": 'stablehlo.while' cond must return exactly 1 "
           "scalar PRED at " + locString(&op);
  if (ins.body_program->output_ssa.size() != N)
    return "@" + funcName + ": 'stablehlo.while' body must return " +
           std::to_string(N) + " values matching the state arity at " +
           locString(&op);

  // Allocate N result SSAs and register each Result Value with one of them.
  for (unsigned i = 0; i < N; ++i) {
    int sid = program.num_ssa++;
    ins.result_ssas.push_back(sid);
    ssa[op.getResult(i)] = sid;
  }
  // Default single-result fields: use the first result's metadata so the
  // shared ProgramFragment storage looks sane. The runtime While arm
  // bypasses the default per-instruction allocation.
  ins.result_ssa = ins.result_ssas[0];
  std::vector<int64_t> first_dims;
  PJRT_Buffer_Type first_elem;
  std::string err;
  if (!extractTensor(op.getResult(0).getType(), first_dims, first_elem, err))
    return "@" + funcName + ": 'stablehlo.while' result[0]: " + err + " at " +
           locString(&op);
  ins.dims = first_dims;
  ins.elem_type = first_elem;
  program.instructions.push_back(std::move(ins));
  return "";
}

// Lower stablehlo.case: 1 index operand + N branch regions. v1 supports
// single-result case (the result of the selected branch). Each branch's
// implicit captures (outer SSA values referenced inside) are collected and
// pre-bound to inner SSA indices 0..K-1 in the branch's local SSA space.
std::string lowerCase(mlir::Operation &op,
                      llvm::DenseMap<mlir::Value, int> &ssa,
                      const std::string &funcName,
                      ProgramFragment &program) {
  if (op.getNumOperands() != 1)
    return "@" + funcName + ": 'stablehlo.case' expects 1 index operand at " +
           locString(&op);
  std::vector<int64_t> idx_dims;
  PJRT_Buffer_Type idx_elem;
  std::string err;
  if (!extractTensor(op.getOperand(0).getType(), idx_dims, idx_elem, err))
    return "@" + funcName + ": 'stablehlo.case' index: " + err + " at " +
           locString(&op);
  if (!idx_dims.empty() ||
      (idx_elem != PJRT_Buffer_Type_S32 && idx_elem != PJRT_Buffer_Type_S64))
    return "@" + funcName + ": 'stablehlo.case' index must be a scalar i32 "
           "or i64 at " + locString(&op);
  unsigned NR = op.getNumResults();
  if (NR == 0)
    return "@" + funcName + ": 'stablehlo.case' needs at least 1 result at "
           + locString(&op);
  // Capture each result's shape + dtype for branch-return-type validation.
  std::vector<std::vector<int64_t>> res_dims_per(NR);
  std::vector<PJRT_Buffer_Type> res_elem_per(NR);
  for (unsigned i = 0; i < NR; ++i) {
    if (!extractTensor(op.getResult(i).getType(), res_dims_per[i],
                       res_elem_per[i], err))
      return "@" + funcName + ": 'stablehlo.case' result " +
             std::to_string(i) + ": " + err + " at " + locString(&op);
  }

  HostInstruction ins;
  ins.kind = HostOp::Case;
  // For the default fields use the first result's metadata (the runtime
  // Case arm bypasses the per-instruction allocation path).
  ins.dims = res_dims_per[0];
  ins.elem_type = res_elem_per[0];
  ins.operand_ssa.push_back(ssa[op.getOperand(0)]);  // the index

  if (op.getNumRegions() < 1)
    return "@" + funcName + ": 'stablehlo.case' needs at least 1 branch at " +
           locString(&op);
  ins.case_branches.reserve(op.getNumRegions());
  ins.case_captures.reserve(op.getNumRegions());
  for (unsigned bi = 0; bi < op.getNumRegions(); ++bi) {
    mlir::Region &br = op.getRegion(bi);
    if (br.getBlocks().size() != 1)
      return "@" + funcName + ": 'stablehlo.case' branch " +
             std::to_string(bi) + " must be a single block at " +
             locString(&op);
    mlir::Block &block = br.front();
    if (block.getNumArguments() != 0)
      return "@" + funcName + ": 'stablehlo.case' branch " +
             std::to_string(bi) + " must have 0 block args (case uses "
             "implicit captures) at " + locString(&op);
    // Collect captures and bind them to inner SSA 0..K-1.
    auto caps = collectRegionCaptures(br);
    std::vector<int> caps_outer;
    caps_outer.reserve(caps.size());
    for (mlir::Value v : caps) {
      auto it = ssa.find(v);
      if (it == ssa.end())
        return "@" + funcName + ": 'stablehlo.case' branch " +
               std::to_string(bi) + " captured value not in outer SSA at " +
               locString(&op);
      caps_outer.push_back(it->second);
    }
    auto frag = std::make_shared<ProgramFragment>();
    llvm::DenseMap<mlir::Value, int> inner_ssa;
    for (size_t k = 0; k < caps.size(); ++k)
      inner_ssa[caps[k]] = frag->num_ssa++;
    std::string ctx = funcName + " case branch " + std::to_string(bi);
    mlir::Operation *term = nullptr;
    for (mlir::Operation &iop : block.getOperations()) {
      if (iop.getName().getStringRef() == "stablehlo.return") {
        term = &iop;
        break;
      }
      if (auto e = lowerOp(iop, inner_ssa, ctx, *frag); !e.empty())
        return e;
    }
    if (!term)
      return "@" + ctx + ": missing stablehlo.return terminator";
    if (term->getNumOperands() != NR)
      return "@" + ctx + ": return arity (" +
             std::to_string(term->getNumOperands()) + ") must equal case "
             "result arity (" + std::to_string(NR) + ") at " +
             locString(term);
    for (unsigned ri = 0; ri < NR; ++ri) {
      mlir::Value rv = term->getOperand(ri);
      auto rit = inner_ssa.find(rv);
      if (rit == inner_ssa.end())
        return "@" + ctx + ": return operand " + std::to_string(ri) +
               " is not a known SSA value at " + locString(term);
      frag->output_ssa.push_back(rit->second);
      // Validate the branch result type matches the case result.
      std::vector<int64_t> bd;
      PJRT_Buffer_Type be;
      std::string er;
      if (!extractTensor(rv.getType(), bd, be, er))
        return "@" + ctx + ": return type " + std::to_string(ri) + ": " +
               er + " at " + locString(term);
      if (bd != res_dims_per[ri] || be != res_elem_per[ri])
        return "@" + ctx + ": return type " + std::to_string(ri) +
               " must match the case result type at " + locString(term);
    }
    ins.case_branches.push_back(std::move(frag));
    ins.case_captures.push_back(std::move(caps_outer));
  }

  // Allocate NR result SSAs and bind each Result Value to one of them.
  for (unsigned i = 0; i < NR; ++i) {
    int sid = program.num_ssa++;
    ins.result_ssas.push_back(sid);
    ssa[op.getResult(i)] = sid;
  }
  ins.result_ssa = ins.result_ssas[0];
  program.instructions.push_back(std::move(ins));
  return "";
}

// Variadic reduce — N inputs + N inits, body returns N values. Used for
// JAX argmax/argmin / paired value+index reductions. The body is stored as
// a ProgramFragment that takes 2N scalar inputs (the current accumulator
// state followed by the per-position element from each input tensor) and
// returns N scalar outputs (the new state).
std::string lowerReduceVariadic(mlir::Operation &op,
                                llvm::DenseMap<mlir::Value, int> &ssa,
                                const std::string &funcName,
                                ProgramFragment &program) {
  unsigned NR = op.getNumResults();
  unsigned NO = op.getNumOperands();
  if (NO != 2 * NR)
    return "@" + funcName + ": variadic 'stablehlo.reduce' expects 2N "
           "operands (N inputs + N inits) for N=" + std::to_string(NR) +
           " results, got " + std::to_string(NO) + " at " + locString(&op);
  if (op.getNumRegions() != 1)
    return "@" + funcName + ": 'stablehlo.reduce' needs 1 body region at " +
           locString(&op);

  // Per-input dims + elem type. All inputs must share dims.
  std::vector<std::vector<int64_t>> in_dims(NR);
  std::vector<PJRT_Buffer_Type> in_elem(NR);
  for (unsigned k = 0; k < NR; ++k) {
    std::string err;
    if (!extractTensor(op.getOperand(k).getType(), in_dims[k], in_elem[k],
                       err))
      return "@" + funcName + ": 'stablehlo.reduce' input " +
             std::to_string(k) + ": " + err + " at " + locString(&op);
    if (k > 0 && in_dims[k] != in_dims[0])
      return "@" + funcName + ": 'stablehlo.reduce' all inputs must share "
             "the same shape at " + locString(&op);
  }
  // Each init must be a scalar of the matching input's dtype.
  for (unsigned k = 0; k < NR; ++k) {
    std::vector<int64_t> d;
    PJRT_Buffer_Type t;
    std::string err;
    if (!extractTensor(op.getOperand(NR + k).getType(), d, t, err))
      return "@" + funcName + ": 'stablehlo.reduce' init " +
             std::to_string(k) + ": " + err + " at " + locString(&op);
    if (!d.empty() || t != in_elem[k])
      return "@" + funcName + ": 'stablehlo.reduce' init " +
             std::to_string(k) + " must be a scalar of input " +
             std::to_string(k) + "'s dtype at " + locString(&op);
  }
  // Reduction dimensions.
  auto dimsAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
  if (!dimsAttr)
    return "@" + funcName + ": 'stablehlo.reduce' missing 'dimensions' "
           "DenseI64ArrayAttr at " + locString(&op);
  std::vector<int64_t> red_dims(dimsAttr.asArrayRef().begin(),
                                dimsAttr.asArrayRef().end());
  int64_t R = (int64_t)in_dims[0].size();
  std::vector<bool> is_red(R, false);
  for (int64_t d : red_dims) {
    if (d < 0 || d >= R)
      return "@" + funcName + ": 'stablehlo.reduce' dimension " +
             std::to_string(d) + " out of range at " + locString(&op);
    if (is_red[d])
      return "@" + funcName + ": 'stablehlo.reduce' duplicate reduction "
             "dim " + std::to_string(d) + " at " + locString(&op);
    is_red[d] = true;
  }
  std::sort(red_dims.begin(), red_dims.end());

  // Expected result shape = input shape minus reduce dims.
  std::vector<int64_t> exp_out_dims;
  for (int64_t i = 0; i < R; ++i)
    if (!is_red[i]) exp_out_dims.push_back(in_dims[0][i]);
  for (unsigned k = 0; k < NR; ++k) {
    std::vector<int64_t> rd;
    PJRT_Buffer_Type re;
    std::string err;
    if (!extractTensor(op.getResult(k).getType(), rd, re, err))
      return "@" + funcName + ": 'stablehlo.reduce' result " +
             std::to_string(k) + ": " + err + " at " + locString(&op);
    if (rd != exp_out_dims || re != in_elem[k])
      return "@" + funcName + ": 'stablehlo.reduce' result " +
             std::to_string(k) + " shape/dtype mismatch (input has " +
             std::to_string(in_dims[0].size()) + " dims; reducing " +
             std::to_string(red_dims.size()) + ") at " + locString(&op);
  }

  HostInstruction ins;
  ins.kind = HostOp::ReduceVariadic;
  // operand_ssa = [N input SSAs, N init SSAs]
  for (unsigned i = 0; i < NO; ++i) {
    auto it = ssa.find(op.getOperand(i));
    if (it == ssa.end())
      return "@" + funcName + ": 'stablehlo.reduce' operand " +
             std::to_string(i) + " is not a known SSA value at " +
             locString(&op);
    ins.operand_ssa.push_back(it->second);
  }
  ins.input_dims = in_dims[0];
  ins.reduce_dimensions = std::move(red_dims);
  for (unsigned k = 0; k < NR; ++k) {
    ins.per_result_elem.push_back(in_elem[k]);
    ins.per_result_dims.push_back(exp_out_dims);
  }
  // Body region — 2N scalar args, returns N scalars.
  ins.body_program = std::make_shared<ProgramFragment>();
  if (auto e = lowerRegion(op.getRegion(0), funcName + " reduce body",
                           *ins.body_program); !e.empty())
    return e;
  if (ins.body_program->output_ssa.size() != NR)
    return "@" + funcName + ": 'stablehlo.reduce' body must return " +
           std::to_string(NR) + " values at " + locString(&op);

  // Allocate NR output SSAs and bind to op results.
  for (unsigned k = 0; k < NR; ++k) {
    int sid = program.num_ssa++;
    ins.result_ssas.push_back(sid);
    ssa[op.getResult(k)] = sid;
  }
  ins.result_ssa = ins.result_ssas[0];
  ins.dims = exp_out_dims;
  ins.elem_type = in_elem[0];
  program.instructions.push_back(std::move(ins));
  return "";
}

std::string lowerOp(mlir::Operation &op,
                    llvm::DenseMap<mlir::Value, int> &ssa,
                    const std::string &funcName,
                    ProgramFragment &program) {
  llvm::StringRef op_name = op.getName().getStringRef();
  // stablehlo.while is variadic-result; handle it before the single-result
  // recognizer/validator.
  if (op_name == "stablehlo.while")
    return lowerWhile(op, ssa, funcName, program);
  if (op_name == "stablehlo.case")
    return lowerCase(op, ssa, funcName, program);
  // Variadic stablehlo.reduce — N>1 results → paired value+index reduction
  // (argmax/argmin) or any non-standard body. Single-result reduce still
  // goes through the recognizer below, which fast-paths add/mul/max/min.
  if (op_name == "stablehlo.reduce" && op.getNumResults() > 1)
    return lowerReduceVariadic(op, ssa, funcName, program);
  // Variadic stablehlo.sort — N>1 results → multi-tensor co-sort
  // (argsort lowers to this, sorting an iota alongside the values).
  if (op_name == "stablehlo.sort" && op.getNumResults() > 1) {
    unsigned NR = op.getNumResults();
    if (op.getNumOperands() != NR)
      return "@" + funcName + ": 'stablehlo.sort' variadic expects N "
             "operands matching N results at " + locString(&op);
    if (op.getNumRegions() != 1)
      return "@" + funcName + ": 'stablehlo.sort' needs 1 body region at " +
             locString(&op);
    // Each operand must have the same shape; result shapes match operand
    // shapes; dtypes may differ across slots.
    std::vector<int64_t> sh0;
    std::vector<PJRT_Buffer_Type> elems(NR);
    for (unsigned k = 0; k < NR; ++k) {
      std::vector<int64_t> d;
      PJRT_Buffer_Type t;
      std::string e;
      if (!extractTensor(op.getOperand(k).getType(), d, t, e))
        return "@" + funcName + ": 'stablehlo.sort' operand " +
               std::to_string(k) + ": " + e + " at " + locString(&op);
      if (k == 0) sh0 = d;
      else if (d != sh0)
        return "@" + funcName + ": 'stablehlo.sort' all inputs must share "
               "the same shape at " + locString(&op);
      std::vector<int64_t> rd;
      PJRT_Buffer_Type rt;
      if (!extractTensor(op.getResult(k).getType(), rd, rt, e))
        return "@" + funcName + ": 'stablehlo.sort' result " +
               std::to_string(k) + ": " + e + " at " + locString(&op);
      if (rd != d || rt != t)
        return "@" + funcName + ": 'stablehlo.sort' result " +
               std::to_string(k) + " shape/dtype must match its operand at " +
               locString(&op);
      elems[k] = t;
    }
    int64_t R = (int64_t)sh0.size();
    auto dimAttr = op.getAttrOfType<mlir::IntegerAttr>("dimension");
    int64_t axis = dimAttr ? dimAttr.getInt() : R - 1;
    if (axis < 0) axis = R + axis;
    if (axis < 0 || axis >= R)
      return "@" + funcName + ": 'stablehlo.sort' dimension out of range at "
             + locString(&op);

    HostInstruction ins;
    ins.kind = HostOp::SortVariadic;
    for (unsigned k = 0; k < NR; ++k) {
      auto it = ssa.find(op.getOperand(k));
      if (it == ssa.end())
        return "@" + funcName + ": 'stablehlo.sort' operand " +
               std::to_string(k) + " is not a known SSA value at " +
               locString(&op);
      ins.operand_ssa.push_back(it->second);
    }
    ins.input_dims = sh0;
    ins.per_result_elem = elems;
    for (unsigned k = 0; k < NR; ++k) ins.per_result_dims.push_back(sh0);
    ins.sort_dimension = axis;
    ins.body_program = std::make_shared<ProgramFragment>();
    if (auto e = lowerRegionWithCaptures(
            op.getRegion(0), funcName + " sort body", ssa,
            *ins.body_program, ins.while_body_captures); !e.empty())
      return e;
    if (ins.body_program->output_ssa.size() != 1)
      return "@" + funcName + ": 'stablehlo.sort' body must return 1 PRED "
             "scalar at " + locString(&op);
    for (unsigned k = 0; k < NR; ++k) {
      int sid = program.num_ssa++;
      ins.result_ssas.push_back(sid);
      ssa[op.getResult(k)] = sid;
    }
    ins.result_ssa = ins.result_ssas[0];
    ins.dims = sh0;
    ins.elem_type = elems[0];
    program.instructions.push_back(std::move(ins));
    return "";
  }
  // Layout / sharding annotations that JAX sometimes leaks into the
  // module (sdy.sharding_constraint, stablehlo.optimization_barrier).
  // For single-device execution they're identity passthroughs — record
  // each result Value as the same SSA index as its corresponding operand.
  if (op_name == "sdy.sharding_constraint" ||
      op_name == "stablehlo.optimization_barrier") {
    if (op.getNumOperands() != op.getNumResults())
      return "@" + funcName + ": '" + op_name.str() +
             "' expects operand and result counts to match at " +
             locString(&op);
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      auto it = ssa.find(op.getOperand(i));
      if (it == ssa.end())
        return "@" + funcName + ": '" + op_name.str() +
               "' operand " + std::to_string(i) +
               " is not a known SSA value at " + locString(&op);
      ssa[op.getResult(i)] = it->second;
    }
    return "";
  }
  // stablehlo.composite wraps a high-level op (e.g. chlo.top_k) and
  // names a `decomposition` function with the explicit implementation.
  // Treat it as a func.call into that decomposition.
  if (op_name == "stablehlo.composite") {
    // Use the same shared depth counter as inlineFuncCall so that
    // func.call/composite cycles cannot reset the inlining budget.
    InlineDepthGuard depthGuard;
    if (depthGuard.exceeded())
      return "@" + funcName + ": composite decomposition inlining depth "
             "exceeds " + std::to_string(kMaxInlineDepth) +
             " (recursive decomposition is not supported) at " +
             locString(&op);
    auto sym = op.getAttrOfType<mlir::FlatSymbolRefAttr>("decomposition");
    if (!sym)
      return "@" + funcName + ": 'stablehlo.composite' missing 'decomposition' "
             "symbol at " + locString(&op);
    mlir::Operation *parent = &op;
    while (parent && !mlir::isa<mlir::ModuleOp>(parent))
      parent = parent->getParentOp();
    if (!parent)
      return "@" + funcName + ": composite has no enclosing module at " +
             locString(&op);
    auto module = mlir::cast<mlir::ModuleOp>(parent);
    auto callee = module.lookupSymbol<mlir::func::FuncOp>(sym.getValue());
    if (!callee)
      return "@" + funcName + ": composite decomposition '@" +
             sym.getValue().str() + "' not found at " + locString(&op);
    // Build a synthetic func.call by mapping callee block args to
    // composite operands and running the callee body; this reuses the
    // existing inliner via a hand-rolled loop (we can't easily construct
    // a func::CallOp here without builders).
    if (callee.getBlocks().size() != 1)
      return "@" + funcName + ": composite decomposition must have one "
             "block at " + locString(&op);
    if (callee.getNumArguments() != op.getNumOperands())
      return "@" + funcName + ": composite decomposition arity mismatch at " +
             locString(&op);
    llvm::DenseMap<mlir::Value, int> calleeSsa;
    for (mlir::BlockArgument carg : callee.getArguments()) {
      mlir::Value v = op.getOperand(carg.getArgNumber());
      auto it = ssa.find(v);
      if (it == ssa.end())
        return "@" + funcName + ": composite operand " +
               std::to_string(carg.getArgNumber()) +
               " is not a known SSA value at " + locString(&op);
      calleeSsa[carg] = it->second;
    }
    mlir::Block &calleeBlk = callee.getBlocks().front();
    mlir::Operation *term = nullptr;
    for (mlir::Operation &cop : calleeBlk.getOperations()) {
      if (mlir::isa<mlir::func::ReturnOp>(&cop)) { term = &cop; break; }
      if (auto nested = mlir::dyn_cast<mlir::func::CallOp>(&cop)) {
        if (auto e = inlineFuncCall(nested, calleeSsa,
                                    callee.getName().str(), program);
            !e.empty()) return e;
        continue;
      }
      if (auto e = lowerOp(cop, calleeSsa, callee.getName().str(), program);
          !e.empty()) return e;
    }
    if (!term)
      return "@" + funcName + ": composite decomposition missing "
             "func.return at " + locString(&op);
    auto cret = mlir::cast<mlir::func::ReturnOp>(term);
    if (cret.getNumOperands() != op.getNumResults())
      return "@" + funcName + ": composite result count mismatch with "
             "decomposition return at " + locString(&op);
    for (unsigned r = 0; r < op.getNumResults(); ++r) {
      mlir::Value rv = cret.getOperand(r);
      auto it = calleeSsa.find(rv);
      if (it == calleeSsa.end())
        return "@" + funcName + ": composite decomposition return " +
               std::to_string(r) + " is not a known SSA value at " +
               locString(&op);
      ssa[op.getResult(r)] = it->second;
    }
    return "";
  }

  auto recognized = recognizeOp(op_name);
  if (!recognized)
    return "@" + funcName + ": op '" + op_name.str() +
           "' not implemented yet (" + kSupportedOpsMsg + ") at " +
           locString(&op);

  if (op.getNumResults() != 1)
    return "@" + funcName + ": '" + op_name.str() +
           "' expects 1 result, got " +
           std::to_string(op.getNumResults()) + " at " + locString(&op);

  // Pull result shape + dtype.
  std::vector<int64_t> result_dims;
  PJRT_Buffer_Type result_elem;
  {
    std::string err;
    if (!extractTensor(op.getResult(0).getType(), result_dims, result_elem,
                       err))
      return "@" + funcName + ": '" + op_name.str() + "' result: " + err +
             " at " + locString(&op);
  }

  HostInstruction ins;
  ins.dims = result_dims;
  ins.elem_type = result_elem;
  ins.kind = recognized->kind;

  // f64 on these ops would narrow through f32 at execution time (the
  // convertToF32 round-trip in runProgram): silent precision loss with no
  // typed f64 kernel behind it. Fail loudly at compile time instead
  // (DESIGN.md C3). f16/bf16 round-trips are exact (f16⊂f32) or monotonic
  // (sort), and integer ops have typed kernels — only f64 is affected.
  // Elementwise f64 ops are fine: they route through readAsDouble /
  // writeFromDouble natively.
  if (result_elem == PJRT_Buffer_Type_F64) {
    switch (recognized->kind) {
    case HostOp::DotGeneral:
    case HostOp::Convolution:
    case HostOp::ReduceAdd:
    case HostOp::ReduceMul:
    case HostOp::ReduceMax:
    case HostOp::ReduceMin:
    case HostOp::ReduceWindowAdd:
    case HostOp::ReduceWindowMul:
    case HostOp::ReduceWindowMax:
    case HostOp::ReduceWindowMin:
    case HostOp::SortAsc:
    case HostOp::SortDesc:
      return "@" + funcName + ": '" + op_name.str() +
             "' on f64 tensors is not supported (no typed f64 kernel; "
             "execution would narrow through f32 and silently lose "
             "precision) at " +
             locString(&op);
    default:
      break;
    }
  }

  // Per-shape validation.
  switch (recognized->shape) {
  case OpShape::Constant: {
    if (op.getNumOperands() != 0)
      return "@" + funcName + ": 'stablehlo.constant' expects 0 operands, "
             "got " + std::to_string(op.getNumOperands()) + " at " +
             locString(&op);
    auto valueAttr = op.getAttrOfType<mlir::DenseElementsAttr>("value");
    if (!valueAttr)
      return "@" + funcName + ": 'stablehlo.constant' missing required "
             "'value' attribute at " + locString(&op);
    if (valueAttr.getType() != op.getResult(0).getType())
      return "@" + funcName + ": 'stablehlo.constant' value attribute type "
             "must match the result type at " + locString(&op);
    // Materialize bytes per dtype. F32 uses getValues<float> (handles splat).
    // F64 uses getValues<double>. F16/BF16 go via APFloat → f32 → packed
    // bits. Integer / PRED types iterate APInt → raw bit-cast.
    size_t n = elementCount(result_dims);
    size_t bpe = elementBytes(result_elem);
    ins.constant_data.resize(n * bpe);
    size_t i = 0;
    if (result_elem == PJRT_Buffer_Type_F32) {
      float *out_bytes = reinterpret_cast<float *>(ins.constant_data.data());
      for (float v : valueAttr.getValues<float>()) {
        if (i >= n) return "@" + funcName + ": 'stablehlo.constant' value "
                          "has more elements than the tensor at " +
                          locString(&op);
        out_bytes[i++] = v;
      }
    } else if (result_elem == PJRT_Buffer_Type_F64) {
      double *out_bytes = reinterpret_cast<double *>(ins.constant_data.data());
      for (double v : valueAttr.getValues<double>()) {
        if (i >= n) return "@" + funcName + ": 'stablehlo.constant' value "
                          "has more elements than the tensor at " +
                          locString(&op);
        out_bytes[i++] = v;
      }
    } else if (result_elem == PJRT_Buffer_Type_F16 ||
               result_elem == PJRT_Buffer_Type_BF16) {
      uint16_t *out_bytes =
          reinterpret_cast<uint16_t *>(ins.constant_data.data());
      for (llvm::APFloat ap : valueAttr.getValues<llvm::APFloat>()) {
        bool lossless;
        ap.convert(llvm::APFloat::IEEEsingle(),
                   llvm::APFloat::rmNearestTiesToEven, &lossless);
        float f = ap.convertToFloat();
        uint16_t bits = (result_elem == PJRT_Buffer_Type_F16)
                            ? f32ToF16(f)
                            : f32ToBF16(f);
        if (i >= n) return "@" + funcName + ": 'stablehlo.constant' value "
                          "has more elements than the tensor at " +
                          locString(&op);
        out_bytes[i++] = bits;
      }
    } else if (result_elem == PJRT_Buffer_Type_PRED ||
               result_elem == PJRT_Buffer_Type_S8 ||
               result_elem == PJRT_Buffer_Type_U8 ||
               result_elem == PJRT_Buffer_Type_S16 ||
               result_elem == PJRT_Buffer_Type_U16 ||
               result_elem == PJRT_Buffer_Type_S32 ||
               result_elem == PJRT_Buffer_Type_U32 ||
               result_elem == PJRT_Buffer_Type_S64 ||
               result_elem == PJRT_Buffer_Type_U64) {
      uint8_t *out_bytes = ins.constant_data.data();
      for (llvm::APInt ap : valueAttr.getValues<llvm::APInt>()) {
        if (i >= n) return "@" + funcName + ": 'stablehlo.constant' value "
                          "has more elements than the tensor at " +
                          locString(&op);
        uint64_t raw = ap.getZExtValue();
        if (bpe == 1)      out_bytes[i] = (uint8_t)raw;
        else if (bpe == 2) reinterpret_cast<uint16_t *>(out_bytes)[i] = (uint16_t)raw;
        else if (bpe == 4) reinterpret_cast<uint32_t *>(out_bytes)[i] = (uint32_t)raw;
        else               reinterpret_cast<uint64_t *>(out_bytes)[i] = raw;
        ++i;
      }
    } else {
      return "@" + funcName + ": 'stablehlo.constant' unsupported result "
             "dtype (PJRT id " + std::to_string(result_elem) + ") at " +
             locString(&op);
    }
    if (i != n)
      return "@" + funcName + ": 'stablehlo.constant' value attribute "
             "element count (" + std::to_string(i) + ") doesn't match tensor "
             "shape (" + std::to_string(n) + ") at " + locString(&op);
    break;
  }
  case OpShape::Broadcast: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.broadcast_in_dim' expects 1 "
             "operand, got " + std::to_string(op.getNumOperands()) + " at " +
             locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.broadcast_in_dim' operand: " +
             err + " at " + locString(&op);
    if (in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.broadcast_in_dim' operand and "
             "result must share a dtype at " + locString(&op);
    if (!isFloatLike(in_elem) && !isIntegerLike(in_elem) &&
        in_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.broadcast_in_dim' v1 supports "
             "float/integer/PRED at " + locString(&op);
    // Read broadcast_dimensions. StableHLO uses DenseI64ArrayAttr
    // (`array<i64: ...>`). Length must equal operand rank.
    auto bdAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
        "broadcast_dimensions");
    if (!bdAttr)
      return "@" + funcName + ": 'stablehlo.broadcast_in_dim' missing "
             "required 'broadcast_dimensions' attribute (expected an "
             "array<i64: ...> DenseI64ArrayAttr) at " + locString(&op);
    llvm::ArrayRef<int64_t> bd = bdAttr.asArrayRef();
    if (bd.size() != in_dims.size())
      return "@" + funcName + ": 'stablehlo.broadcast_in_dim' "
             "broadcast_dimensions length (" + std::to_string(bd.size()) +
             ") must equal operand rank (" + std::to_string(in_dims.size()) +
             ") at " + locString(&op);
    // Each entry must be a valid result dim, and the operand's size in that
    // dim must be either 1 (broadcast) or equal to the result's size there.
    for (size_t i = 0; i < bd.size(); ++i) {
      int64_t r = bd[i];
      if (r < 0 || r >= (int64_t)result_dims.size())
        return "@" + funcName + ": 'stablehlo.broadcast_in_dim' "
               "broadcast_dimensions[" + std::to_string(i) + "] = " +
               std::to_string(r) + " out of range [0, " +
               std::to_string(result_dims.size()) + ") at " + locString(&op);
      if (in_dims[i] != 1 && in_dims[i] != result_dims[r])
        return "@" + funcName + ": 'stablehlo.broadcast_in_dim' operand dim "
               + std::to_string(i) + " has size " +
               std::to_string(in_dims[i]) + " but result dim " +
               std::to_string(r) + " has size " +
               std::to_string(result_dims[r]) +
               " (must be 1 or equal) at " + locString(&op);
    }
    ins.input_dims = in_dims;
    ins.broadcast_dimensions.assign(bd.begin(), bd.end());
    break;
  }
  case OpShape::Convert: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.convert' expects 1 operand, got "
             + std::to_string(op.getNumOperands()) + " at " + locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.convert' operand: " + err +
             " at " + locString(&op);
    if (in_dims != result_dims)
      return "@" + funcName + ": 'stablehlo.convert' must preserve shape "
             "(operand " + std::to_string(in_dims.size()) + "d vs result " +
             std::to_string(result_dims.size()) + "d) at " + locString(&op);
    // Restrict both sides to the set the executors handle: int↔int (incl.
    // PRED) goes through the native bit-exact path (execConvertInt), anything
    // involving a float through the double-routed helpers, which cover every
    // float and integer dtype.
    auto supported = [](PJRT_Buffer_Type t) {
      return isFloatLike(t) || isIntegerLike(t) ||
             t == PJRT_Buffer_Type_PRED;
    };
    if (!supported(in_elem))
      return "@" + funcName + ": 'stablehlo.convert' operand dtype "
             "unsupported (v1: float/integer/PRED) at " +
             locString(&op);
    if (!supported(result_elem))
      return "@" + funcName + ": 'stablehlo.convert' result dtype "
             "unsupported (v1: float/integer/PRED) at " +
             locString(&op);
    // No extra state on the instruction — the executor reads source dtype
    // from ssa_view[operand].element_type and writes ins.elem_type.
    break;
  }
  case OpShape::Reshape: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.reshape' expects 1 operand, got "
             + std::to_string(op.getNumOperands()) + " at " + locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.reshape' operand: " + err +
             " at " + locString(&op);
    if (in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.reshape' must preserve dtype "
             "at " + locString(&op);
    if (elementCount(in_dims) != elementCount(result_dims))
      return "@" + funcName + ": 'stablehlo.reshape' operand element count "
             "(" + std::to_string(elementCount(in_dims)) + ") != result "
             "element count (" + std::to_string(elementCount(result_dims)) +
             ") at " + locString(&op);
    break;
  }
  case OpShape::Transpose: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.transpose' expects 1 operand, "
             "got " + std::to_string(op.getNumOperands()) + " at " +
             locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.transpose' operand: " + err +
             " at " + locString(&op);
    if (in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.transpose' must preserve dtype "
             "at " + locString(&op);
    if (in_dims.size() != result_dims.size())
      return "@" + funcName + ": 'stablehlo.transpose' rank must be "
             "preserved at " + locString(&op);
    auto permAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>("permutation");
    if (!permAttr)
      return "@" + funcName + ": 'stablehlo.transpose' missing required "
             "'permutation' DenseI64ArrayAttr (array<i64: ...>) at " +
             locString(&op);
    llvm::ArrayRef<int64_t> perm = permAttr.asArrayRef();
    int64_t R = (int64_t)in_dims.size();
    if ((int64_t)perm.size() != R)
      return "@" + funcName + ": 'stablehlo.transpose' permutation length "
             "(" + std::to_string(perm.size()) + ") must equal rank (" +
             std::to_string(R) + ") at " + locString(&op);
    // Validate that perm is a valid bijection of [0, R) and that the result
    // shape matches.
    std::vector<bool> seen(R, false);
    for (int64_t i = 0; i < R; ++i) {
      int64_t p = perm[i];
      if (p < 0 || p >= R)
        return "@" + funcName + ": 'stablehlo.transpose' permutation[" +
               std::to_string(i) + "] = " + std::to_string(p) + " out of "
               "range [0, " + std::to_string(R) + ") at " + locString(&op);
      if (seen[p])
        return "@" + funcName + ": 'stablehlo.transpose' permutation has a "
               "duplicate entry " + std::to_string(p) + " at " + locString(&op);
      seen[p] = true;
      if (result_dims[i] != in_dims[p])
        return "@" + funcName + ": 'stablehlo.transpose' result_dim[" +
               std::to_string(i) + "] (" + std::to_string(result_dims[i]) +
               ") must equal in_dim[permutation[i]=" + std::to_string(p) +
               "] (" + std::to_string(in_dims[p]) + ") at " + locString(&op);
    }
    ins.input_dims = in_dims;
    ins.permutation.assign(perm.begin(), perm.end());
    break;
  }
  case OpShape::Slice: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.slice' expects 1 operand, got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.slice' operand: " + err + " at " +
             locString(&op);
    if (in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.slice' must preserve dtype at " +
             locString(&op);
    if (in_dims.size() != result_dims.size())
      return "@" + funcName + ": 'stablehlo.slice' rank must be preserved at "
             + locString(&op);
    auto startAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
        "start_indices");
    auto limitAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
        "limit_indices");
    auto stridesAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>("strides");
    if (!startAttr || !limitAttr || !stridesAttr)
      return "@" + funcName + ": 'stablehlo.slice' missing required "
             "DenseI64ArrayAttrs start_indices/limit_indices/strides at " +
             locString(&op);
    llvm::ArrayRef<int64_t> start = startAttr.asArrayRef();
    llvm::ArrayRef<int64_t> limit = limitAttr.asArrayRef();
    llvm::ArrayRef<int64_t> strides = stridesAttr.asArrayRef();
    int64_t R = (int64_t)in_dims.size();
    if ((int64_t)start.size() != R || (int64_t)limit.size() != R ||
        (int64_t)strides.size() != R)
      return "@" + funcName + ": 'stablehlo.slice' attribute lengths must "
             "equal rank (" + std::to_string(R) + ") at " + locString(&op);
    for (int64_t i = 0; i < R; ++i) {
      if (strides[i] < 1)
        return "@" + funcName + ": 'stablehlo.slice' stride[" +
               std::to_string(i) + "] must be >= 1 (got " +
               std::to_string(strides[i]) + ") at " + locString(&op);
      if (start[i] < 0 || start[i] > in_dims[i])
        return "@" + funcName + ": 'stablehlo.slice' start[" +
               std::to_string(i) + "] = " + std::to_string(start[i]) +
               " out of range [0, " + std::to_string(in_dims[i]) + "] at " +
               locString(&op);
      if (limit[i] < start[i] || limit[i] > in_dims[i])
        return "@" + funcName + ": 'stablehlo.slice' limit[" +
               std::to_string(i) + "] = " + std::to_string(limit[i]) +
               " must satisfy start <= limit <= in_dim at " + locString(&op);
      // Result extent: ceil_div(limit - start, stride)
      int64_t expected =
          (limit[i] - start[i] + strides[i] - 1) / strides[i];
      if (result_dims[i] != expected)
        return "@" + funcName + ": 'stablehlo.slice' result_dim[" +
               std::to_string(i) + "] = " + std::to_string(result_dims[i]) +
               " doesn't match expected " + std::to_string(expected) +
               " from start/limit/stride at " + locString(&op);
    }
    ins.input_dims = in_dims;
    ins.start_indices.assign(start.begin(), start.end());
    ins.strides.assign(strides.begin(), strides.end());
    break;
  }
  case OpShape::Reduce: {
    if (op.getNumOperands() != 2)
      return "@" + funcName + ": 'stablehlo.reduce' expects 2 operands "
             "(input, init), got " + std::to_string(op.getNumOperands()) +
             " at " + locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.reduce' input: " + err + " at " +
             locString(&op);
    if ((!isFloatLike(in_elem) && !isIntegerLike(in_elem) &&
         in_elem != PJRT_Buffer_Type_PRED) || in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.reduce' input and result must "
             "share a single numeric dtype at " + locString(&op);
    std::vector<int64_t> init_dims;
    PJRT_Buffer_Type init_elem;
    if (!extractTensor(op.getOperand(1).getType(), init_dims, init_elem, err))
      return "@" + funcName + ": 'stablehlo.reduce' init: " + err + " at " +
             locString(&op);
    if (init_elem != in_elem || !init_dims.empty())
      return "@" + funcName + ": 'stablehlo.reduce' init must be a scalar "
             "tensor matching the input dtype at " + locString(&op);

    auto dimsAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
    if (!dimsAttr)
      return "@" + funcName + ": 'stablehlo.reduce' missing 'dimensions' "
             "DenseI64ArrayAttr at " + locString(&op);
    llvm::ArrayRef<int64_t> rd = dimsAttr.asArrayRef();
    std::vector<int64_t> reduce_dims(rd.begin(), rd.end());
    std::sort(reduce_dims.begin(), reduce_dims.end());
    // Validate: each in [0, rank), no duplicates, expected output shape.
    int64_t R = (int64_t)in_dims.size();
    std::vector<bool> isReduceDim(R, false);
    for (int64_t d : reduce_dims) {
      if (d < 0 || d >= R)
        return "@" + funcName + ": 'stablehlo.reduce' dimension " +
               std::to_string(d) + " out of range [0, " + std::to_string(R) +
               ") at " + locString(&op);
      if (isReduceDim[d])
        return "@" + funcName + ": 'stablehlo.reduce' duplicate reduction "
               "dimension " + std::to_string(d) + " at " + locString(&op);
      isReduceDim[d] = true;
    }
    std::vector<int64_t> expected_result;
    for (int64_t i = 0; i < R; ++i)
      if (!isReduceDim[i]) expected_result.push_back(in_dims[i]);
    if (expected_result != result_dims)
      return "@" + funcName + ": 'stablehlo.reduce' result shape does not "
             "match input minus reduce_dimensions at " + locString(&op);

    // Walk the body region. Must be exactly one block with two scalar f32
    // args, holding one inner op + a stablehlo.return that hands back its
    // result.
    if (op.getNumRegions() != 1 || op.getRegion(0).getBlocks().size() != 1)
      return "@" + funcName + ": 'stablehlo.reduce' body must be a single "
             "block at " + locString(&op);
    mlir::Block &body = op.getRegion(0).front();
    if (body.getNumArguments() != 2)
      return "@" + funcName + ": 'stablehlo.reduce' body must take 2 "
             "arguments (acc, elem) at " + locString(&op);
    for (mlir::BlockArgument barg : body.getArguments()) {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(barg.getType());
      if (!t || !t.hasStaticShape() || !t.getShape().empty())
        return "@" + funcName + ": 'stablehlo.reduce' body args must be "
               "scalar tensors (rank 0) at " + locString(&op);
      if (mlirElementToPjrtType(t.getElementType()) != in_elem)
        return "@" + funcName + ": 'stablehlo.reduce' body arg dtype must "
               "match input dtype at " + locString(&op);
    }
    if (body.getOperations().size() != 2)
      return "@" + funcName + ": 'stablehlo.reduce' body must contain "
             "exactly 1 op + a stablehlo.return (S1c) at " + locString(&op);
    mlir::Operation &inner = body.front();
    mlir::Operation *term = body.getTerminator();
    if (term->getName().getStringRef() != "stablehlo.return")
      return "@" + funcName + ": 'stablehlo.reduce' body terminator must be "
             "stablehlo.return, got '" + term->getName().getStringRef().str() +
             "' at " + locString(term);
    if (term->getNumOperands() != 1 || term->getOperand(0) != inner.getResult(0))
      return "@" + funcName + ": 'stablehlo.reduce' body's return must hand "
             "back the inner op's result at " + locString(term);
    llvm::StringRef innerName = inner.getName().getStringRef();
    if (innerName == "stablehlo.add")
      ins.kind = HostOp::ReduceAdd;
    else if (innerName == "stablehlo.multiply")
      ins.kind = HostOp::ReduceMul;
    else if (innerName == "stablehlo.maximum")
      ins.kind = HostOp::ReduceMax;
    else if (innerName == "stablehlo.minimum")
      ins.kind = HostOp::ReduceMin;
    else if (innerName == "stablehlo.and")
      // Reduce-and over PRED: min(0/1, 0/1) gives the AND truth table.
      // The runtime takes the same F32-mediated path as ReduceMin.
      ins.kind = HostOp::ReduceMin;
    else if (innerName == "stablehlo.or")
      // Reduce-or over PRED: max(0/1, 0/1) gives the OR truth table.
      ins.kind = HostOp::ReduceMax;
    else
      return "@" + funcName + ": 'stablehlo.reduce' body op '" +
             innerName.str() + "' not supported (try add / multiply "
             "/ maximum / minimum / and / or) at " + locString(&inner);
    // Inner op must operate on the two block args (in either order, since
    // all five supported ops are commutative) and produce a scalar f32.
    if (inner.getNumOperands() != 2 || inner.getNumResults() != 1)
      return "@" + funcName + ": 'stablehlo.reduce' body inner op shape "
             "wrong at " + locString(&inner);
    auto isBodyArg = [&](mlir::Value v) {
      auto ba = mlir::dyn_cast<mlir::BlockArgument>(v);
      return ba && ba.getOwner() == &body;
    };
    if (!isBodyArg(inner.getOperand(0)) || !isBodyArg(inner.getOperand(1)))
      return "@" + funcName + ": 'stablehlo.reduce' body inner op operands "
             "must be the block arguments at " + locString(&inner);

    ins.input_dims = in_dims;
    ins.reduce_dimensions = reduce_dims;
    break;
  }
  case OpShape::Iota: {
    if (op.getNumOperands() != 0)
      return "@" + funcName + ": 'stablehlo.iota' expects 0 operands, got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    if (!isFloatLike(result_elem) && !isIntegerLike(result_elem))
      return "@" + funcName + ": 'stablehlo.iota' v1 supports float/integer "
             "result types (got PJRT id " +
             std::to_string(result_elem) + ") at " + locString(&op);
    auto axisAttr = op.getAttrOfType<mlir::IntegerAttr>("iota_dimension");
    if (!axisAttr)
      return "@" + funcName + ": 'stablehlo.iota' missing 'iota_dimension' "
             "i64 attribute at " + locString(&op);
    int64_t axis = axisAttr.getInt();
    if (axis < 0 || axis >= (int64_t)result_dims.size())
      return "@" + funcName + ": 'stablehlo.iota' iota_dimension " +
             std::to_string(axis) + " out of range [0, " +
             std::to_string(result_dims.size()) + ") at " + locString(&op);
    ins.iota_dimension = axis;
    break;
  }
  case OpShape::Concatenate: {
    if (op.getNumOperands() < 2)
      return "@" + funcName + ": 'stablehlo.concatenate' expects 2+ "
             "operands, got " + std::to_string(op.getNumOperands()) + " at " +
             locString(&op);
    if (!isFloatLike(result_elem) && !isIntegerLike(result_elem) &&
        result_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.concatenate' v1 supports "
             "float/integer/PRED result types at " + locString(&op);
    auto dimAttr = op.getAttrOfType<mlir::IntegerAttr>("dimension");
    if (!dimAttr)
      return "@" + funcName + ": 'stablehlo.concatenate' missing required "
             "'dimension' i64 attribute at " + locString(&op);
    int64_t axis = dimAttr.getInt();
    int64_t R = (int64_t)result_dims.size();
    if (axis < 0 || axis >= R)
      return "@" + funcName + ": 'stablehlo.concatenate' dimension " +
             std::to_string(axis) + " out of range [0, " +
             std::to_string(R) + ") at " + locString(&op);
    // Validate each operand: same rank + dtype + non-concat dims.
    int64_t sum_axis = 0;
    for (mlir::Value operand : op.getOperands()) {
      std::vector<int64_t> in_dims;
      PJRT_Buffer_Type in_elem;
      std::string err;
      if (!extractTensor(operand.getType(), in_dims, in_elem, err))
        return "@" + funcName + ": 'stablehlo.concatenate' operand: " + err +
               " at " + locString(&op);
      if (in_elem != result_elem)
        return "@" + funcName + ": 'stablehlo.concatenate' operand dtype "
               "must match the result dtype at " + locString(&op);
      if ((int64_t)in_dims.size() != R)
        return "@" + funcName + ": 'stablehlo.concatenate' operand rank "
               "must match result rank at " + locString(&op);
      for (int64_t i = 0; i < R; ++i) {
        if (i == axis) continue;
        if (in_dims[i] != result_dims[i])
          return "@" + funcName + ": 'stablehlo.concatenate' operand dim " +
                 std::to_string(i) + " (" + std::to_string(in_dims[i]) +
                 ") must equal result dim (" + std::to_string(result_dims[i])
                 + ") (non-concat axis) at " + locString(&op);
      }
      sum_axis += in_dims[axis];
    }
    if (sum_axis != result_dims[axis])
      return "@" + funcName + ": 'stablehlo.concatenate' sum of operand "
             "sizes along axis " + std::to_string(axis) + " (" +
             std::to_string(sum_axis) + ") must equal result dim (" +
             std::to_string(result_dims[axis]) + ") at " + locString(&op);
    ins.concat_dimension = axis;
    break;
  }
  case OpShape::DotGeneral: {
    if (op.getNumOperands() != 2)
      return "@" + funcName + ": 'stablehlo.dot_general' expects 2 operands, "
             "got " + std::to_string(op.getNumOperands()) + " at " +
             locString(&op);
    std::vector<int64_t> lhs_dims, rhs_dims;
    PJRT_Buffer_Type lhs_elem, rhs_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), lhs_dims, lhs_elem, err))
      return "@" + funcName + ": 'stablehlo.dot_general' lhs: " + err +
             " at " + locString(&op);
    if (!extractTensor(op.getOperand(1).getType(), rhs_dims, rhs_elem, err))
      return "@" + funcName + ": 'stablehlo.dot_general' rhs: " + err +
             " at " + locString(&op);
    // All three must share a single float dtype. Compute happens in f32 in
    // v1 (matching mixed-precision training conventions): bf16/f16/f64 are
    // converted in/out around an f32 fast path.
    if (!isFloatLike(lhs_elem) || !isFloatLike(rhs_elem) ||
        !isFloatLike(result_elem))
      return "@" + funcName + ": 'stablehlo.dot_general' operands and "
             "result must be a float type at " + locString(&op);
    if (lhs_elem != rhs_elem || lhs_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.dot_general' operands and "
             "result must share the same float type (no implicit dtype "
             "promotion in v1) at " + locString(&op);

    // JAX serializes dot_dimension_numbers as a nested struct attribute
    // (#stablehlo.dot<...>); after the bytecode_to_text.py rewrite this lands
    // as a DictionaryAttr named "dot_dimension_numbers". Our own host-side
    // tests pass each field as a separate DenseI64ArrayAttr. Support both.
    auto ddn_dict = op.getAttrOfType<mlir::DictionaryAttr>(
        "dot_dimension_numbers");
    auto readDims = [&](const char *name,
                        std::vector<int64_t> &out) -> std::string {
      mlir::Attribute a;
      if (ddn_dict) a = ddn_dict.get(name);
      if (!a) a = op.getAttr(name);
      if (!a) {
        // StableHLO omits empty batching/contracting fields from
        // #stablehlo.dot<...>. If the dict exists at all, missing fields
        // default to empty. If neither the dict nor a top-level attr is
        // present, that's a real error.
        if (ddn_dict) { out.clear(); return ""; }
        return "@" + funcName + ": 'stablehlo.dot_general' missing '" +
               std::string(name) + "' (expected either a top-level array<i64: "
               "...> or a field inside a dot_dimension_numbers={...} dict; see "
               "bytecode_to_text.py) at " + locString(&op);
      }
      if (auto da = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(a)) {
        llvm::ArrayRef<int64_t> r = da.asArrayRef();
        out.assign(r.begin(), r.end());
        return "";
      }
      if (auto arr = mlir::dyn_cast<mlir::ArrayAttr>(a)) {
        out.clear();
        for (mlir::Attribute e : arr) {
          auto ia = mlir::dyn_cast<mlir::IntegerAttr>(e);
          if (!ia)
            return "@" + funcName + ": 'stablehlo.dot_general' field '" +
                   std::string(name) + "' has non-integer element at " +
                   locString(&op);
          out.push_back(ia.getInt());
        }
        return "";
      }
      return "@" + funcName + ": 'stablehlo.dot_general' field '" +
             std::string(name) + "' has unsupported attribute kind at " +
             locString(&op);
    };
    std::vector<int64_t> lhs_b, rhs_b, lhs_c, rhs_c;
    if (auto e = readDims("lhs_batching_dimensions", lhs_b); !e.empty()) return e;
    if (auto e = readDims("rhs_batching_dimensions", rhs_b); !e.empty()) return e;
    if (auto e = readDims("lhs_contracting_dimensions", lhs_c); !e.empty()) return e;
    if (auto e = readDims("rhs_contracting_dimensions", rhs_c); !e.empty()) return e;

    if (lhs_b.size() != rhs_b.size())
      return "@" + funcName + ": 'stablehlo.dot_general' batching dim "
             "count mismatch at " + locString(&op);
    if (lhs_c.size() != rhs_c.size())
      return "@" + funcName + ": 'stablehlo.dot_general' contracting dim "
             "count mismatch at " + locString(&op);
    for (size_t i = 0; i < lhs_b.size(); ++i) {
      if (lhs_dims[lhs_b[i]] != rhs_dims[rhs_b[i]])
        return "@" + funcName + ": 'stablehlo.dot_general' batch dim sizes "
               "must match (lhs[" + std::to_string(lhs_b[i]) + "]=" +
               std::to_string(lhs_dims[lhs_b[i]]) + " vs rhs[" +
               std::to_string(rhs_b[i]) + "]=" +
               std::to_string(rhs_dims[rhs_b[i]]) + ") at " + locString(&op);
    }
    for (size_t i = 0; i < lhs_c.size(); ++i) {
      if (lhs_dims[lhs_c[i]] != rhs_dims[rhs_c[i]])
        return "@" + funcName + ": 'stablehlo.dot_general' contracting dim "
               "sizes must match at " + locString(&op);
    }
    // Result shape = [lhs_batch dims] ++ [lhs non-batch non-contracting] ++
    //                [rhs non-batch non-contracting] (in input order).
    auto isIn = [](const std::vector<int64_t> &v, int64_t x) {
      for (int64_t e : v) if (e == x) return true;
      return false;
    };
    std::vector<int64_t> expected;
    for (int64_t i : lhs_b) expected.push_back(lhs_dims[i]);
    for (size_t i = 0; i < lhs_dims.size(); ++i)
      if (!isIn(lhs_b, (int64_t)i) && !isIn(lhs_c, (int64_t)i))
        expected.push_back(lhs_dims[i]);
    for (size_t i = 0; i < rhs_dims.size(); ++i)
      if (!isIn(rhs_b, (int64_t)i) && !isIn(rhs_c, (int64_t)i))
        expected.push_back(rhs_dims[i]);
    if (expected != result_dims)
      return "@" + funcName + ": 'stablehlo.dot_general' result shape does "
             "not match the dot_dimension_numbers projection of inputs at " +
             locString(&op);

    ins.lhs_batching_dimensions = std::move(lhs_b);
    ins.rhs_batching_dimensions = std::move(rhs_b);
    ins.lhs_contracting_dimensions = std::move(lhs_c);
    ins.rhs_contracting_dimensions = std::move(rhs_c);
    break;
  }
  case OpShape::Pad: {
    if (op.getNumOperands() != 2)
      return "@" + funcName + ": 'stablehlo.pad' expects 2 operands (input, "
             "padding_value), got " + std::to_string(op.getNumOperands()) +
             " at " + locString(&op);
    std::vector<int64_t> in_dims, pv_dims;
    PJRT_Buffer_Type in_elem, pv_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.pad' input: " + err + " at " +
             locString(&op);
    if (!extractTensor(op.getOperand(1).getType(), pv_dims, pv_elem, err))
      return "@" + funcName + ": 'stablehlo.pad' padding_value: " + err +
             " at " + locString(&op);
    if (in_elem != result_elem || pv_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.pad' input/padding_value/result "
             "must share one dtype at " + locString(&op);
    if (!isFloatLike(in_elem) && !isIntegerLike(in_elem) &&
        in_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.pad' v1 supports "
             "float/integer/PRED at " + locString(&op);
    if (!pv_dims.empty())
      return "@" + funcName + ": 'stablehlo.pad' padding_value must be a "
             "scalar (rank 0) at " + locString(&op);
    auto lowAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
        "edge_padding_low");
    auto highAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
        "edge_padding_high");
    auto intAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
        "interior_padding");
    if (!lowAttr || !highAttr || !intAttr)
      return "@" + funcName + ": 'stablehlo.pad' missing required "
             "DenseI64ArrayAttrs edge_padding_low/edge_padding_high/"
             "interior_padding at " + locString(&op);
    llvm::ArrayRef<int64_t> low = lowAttr.asArrayRef();
    llvm::ArrayRef<int64_t> high = highAttr.asArrayRef();
    llvm::ArrayRef<int64_t> interior = intAttr.asArrayRef();
    int64_t R = (int64_t)in_dims.size();
    if ((int64_t)low.size() != R || (int64_t)high.size() != R ||
        (int64_t)interior.size() != R)
      return "@" + funcName + ": 'stablehlo.pad' attribute lengths must "
             "equal rank (" + std::to_string(R) + ") at " + locString(&op);
    for (int64_t i = 0; i < R; ++i) {
      if (interior[i] != 0)
        return "@" + funcName + ": 'stablehlo.pad' interior_padding != 0 "
               "not supported in v1 (axis " + std::to_string(i) + ") at " +
               locString(&op);
      int64_t expected = in_dims[i] + low[i] + high[i];
      if (expected != result_dims[i])
        return "@" + funcName + ": 'stablehlo.pad' result_dim[" +
               std::to_string(i) + "] = " + std::to_string(result_dims[i]) +
               " doesn't match in + low + high = " + std::to_string(expected)
               + " at " + locString(&op);
      if (low[i] < 0 || high[i] < 0)
        return "@" + funcName + ": 'stablehlo.pad' negative edge padding "
               "not supported in v1 at " + locString(&op);
    }
    ins.input_dims = in_dims;
    ins.edge_padding_low.assign(low.begin(), low.end());
    ins.edge_padding_high.assign(high.begin(), high.end());
    break;
  }
  case OpShape::DynamicSlice: {
    if (op.getNumOperands() < 1)
      return "@" + funcName + ": 'stablehlo.dynamic_slice' expects 1+R "
             "operands, got " + std::to_string(op.getNumOperands()) + " at " +
             locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.dynamic_slice' input: " + err +
             " at " + locString(&op);
    if (in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.dynamic_slice' input/result "
             "must share a dtype at " + locString(&op);
    if (!isFloatLike(in_elem) && !isIntegerLike(in_elem) &&
        in_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.dynamic_slice' v1 supports "
             "float/integer/PRED at " + locString(&op);
    int64_t R = (int64_t)in_dims.size();
    if (op.getNumOperands() != (unsigned)(R + 1))
      return "@" + funcName + ": 'stablehlo.dynamic_slice' expects 1 + R = " +
             std::to_string(R + 1) + " operands, got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    // Each start index must be a scalar i32 or i64 tensor.
    for (unsigned i = 1; i <= (unsigned)R; ++i) {
      std::vector<int64_t> idx_dims;
      PJRT_Buffer_Type idx_elem;
      if (!extractTensor(op.getOperand(i).getType(), idx_dims, idx_elem, err))
        return "@" + funcName + ": 'stablehlo.dynamic_slice' start " +
               std::to_string(i - 1) + ": " + err + " at " + locString(&op);
      if (!idx_dims.empty() ||
          (idx_elem != PJRT_Buffer_Type_S32 &&
           idx_elem != PJRT_Buffer_Type_S64))
        return "@" + funcName + ": 'stablehlo.dynamic_slice' start " +
               std::to_string(i - 1) + " must be a scalar i32 or i64 "
               "tensor at " + locString(&op);
    }
    auto sizesAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>("slice_sizes");
    if (!sizesAttr)
      return "@" + funcName + ": 'stablehlo.dynamic_slice' missing "
             "'slice_sizes' DenseI64ArrayAttr at " + locString(&op);
    llvm::ArrayRef<int64_t> sizes = sizesAttr.asArrayRef();
    if ((int64_t)sizes.size() != R)
      return "@" + funcName + ": 'stablehlo.dynamic_slice' slice_sizes "
             "length (" + std::to_string(sizes.size()) + ") must equal "
             "rank (" + std::to_string(R) + ") at " + locString(&op);
    for (int64_t i = 0; i < R; ++i) {
      if (sizes[i] < 0 || sizes[i] > in_dims[i])
        return "@" + funcName + ": 'stablehlo.dynamic_slice' slice_size[" +
               std::to_string(i) + "] = " + std::to_string(sizes[i]) +
               " out of [0, " + std::to_string(in_dims[i]) + "] at " +
               locString(&op);
      if (result_dims[i] != sizes[i])
        return "@" + funcName + ": 'stablehlo.dynamic_slice' result_dim[" +
               std::to_string(i) + "] = " + std::to_string(result_dims[i]) +
               " must equal slice_sizes[i] = " + std::to_string(sizes[i]) +
               " at " + locString(&op);
    }
    ins.input_dims = in_dims;
    ins.slice_sizes.assign(sizes.begin(), sizes.end());
    break;
  }
  case OpShape::DynamicUpdateSlice: {
    if (op.getNumOperands() < 2)
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' expects "
             "2 + R operands, got " + std::to_string(op.getNumOperands()) +
             " at " + locString(&op);
    std::vector<int64_t> in_dims, up_dims;
    PJRT_Buffer_Type in_elem, up_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' input: " +
             err + " at " + locString(&op);
    if (!extractTensor(op.getOperand(1).getType(), up_dims, up_elem, err))
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' update: " +
             err + " at " + locString(&op);
    if (in_elem != result_elem || up_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' input/"
             "update/result must share a dtype at " + locString(&op);
    if (!isFloatLike(in_elem) && !isIntegerLike(in_elem) &&
        in_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' v1 "
             "supports float/integer/PRED at " + locString(&op);
    if (in_dims != result_dims)
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' result "
             "shape must equal input shape at " + locString(&op);
    int64_t R = (int64_t)in_dims.size();
    if ((int64_t)up_dims.size() != R)
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' update "
             "rank must equal input rank at " + locString(&op);
    for (int64_t i = 0; i < R; ++i) {
      if (up_dims[i] < 0 || up_dims[i] > in_dims[i])
        return "@" + funcName + ": 'stablehlo.dynamic_update_slice' "
               "update.dim[" + std::to_string(i) + "] = " +
               std::to_string(up_dims[i]) + " out of [0, " +
               std::to_string(in_dims[i]) + "] at " + locString(&op);
    }
    if (op.getNumOperands() != (unsigned)(R + 2))
      return "@" + funcName + ": 'stablehlo.dynamic_update_slice' expects "
             "2 + R = " + std::to_string(R + 2) + " operands, got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    for (unsigned i = 2; i < op.getNumOperands(); ++i) {
      std::vector<int64_t> idx_dims;
      PJRT_Buffer_Type idx_elem;
      if (!extractTensor(op.getOperand(i).getType(), idx_dims, idx_elem, err))
        return "@" + funcName + ": 'stablehlo.dynamic_update_slice' start: "
               + err + " at " + locString(&op);
      if (!idx_dims.empty() ||
          (idx_elem != PJRT_Buffer_Type_S32 &&
           idx_elem != PJRT_Buffer_Type_S64))
        return "@" + funcName + ": 'stablehlo.dynamic_update_slice' start "
               "indices must be scalar i32 or i64 tensors at " +
               locString(&op);
    }
    ins.input_dims = in_dims;
    ins.slice_sizes.assign(up_dims.begin(), up_dims.end());
    break;
  }
  case OpShape::Gather: {
    if (op.getNumOperands() != 2)
      return "@" + funcName + ": 'stablehlo.gather' expects 2 operands "
             "(operand, start_indices), got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    std::vector<int64_t> operand_dims, idx_dims;
    PJRT_Buffer_Type operand_elem, idx_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), operand_dims, operand_elem,
                       err))
      return "@" + funcName + ": 'stablehlo.gather' operand: " + err +
             " at " + locString(&op);
    if (!extractTensor(op.getOperand(1).getType(), idx_dims, idx_elem, err))
      return "@" + funcName + ": 'stablehlo.gather' start_indices: " + err +
             " at " + locString(&op);
    if (operand_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.gather' operand and result must "
             "share a dtype at " + locString(&op);
    if (!isFloatLike(operand_elem) && !isIntegerLike(operand_elem) &&
        operand_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.gather' v1 supports "
             "float/integer/PRED at " + locString(&op);
    if (idx_elem != PJRT_Buffer_Type_S32 && idx_elem != PJRT_Buffer_Type_S64)
      return "@" + funcName + ": 'stablehlo.gather' start_indices must be "
             "i32 or i64 at " + locString(&op);

    // JAX serializes gather's dimension_numbers as a single
    // #stablehlo.gather<...> struct attribute. After bytecode_to_text.py
    // rewrites #stablehlo.NAME<INNER> → {INNER}, the rewritten attribute
    // is a top-level DictionaryAttr named "dimension_numbers" with the
    // four sub-fields stored as ArrayAttr<IntegerAttr>. Our own host-side
    // tests pass each sub-field as a separate DenseI64ArrayAttr at the
    // op level; support both. slice_sizes stays an array<i64: ...> at the
    // op level in both forms.
    auto dn_dict =
        op.getAttrOfType<mlir::DictionaryAttr>("dimension_numbers");
    auto readDims = [&](const char *attr, std::vector<int64_t> &out)
        -> std::string {
      mlir::Attribute a;
      if (dn_dict) a = dn_dict.get(attr);
      if (!a) a = op.getAttr(attr);
      if (!a) {
        // StableHLO omits empty fields from #stablehlo.gather<...>; if a
        // dict exists at all, treat a missing field as empty. Match the
        // same convention dot_general uses.
        if (dn_dict) { out.clear(); return ""; }
        return "@" + funcName + ": 'stablehlo.gather' missing '" +
               std::string(attr) + "' (expected either a top-level "
               "array<i64: ...> or a field inside a dimension_numbers={...} "
               "dict) at " + locString(&op);
      }
      if (auto da = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(a)) {
        llvm::ArrayRef<int64_t> r = da.asArrayRef();
        out.assign(r.begin(), r.end());
        return "";
      }
      if (auto arr = mlir::dyn_cast<mlir::ArrayAttr>(a)) {
        out.clear();
        for (mlir::Attribute e : arr) {
          auto ia = mlir::dyn_cast<mlir::IntegerAttr>(e);
          if (!ia)
            return "@" + funcName + ": 'stablehlo.gather' field '" +
                   std::string(attr) + "' has non-integer element at " +
                   locString(&op);
          out.push_back(ia.getInt());
        }
        return "";
      }
      return "@" + funcName + ": 'stablehlo.gather' field '" +
             std::string(attr) + "' has unsupported attribute kind at " +
             locString(&op);
    };
    std::vector<int64_t> offset_dims, collapsed, smap, slice_sz;
    std::vector<int64_t> op_batch_dims, si_batch_dims;
    if (auto e = readDims("offset_dims", offset_dims); !e.empty()) return e;
    if (auto e = readDims("collapsed_slice_dims", collapsed); !e.empty())
      return e;
    if (auto e = readDims("start_index_map", smap); !e.empty()) return e;
    if (auto e = readDims("slice_sizes", slice_sz); !e.empty()) return e;
    // Batching dims (StableHLO ≥ 1.0): may be absent in non-batched gathers.
    (void)readDims("operand_batching_dims", op_batch_dims);
    (void)readDims("start_indices_batching_dims", si_batch_dims);
    if (op_batch_dims.size() != si_batch_dims.size())
      return "@" + funcName + ": 'stablehlo.gather' operand_batching_dims "
             "and start_indices_batching_dims must have the same length at " +
             locString(&op);
    mlir::Attribute ivd_attr;
    if (dn_dict) ivd_attr = dn_dict.get("index_vector_dim");
    if (!ivd_attr) ivd_attr = op.getAttr("index_vector_dim");
    auto ivdAttr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(ivd_attr);
    if (!ivdAttr)
      return "@" + funcName + ": 'stablehlo.gather' missing 'index_vector_"
             "dim' i64 attribute at " + locString(&op);
    int64_t index_vector_dim = ivdAttr.getInt();

    // Validation. Constraints (per the StableHLO spec):
    int64_t Rop = (int64_t)operand_dims.size();
    int64_t Rsi = (int64_t)idx_dims.size();
    int64_t Rres = (int64_t)result_dims.size();
    if ((int64_t)slice_sz.size() != Rop)
      return "@" + funcName + ": 'stablehlo.gather' slice_sizes length must "
             "equal operand rank (" + std::to_string(Rop) + ") at " +
             locString(&op);
    if (index_vector_dim < 0 || index_vector_dim > Rsi)
      return "@" + funcName + ": 'stablehlo.gather' index_vector_dim out of "
             "range [0, " + std::to_string(Rsi) + "] at " + locString(&op);
    // Index vector length: 1 if index_vector_dim == Rsi (scalar case),
    // else idx_dims[index_vector_dim].
    int64_t ivl =
        (index_vector_dim == Rsi) ? 1 : idx_dims[index_vector_dim];
    if ((int64_t)smap.size() != ivl)
      return "@" + funcName + ": 'stablehlo.gather' start_index_map length "
             "(" + std::to_string(smap.size()) + ") must equal index vector "
             "length (" + std::to_string(ivl) + ") at " + locString(&op);

    // Batch dims of start_indices = rank(start_indices) minus the
    // index_vector_dim slot. Result rank = #batch + #offset_dims.
    // (Batching dims of start_indices count as part of #batch, since they
    // remain in the result; they just also constrain operand indexing.)
    int64_t Rb = (index_vector_dim == Rsi) ? Rsi : Rsi - 1;
    int64_t Rofs = (int64_t)offset_dims.size();
    if (Rres != Rb + Rofs)
      return "@" + funcName + ": 'stablehlo.gather' result rank (" +
             std::to_string(Rres) + ") must equal batch_rank (" +
             std::to_string(Rb) + ") + len(offset_dims) (" +
             std::to_string(Rofs) + ") at " + locString(&op);

    // Validate offset_dims values are unique and in [0, Rres).
    std::vector<bool> isOffset(Rres, false);
    for (int64_t d : offset_dims) {
      if (d < 0 || d >= Rres)
        return "@" + funcName + ": 'stablehlo.gather' offset_dim out of "
               "range at " + locString(&op);
      if (isOffset[d])
        return "@" + funcName + ": 'stablehlo.gather' duplicate offset_dim "
               + std::to_string(d) + " at " + locString(&op);
      isOffset[d] = true;
    }
    // collapsed_slice_dims must be a subset of operand dims with slice == 1.
    std::vector<bool> isCollapsed(Rop, false);
    for (int64_t d : collapsed) {
      if (d < 0 || d >= Rop)
        return "@" + funcName + ": 'stablehlo.gather' collapsed_slice_dim "
               "out of range at " + locString(&op);
      if (isCollapsed[d])
        return "@" + funcName + ": 'stablehlo.gather' duplicate collapsed "
               "dim at " + locString(&op);
      if (slice_sz[d] != 1)
        return "@" + funcName + ": 'stablehlo.gather' collapsed_slice_dim "
               + std::to_string(d) + " must have slice_size == 1 at " +
               locString(&op);
      isCollapsed[d] = true;
    }
    // Batching dims occupy their own operand slots: not indexed via the
    // start vector, not collapsed, not offset. Mark them so the offset-
    // pairing loop below skips over them.
    std::vector<bool> isOpBatch(Rop, false);
    for (int64_t d : op_batch_dims) {
      if (d < 0 || d >= Rop)
        return "@" + funcName + ": 'stablehlo.gather' operand_batching_dim "
               "out of range at " + locString(&op);
      if (isOpBatch[d] || isCollapsed[d])
        return "@" + funcName + ": 'stablehlo.gather' operand_batching_dim "
               + std::to_string(d) + " conflicts with another role at " +
               locString(&op);
      if (slice_sz[d] != 1)
        return "@" + funcName + ": 'stablehlo.gather' operand_batching_dim "
               + std::to_string(d) + " must have slice_size == 1 at " +
               locString(&op);
      isOpBatch[d] = true;
    }
    // Check that the # of non-collapsed, non-batching slice dims = # of
    // offset_dims (the batching dims are matched 1:1 with start_indices
    // batching dims and surface as part of the batch result extents).
    int64_t nNonCollapsedOffsets = 0;
    for (int64_t i = 0; i < Rop; ++i)
      if (!isCollapsed[i] && !isOpBatch[i]) ++nNonCollapsedOffsets;
    if (nNonCollapsedOffsets != Rofs)
      return "@" + funcName + ": 'stablehlo.gather' #non-collapsed "
             "non-batching slice dims (" + std::to_string(nNonCollapsedOffsets) +
             ") must equal len(offset_dims) (" + std::to_string(Rofs) +
             ") at " + locString(&op);
    // Result extents along offset_dims must match the non-collapsed slice
    // sizes in operand-axis order. Sorting offset_dims to enumerate them in
    // result-axis order would be wrong — the spec pairs them by *position*.
    {
      // offset_dims is given in ascending result-axis order in well-formed
      // stablehlo; we enforce this and pair by operand-axis order.
      for (size_t i = 1; i < offset_dims.size(); ++i)
        if (offset_dims[i] <= offset_dims[i - 1])
          return "@" + funcName + ": 'stablehlo.gather' offset_dims must be "
                 "strictly ascending at " + locString(&op);
      size_t off_i = 0;
      for (int64_t i = 0; i < Rop; ++i) {
        if (isCollapsed[i] || isOpBatch[i]) continue;
        if (result_dims[offset_dims[off_i]] != slice_sz[i])
          return "@" + funcName + ": 'stablehlo.gather' result extent at "
                 "offset_dim doesn't match non-collapsed slice size at " +
                 locString(&op);
        ++off_i;
      }
    }
    // Validate batch result extents.
    {
      size_t b_i = 0;
      for (int64_t i = 0; i < Rsi; ++i) {
        if (i == index_vector_dim) continue;
        // Find the batch slot in result: positions not in offset_dims, in
        // ascending order.
        while (b_i < (size_t)Rres && isOffset[b_i]) ++b_i;
        if (b_i >= (size_t)Rres ||
            result_dims[b_i] != idx_dims[i])
          return "@" + funcName + ": 'stablehlo.gather' batch result extent "
                 "doesn't match start_indices shape at " + locString(&op);
        ++b_i;
      }
    }

    ins.input_dims = operand_dims;
    ins.offset_dims = offset_dims;
    ins.collapsed_slice_dims = collapsed;
    ins.start_index_map = smap;
    ins.slice_sizes = slice_sz;
    ins.index_vector_dim = index_vector_dim;
    ins.operand_batching_dims = std::move(op_batch_dims);
    ins.start_indices_batching_dims = std::move(si_batch_dims);
    break;
  }
  case OpShape::Sort: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.sort' v1 supports single-tensor "
             "sort (got " + std::to_string(op.getNumOperands()) +
             " operands) at " + locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.sort' operand: " + err + " at " +
             locString(&op);
    if (in_elem != result_elem || !isFloatLike(in_elem))
      return "@" + funcName + ": 'stablehlo.sort' v1 supports a single "
             "float dtype shared by input + result at " + locString(&op);
    if (in_dims != result_dims)
      return "@" + funcName + ": 'stablehlo.sort' result shape must equal "
             "input shape at " + locString(&op);
    int64_t R = (int64_t)in_dims.size();
    auto dimAttr = op.getAttrOfType<mlir::IntegerAttr>("dimension");
    int64_t axis = dimAttr ? dimAttr.getInt() : R - 1;
    if (axis < 0) axis = R + axis;  // -1 = last
    if (axis < 0 || axis >= R)
      return "@" + funcName + ": 'stablehlo.sort' dimension out of range at "
             + locString(&op);
    // Body region: one compare op + return. Read direction.
    if (op.getNumRegions() != 1 || op.getRegion(0).getBlocks().size() != 1)
      return "@" + funcName + ": 'stablehlo.sort' body must be a single "
             "block at " + locString(&op);
    mlir::Block &body = op.getRegion(0).front();
    if (body.getNumArguments() != 2)
      return "@" + funcName + ": 'stablehlo.sort' body must take 2 "
             "arguments (a, b) at " + locString(&op);
    for (mlir::BlockArgument barg : body.getArguments()) {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(barg.getType());
      if (!t || !t.hasStaticShape() || !t.getShape().empty())
        return "@" + funcName + ": 'stablehlo.sort' body args must be "
               "scalar tensors at " + locString(&op);
      if (mlirElementToPjrtType(t.getElementType()) != in_elem)
        return "@" + funcName + ": 'stablehlo.sort' body arg dtype must "
               "match input dtype at " + locString(&op);
    }
    // Two paths: the fast direct-compare body, and the generic
    // "run body as comparator" path for the multi-op bodies JAX produces
    // (NaN canonicalization, total-order tie-breaking, …).
    mlir::Operation *term = nullptr;
    int op_count = 0;
    mlir::Operation *inner_only = nullptr;
    for (mlir::Operation &b : body.getOperations()) {
      if (b.getName().getStringRef() == "stablehlo.return") {
        term = &b;
      } else {
        ++op_count;
        if (op_count == 1) inner_only = &b;
      }
    }
    if (!term)
      return "@" + funcName + ": 'stablehlo.sort' body missing "
             "stablehlo.return at " + locString(&op);
    bool simple_body = op_count == 1 &&
                       inner_only->getName().getStringRef() ==
                           "stablehlo.compare" &&
                       term->getNumOperands() == 1 &&
                       term->getOperand(0) == inner_only->getResult(0);
    if (simple_body) {
      // Verify the compare reads the block arguments in order (a, b).
      // A reversed compare (LT %b, %a) means a > b, i.e. descending —
      // treating it as ascending would silently sort the wrong way.
      if (inner_only->getNumOperands() != 2 ||
          inner_only->getOperand(0) != body.getArgument(0) ||
          inner_only->getOperand(1) != body.getArgument(1))
        simple_body = false;
      // TOTALORDER has different NaN/signed-zero semantics than the
      // native comparison std::sort uses — fall through to the generic
      // body-execution path for those.
      if (simple_body) {
        if (auto ctAttr = inner_only->getAttrOfType<mlir::StringAttr>(
                "compare_type"))
          if (ctAttr.getValue() == "TOTALORDER")
            simple_body = false;
      }
    }
    if (simple_body) {
      auto dirAttr = inner_only->getAttrOfType<mlir::StringAttr>(
          "comparison_direction");
      if (!dirAttr)
        return "@" + funcName + ": 'stablehlo.sort' compare missing "
               "'comparison_direction' StringAttr at " + locString(inner_only);
      llvm::StringRef d = dirAttr.getValue();
      if (d == "LT")
        ins.kind = HostOp::SortAsc;
      else if (d == "GT")
        ins.kind = HostOp::SortDesc;
      else
        simple_body = false;  // fall through to generic path
    }
    if (!simple_body) {
      // Generic comparator: lower the body region into a ProgramFragment
      // and use it at runtime as a pairwise comparator. The body may
      // implicitly capture outer constants (JAX's NaN-canonicalizing
      // sort body does), so use lowerRegionWithCaptures and stash the
      // capture indices in while_body_captures (re-used here — the
      // executor reads it via that name).
      ins.kind = HostOp::SortByBody;
      ins.body_program = std::make_shared<ProgramFragment>();
      if (auto e = lowerRegionWithCaptures(
              op.getRegion(0), funcName + " sort body", ssa,
              *ins.body_program, ins.while_body_captures); !e.empty())
        return e;
      if (ins.body_program->output_ssa.size() != 1)
        return "@" + funcName + ": 'stablehlo.sort' body must return exactly "
               "1 PRED scalar at " + locString(&op);
    }
    ins.sort_dimension = axis;
    break;
  }
  case OpShape::Scatter: {
    if (op.getNumOperands() != 3)
      return "@" + funcName + ": 'stablehlo.scatter' expects 3 operands "
             "(input, scatter_indices, updates), got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    std::vector<int64_t> in_dims, si_dims, up_dims;
    PJRT_Buffer_Type in_elem, si_elem, up_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.scatter' input: " + err + " at " +
             locString(&op);
    if (!extractTensor(op.getOperand(1).getType(), si_dims, si_elem, err))
      return "@" + funcName + ": 'stablehlo.scatter' scatter_indices: " + err +
             " at " + locString(&op);
    if (!extractTensor(op.getOperand(2).getType(), up_dims, up_elem, err))
      return "@" + funcName + ": 'stablehlo.scatter' updates: " + err +
             " at " + locString(&op);
    if (in_elem != result_elem || up_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.scatter' input/updates/result "
             "must share one dtype at " + locString(&op);
    if (!isFloatLike(in_elem) && !isIntegerLike(in_elem) &&
        in_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.scatter' v1 supports "
             "float/integer/PRED at " + locString(&op);
    if (si_elem != PJRT_Buffer_Type_S32 && si_elem != PJRT_Buffer_Type_S64)
      return "@" + funcName + ": 'stablehlo.scatter' scatter_indices must be "
             "i32 or i64 at " + locString(&op);
    if (result_dims != in_dims)
      return "@" + funcName + ": 'stablehlo.scatter' result shape must equal "
             "input shape at " + locString(&op);

    // JAX serializes scatter's dimension_numbers as a single
    // #stablehlo.scatter<...> struct attribute; bytecode_to_text.py
    // rewrites it to a top-level DictionaryAttr. Our own host tests pass
    // each sub-field as a separate DenseI64ArrayAttr. Support both.
    auto scn_dict =
        op.getAttrOfType<mlir::DictionaryAttr>("scatter_dimension_numbers");
    auto readDims = [&](const char *a, std::vector<int64_t> &out) -> std::string {
      mlir::Attribute attr;
      if (scn_dict) attr = scn_dict.get(a);
      if (!attr) attr = op.getAttr(a);
      if (!attr) {
        if (scn_dict) { out.clear(); return ""; }
        return "@" + funcName + ": 'stablehlo.scatter' missing '" +
               std::string(a) + "' (expected either a top-level "
               "array<i64: ...> or a field inside a "
               "scatter_dimension_numbers={...} dict) at " + locString(&op);
      }
      if (auto da = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(attr)) {
        llvm::ArrayRef<int64_t> r = da.asArrayRef();
        out.assign(r.begin(), r.end());
        return "";
      }
      if (auto arr = mlir::dyn_cast<mlir::ArrayAttr>(attr)) {
        out.clear();
        for (mlir::Attribute e : arr) {
          auto ia = mlir::dyn_cast<mlir::IntegerAttr>(e);
          if (!ia)
            return "@" + funcName + ": 'stablehlo.scatter' field '" +
                   std::string(a) + "' has non-integer element at " +
                   locString(&op);
          out.push_back(ia.getInt());
        }
        return "";
      }
      return "@" + funcName + ": 'stablehlo.scatter' field '" +
             std::string(a) + "' has unsupported attribute kind at " +
             locString(&op);
    };
    std::vector<int64_t> uwd, iwd, sdtod;
    if (auto e = readDims("update_window_dims", uwd); !e.empty()) return e;
    if (auto e = readDims("inserted_window_dims", iwd); !e.empty()) return e;
    if (auto e = readDims("scatter_dims_to_operand_dims", sdtod); !e.empty())
      return e;
    std::vector<int64_t> input_batching_dims, sci_batching_dims;
    (void)readDims("input_batching_dims", input_batching_dims);
    (void)readDims("scatter_indices_batching_dims", sci_batching_dims);
    if (input_batching_dims.size() != sci_batching_dims.size())
      return "@" + funcName + ": 'stablehlo.scatter' input_batching_dims "
             "and scatter_indices_batching_dims must have the same length "
             "at " + locString(&op);
    mlir::Attribute ivd_attr;
    if (scn_dict) ivd_attr = scn_dict.get("index_vector_dim");
    if (!ivd_attr) ivd_attr = op.getAttr("index_vector_dim");
    int64_t ivd;
    if (auto ivdAttr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(ivd_attr)) {
      ivd = ivdAttr.getInt();
    } else if (scn_dict) {
      // StableHLO default: index_vector_dim == rank(scatter_indices) means
      // each index is a scalar (no per-position index vector).
      ivd = (int64_t)si_dims.size();
    } else {
      return "@" + funcName + ": 'stablehlo.scatter' missing "
             "'index_vector_dim' i64 attribute at " + locString(&op);
    }

    // Body region must be one of: stablehlo.return(%arg1) [replacement] or
    // stablehlo.add(%arg0, %arg1) ; stablehlo.return [accumulate]. Block
    // args are 2 scalar f32 tensors.
    if (op.getNumRegions() != 1 || op.getRegion(0).getBlocks().size() != 1)
      return "@" + funcName + ": 'stablehlo.scatter' body must be a single "
             "block at " + locString(&op);
    mlir::Block &body = op.getRegion(0).front();
    if (body.getNumArguments() != 2)
      return "@" + funcName + ": 'stablehlo.scatter' body must take 2 args "
             "(current, update) at " + locString(&op);
    for (mlir::BlockArgument barg : body.getArguments()) {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(barg.getType());
      if (!t || !t.hasStaticShape() || !t.getShape().empty())
        return "@" + funcName + ": 'stablehlo.scatter' body args must be "
               "scalar tensors at " + locString(&op);
      if (mlirElementToPjrtType(t.getElementType()) != in_elem)
        return "@" + funcName + ": 'stablehlo.scatter' body arg dtype must "
               "match input dtype at " + locString(&op);
    }
    // Walk body ops, find return.
    mlir::Operation *bret = nullptr;
    std::vector<mlir::Operation *> body_ops;
    for (mlir::Operation &bop : body.getOperations()) {
      if (bop.getName().getStringRef() == "stablehlo.return") {
        bret = &bop;
        continue;
      }
      body_ops.push_back(&bop);
    }
    if (!bret || bret->getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.scatter' body must end with "
             "stablehlo.return(<one value>) at " + locString(&op);
    HostOp body_kind;
    mlir::Value ret_val = bret->getOperand(0);
    if (body_ops.empty()) {
      // Pure forwarding: return arg0 = identity-current (rare), return arg1
      // = replacement.
      auto ba = mlir::dyn_cast<mlir::BlockArgument>(ret_val);
      if (!ba || ba.getArgNumber() != 1)
        return "@" + funcName + ": 'stablehlo.scatter' body with no inner "
               "ops must return arg1 (replacement) at " + locString(&op);
      body_kind = HostOp::ScatterReplace;
    } else if (body_ops.size() == 1) {
      mlir::Operation &inner = *body_ops[0];
      if (inner.getName().getStringRef() != "stablehlo.add")
        return "@" + funcName + ": 'stablehlo.scatter' body's inner op must "
               "be stablehlo.add (only replacement and add bodies are "
               "supported in v1) — got '" +
               inner.getName().getStringRef().str() + "' at " +
               locString(&inner);
      if (inner.getNumOperands() != 2 || ret_val != inner.getResult(0))
        return "@" + funcName + ": 'stablehlo.scatter' body must be "
               "`stablehlo.add(arg0, arg1)`; return must hand back the add "
               "result at " + locString(&inner);
      // Check operands are the two block args (any order — add is commutative).
      auto is_ba = [&](mlir::Value v, unsigned which) {
        auto b = mlir::dyn_cast<mlir::BlockArgument>(v);
        return b && b.getOwner() == &body && b.getArgNumber() == which;
      };
      bool ok = (is_ba(inner.getOperand(0), 0) && is_ba(inner.getOperand(1), 1))
                || (is_ba(inner.getOperand(0), 1) && is_ba(inner.getOperand(1), 0));
      if (!ok)
        return "@" + funcName + ": 'stablehlo.scatter' body add must use "
               "the block args at " + locString(&inner);
      body_kind = HostOp::ScatterAdd;
    } else {
      return "@" + funcName + ": 'stablehlo.scatter' body must be either "
             "replacement (`return arg1`) or accumulate (`add(arg0, arg1); "
             "return`) — got " + std::to_string(body_ops.size()) +
             " ops at " + locString(&op);
    }

    ins.kind = body_kind;
    ins.input_dims = in_dims;
    ins.update_window_dims = uwd;
    ins.inserted_window_dims = iwd;
    ins.scatter_dims_to_operand_dims = sdtod;
    ins.scatter_index_vector_dim = ivd;
    ins.input_batching_dims = std::move(input_batching_dims);
    ins.scatter_indices_batching_dims = std::move(sci_batching_dims);
    ins.slice_sizes = up_dims;  // reused field; we need updates shape at runtime
    break;
  }
  case OpShape::ReduceWindow: {
    if (op.getNumOperands() != 2)
      return "@" + funcName + ": 'stablehlo.reduce_window' expects 2 "
             "operands (input, init), got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    std::vector<int64_t> in_dims, init_dims;
    PJRT_Buffer_Type in_elem, init_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.reduce_window' input: " + err +
             " at " + locString(&op);
    if (!extractTensor(op.getOperand(1).getType(), init_dims, init_elem, err))
      return "@" + funcName + ": 'stablehlo.reduce_window' init: " + err +
             " at " + locString(&op);
    if ((!isFloatLike(in_elem) && !isIntegerLike(in_elem) &&
         in_elem != PJRT_Buffer_Type_PRED) || in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.reduce_window' input/result "
             "must share a numeric (or PRED) dtype at " + locString(&op);
    if (init_elem != in_elem || !init_dims.empty())
      return "@" + funcName + ": 'stablehlo.reduce_window' init must be a "
             "scalar of the same dtype at " + locString(&op);
    auto wdAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
        "window_dimensions");
    if (!wdAttr)
      return "@" + funcName + ": 'stablehlo.reduce_window' missing "
             "'window_dimensions' DenseI64ArrayAttr at " + locString(&op);
    llvm::ArrayRef<int64_t> wd = wdAttr.asArrayRef();
    int64_t R = (int64_t)in_dims.size();
    if ((int64_t)wd.size() != R)
      return "@" + funcName + ": 'stablehlo.reduce_window' window_dimensions "
             "length must equal input rank (" + std::to_string(R) + ") at " +
             locString(&op);
    // Strides default to 1 per axis if not provided.
    std::vector<int64_t> strides(R, 1);
    if (auto wsAttr = op.getAttrOfType<mlir::DenseI64ArrayAttr>(
            "window_strides")) {
      llvm::ArrayRef<int64_t> s = wsAttr.asArrayRef();
      if ((int64_t)s.size() != R)
        return "@" + funcName + ": 'stablehlo.reduce_window' window_strides "
               "length must equal input rank at " + locString(&op);
      strides.assign(s.begin(), s.end());
    }
    // Reject non-trivial dilation / padding in v1.
    auto rejectIfNonDefault = [&](const char *attr,
                                  int64_t default_v) -> std::string {
      auto a = op.getAttrOfType<mlir::DenseI64ArrayAttr>(attr);
      if (!a) return "";
      for (int64_t v : a.asArrayRef())
        if (v != default_v)
          return "@" + funcName + ": 'stablehlo.reduce_window' attribute '" +
                 std::string(attr) + "' with non-default value " +
                 std::to_string(v) + " not supported (v1) at " +
                 locString(&op);
      return "";
    };
    if (auto e = rejectIfNonDefault("base_dilations", 1); !e.empty()) return e;
    if (auto e = rejectIfNonDefault("window_dilations", 1); !e.empty()) return e;
    // Padding can arrive as either a flat DenseI64ArrayAttr of length 2R
    // (low0, high0, low1, high1, ...) or as a DenseIntElementsAttr of shape
    // <R x 2>. JAX emits the latter; our own tests use the former.
    std::vector<int64_t> pad_low(R, 0), pad_high(R, 0);
    if (auto pflat = op.getAttrOfType<mlir::DenseI64ArrayAttr>("padding")) {
      llvm::ArrayRef<int64_t> v = pflat.asArrayRef();
      if ((int64_t)v.size() != 2 * R)
        return "@" + funcName + ": 'stablehlo.reduce_window' padding length "
               "must be 2*rank (" + std::to_string(2 * R) + ") at " +
               locString(&op);
      for (int64_t i = 0; i < R; ++i) {
        pad_low[i]  = v[2 * i];
        pad_high[i] = v[2 * i + 1];
      }
    } else if (auto pdense =
                   op.getAttrOfType<mlir::DenseIntElementsAttr>("padding")) {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(pdense.getType());
      if (!t || t.getShape() != llvm::ArrayRef<int64_t>{R, 2})
        return "@" + funcName + ": 'stablehlo.reduce_window' padding tensor "
               "must have shape <" + std::to_string(R) + "x2> at " +
               locString(&op);
      auto it = pdense.getValues<int64_t>().begin();
      for (int64_t i = 0; i < R; ++i) {
        pad_low[i]  = *it++;
        pad_high[i] = *it++;
      }
    }
    for (int64_t i = 0; i < R; ++i) {
      if (pad_low[i] < 0 || pad_high[i] < 0)
        return "@" + funcName + ": 'stablehlo.reduce_window' negative "
               "padding not supported at " + locString(&op);
    }
    // Validate strides and expected result shape (with padding applied).
    for (int64_t i = 0; i < R; ++i) {
      if (wd[i] < 1 || strides[i] < 1)
        return "@" + funcName + ": 'stablehlo.reduce_window' window/stride "
               "must be >= 1 at " + locString(&op);
      int64_t padded = in_dims[i] + pad_low[i] + pad_high[i];
      int64_t expected = (padded - wd[i]) / strides[i] + 1;
      if (expected < 0) expected = 0;
      if (result_dims[i] != expected)
        return "@" + funcName + ": 'stablehlo.reduce_window' result_dim[" +
               std::to_string(i) + "] = " + std::to_string(result_dims[i]) +
               " doesn't match expected " + std::to_string(expected) +
               " (window=" + std::to_string(wd[i]) + ", stride=" +
               std::to_string(strides[i]) + ", pad_lo=" +
               std::to_string(pad_low[i]) + ", pad_hi=" +
               std::to_string(pad_high[i]) + ") at " + locString(&op);
    }
    // Body: same recognizer as reduce.
    if (op.getNumRegions() != 1 || op.getRegion(0).getBlocks().size() != 1)
      return "@" + funcName + ": 'stablehlo.reduce_window' body must be a "
             "single block at " + locString(&op);
    mlir::Block &body = op.getRegion(0).front();
    if (body.getNumArguments() != 2)
      return "@" + funcName + ": 'stablehlo.reduce_window' body must take 2 "
             "scalar args at " + locString(&op);
    for (mlir::BlockArgument barg : body.getArguments()) {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(barg.getType());
      if (!t || !t.hasStaticShape() || !t.getShape().empty())
        return "@" + funcName + ": 'stablehlo.reduce_window' body args must "
               "be scalar tensors at " + locString(&op);
      if (mlirElementToPjrtType(t.getElementType()) != in_elem)
        return "@" + funcName + ": 'stablehlo.reduce_window' body arg dtype "
               "must match input dtype at " + locString(&op);
    }
    if (body.getOperations().size() != 2)
      return "@" + funcName + ": 'stablehlo.reduce_window' body must contain "
             "exactly 1 op + a stablehlo.return at " + locString(&op);
    mlir::Operation &inner = body.front();
    mlir::Operation *term = body.getTerminator();
    if (!term || term->getName().getStringRef() != "stablehlo.return" ||
        term->getNumOperands() != 1 ||
        term->getOperand(0) != inner.getResult(0))
      return "@" + funcName + ": 'stablehlo.reduce_window' body's return "
             "must hand back the inner op's result at " + locString(&op);
    llvm::StringRef innerName = inner.getName().getStringRef();
    if (innerName == "stablehlo.add")
      ins.kind = HostOp::ReduceWindowAdd;
    else if (innerName == "stablehlo.multiply")
      ins.kind = HostOp::ReduceWindowMul;
    else if (innerName == "stablehlo.maximum")
      ins.kind = HostOp::ReduceWindowMax;
    else if (innerName == "stablehlo.minimum")
      ins.kind = HostOp::ReduceWindowMin;
    else
      return "@" + funcName + ": 'stablehlo.reduce_window' body op '" +
             innerName.str() + "' not supported (try add/multiply/maximum/"
             "minimum) at " + locString(&inner);

    ins.input_dims = in_dims;
    ins.window_dimensions.assign(wd.begin(), wd.end());
    ins.window_strides = std::move(strides);
    ins.window_padding_low = std::move(pad_low);
    ins.window_padding_high = std::move(pad_high);
    break;
  }
  case OpShape::Convolution: {
    if (op.getNumOperands() != 2)
      return "@" + funcName + ": 'stablehlo.convolution' expects 2 operands "
             "(input, kernel) at " + locString(&op);
    std::vector<int64_t> in_dims, kr_dims;
    PJRT_Buffer_Type in_elem, kr_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.convolution' input: " + err +
             " at " + locString(&op);
    if (!extractTensor(op.getOperand(1).getType(), kr_dims, kr_elem, err))
      return "@" + funcName + ": 'stablehlo.convolution' kernel: " + err +
             " at " + locString(&op);
    if (!isFloatLike(in_elem) || in_elem != kr_elem ||
        in_elem != result_elem)
      return "@" + funcName + ": 'stablehlo.convolution' input/kernel/"
             "result must share one float dtype at " + locString(&op);
    if (in_dims.size() != kr_dims.size() ||
        in_dims.size() != result_dims.size())
      return "@" + funcName + ": 'stablehlo.convolution' input/kernel/result "
             "must have the same rank at " + locString(&op);
    // Read dimension_numbers as separate i64 / DenseI64ArrayAttr fields.
    auto readI64 = [&](const char *attr, int64_t &out) -> std::string {
      auto a = op.getAttrOfType<mlir::IntegerAttr>(attr);
      if (!a)
        return "@" + funcName + ": 'stablehlo.convolution' missing i64 "
               "attribute '" + std::string(attr) + "' at " + locString(&op);
      out = a.getInt();
      return "";
    };
    auto readArr = [&](const char *attr, std::vector<int64_t> &out)
        -> std::string {
      auto a = op.getAttrOfType<mlir::DenseI64ArrayAttr>(attr);
      if (!a)
        return "@" + funcName + ": 'stablehlo.convolution' missing "
               "DenseI64ArrayAttr '" + std::string(attr) + "' at " +
               locString(&op);
      llvm::ArrayRef<int64_t> r = a.asArrayRef();
      out.assign(r.begin(), r.end());
      return "";
    };
    int64_t in_b, in_f, k_in_f, k_out_f, out_b, out_f;
    std::vector<int64_t> in_sp, k_sp, out_sp;
    if (auto e = readI64("input_batch_dimension", in_b); !e.empty()) return e;
    if (auto e = readI64("input_feature_dimension", in_f); !e.empty()) return e;
    if (auto e = readArr("input_spatial_dimensions", in_sp); !e.empty()) return e;
    if (auto e = readI64("kernel_input_feature_dimension", k_in_f); !e.empty())
      return e;
    if (auto e = readI64("kernel_output_feature_dimension", k_out_f); !e.empty())
      return e;
    if (auto e = readArr("kernel_spatial_dimensions", k_sp); !e.empty()) return e;
    if (auto e = readI64("output_batch_dimension", out_b); !e.empty()) return e;
    if (auto e = readI64("output_feature_dimension", out_f); !e.empty()) return e;
    if (auto e = readArr("output_spatial_dimensions", out_sp); !e.empty()) return e;
    if (in_sp.size() != k_sp.size() || in_sp.size() != out_sp.size())
      return "@" + funcName + ": 'stablehlo.convolution' spatial_dimensions "
             "lists must have the same length at " + locString(&op);
    int64_t S = (int64_t)in_sp.size();
    // window_strides defaults to 1 per spatial axis.
    std::vector<int64_t> strides(S, 1);
    if (auto a = op.getAttrOfType<mlir::DenseI64ArrayAttr>("window_strides")) {
      llvm::ArrayRef<int64_t> r = a.asArrayRef();
      if ((int64_t)r.size() != S)
        return "@" + funcName + ": 'stablehlo.convolution' window_strides "
               "length must equal #spatial dims (" + std::to_string(S) +
               ") at " + locString(&op);
      strides.assign(r.begin(), r.end());
    }
    for (int64_t i = 0; i < S; ++i)
      if (strides[i] < 1)
        return "@" + funcName + ": 'stablehlo.convolution' window_strides["
               + std::to_string(i) + "] = " + std::to_string(strides[i])
               + " must be >= 1 at " + locString(&op);
    // Reject anything we don't support in v1.
    auto rejectIfNonDefault = [&](const char *attr,
                                  int64_t default_v) -> std::string {
      auto a = op.getAttrOfType<mlir::DenseI64ArrayAttr>(attr);
      if (!a) return "";
      for (int64_t v : a.asArrayRef())
        if (v != default_v)
          return "@" + funcName + ": 'stablehlo.convolution' attribute '" +
                 std::string(attr) + "' with non-default value " +
                 std::to_string(v) + " not supported (v1) at " +
                 locString(&op);
      return "";
    };
    if (auto e = rejectIfNonDefault("lhs_dilation", 1); !e.empty()) return e;
    if (auto e = rejectIfNonDefault("rhs_dilation", 1); !e.empty()) return e;
    // Padding: accept either a flat DenseI64ArrayAttr (2*S entries:
    // lo_0, hi_0, lo_1, hi_1, ...) or a DenseIntElementsAttr<S x 2>.
    // Negative padding isn't supported. The executor walks the padded
    // input coordinate space and skips out-of-range positions.
    int64_t S_for_pad = (int64_t)in_sp.size();
    std::vector<int64_t> conv_pad_low(S_for_pad, 0),
                         conv_pad_high(S_for_pad, 0);
    if (auto pflat = op.getAttrOfType<mlir::DenseI64ArrayAttr>("padding")) {
      llvm::ArrayRef<int64_t> v = pflat.asArrayRef();
      if ((int64_t)v.size() != 2 * S_for_pad)
        return "@" + funcName + ": 'stablehlo.convolution' flat padding "
               "length must be 2 * #spatial at " + locString(&op);
      for (int64_t i = 0; i < S_for_pad; ++i) {
        conv_pad_low[i]  = v[2 * i];
        conv_pad_high[i] = v[2 * i + 1];
      }
    } else if (auto pdense =
                   op.getAttrOfType<mlir::DenseIntElementsAttr>("padding")) {
      auto t = mlir::dyn_cast<mlir::RankedTensorType>(pdense.getType());
      if (!t || t.getShape() != llvm::ArrayRef<int64_t>{S_for_pad, 2})
        return "@" + funcName + ": 'stablehlo.convolution' padding tensor "
               "must have shape <#spatial x 2> at " + locString(&op);
      auto it = pdense.getValues<int64_t>().begin();
      for (int64_t i = 0; i < S_for_pad; ++i) {
        conv_pad_low[i]  = *it++;
        conv_pad_high[i] = *it++;
      }
    }
    for (int64_t i = 0; i < S_for_pad; ++i)
      if (conv_pad_low[i] < 0 || conv_pad_high[i] < 0)
        return "@" + funcName + ": 'stablehlo.convolution' negative "
               "padding not supported at " + locString(&op);
    if (auto a = op.getAttrOfType<mlir::IntegerAttr>("feature_group_count"))
      if (a.getInt() != 1)
        return "@" + funcName + ": 'stablehlo.convolution' "
               "feature_group_count != 1 not supported in v1 at " +
               locString(&op);
    if (auto a = op.getAttrOfType<mlir::IntegerAttr>("batch_group_count"))
      if (a.getInt() != 1)
        return "@" + funcName + ": 'stablehlo.convolution' "
               "batch_group_count != 1 not supported in v1 at " +
               locString(&op);
    // Validate axes are in range and unique. Just trust the layout — checks
    // come at runtime via the executor's index walk.
    // Validate expected result shape.
    int64_t N = in_dims[in_b];
    int64_t C_in = in_dims[in_f];
    int64_t C_out = kr_dims[k_out_f];
    if (kr_dims[k_in_f] != C_in)
      return "@" + funcName + ": 'stablehlo.convolution' kernel input_feature "
             "dim (" + std::to_string(kr_dims[k_in_f]) + ") must match input "
             "feature dim (" + std::to_string(C_in) + ") at " + locString(&op);
    if (result_dims[out_b] != N || result_dims[out_f] != C_out)
      return "@" + funcName + ": 'stablehlo.convolution' result batch/"
             "feature extents must match at " + locString(&op);
    for (int64_t i = 0; i < S; ++i) {
      int64_t in_size = in_dims[in_sp[i]];
      int64_t k_size = kr_dims[k_sp[i]];
      int64_t out_size = result_dims[out_sp[i]];
      int64_t padded = in_size + conv_pad_low[i] + conv_pad_high[i];
      // When padded < k_size the window never fits: the extent is 0, not
      // what C++ truncating division would give ((padded-k_size)/strides+1
      // could be 1 for padded=1, k_size=3, stride=3).
      int64_t expected =
          padded < k_size ? 0 : (padded - k_size) / strides[i] + 1;
      if (out_size != expected)
        return "@" + funcName + ": 'stablehlo.convolution' result spatial "
               "extent " + std::to_string(i) + " = " + std::to_string(out_size)
               + " doesn't match expected " + std::to_string(expected) +
               " (window=" + std::to_string(k_size) + ", stride=" +
               std::to_string(strides[i]) + ", pad_lo=" +
               std::to_string(conv_pad_low[i]) + ", pad_hi=" +
               std::to_string(conv_pad_high[i]) + ") at " + locString(&op);
    }
    ins.conv_input_batch_dim = in_b;
    ins.conv_input_feature_dim = in_f;
    ins.conv_input_spatial_dims = std::move(in_sp);
    ins.conv_kernel_input_feature_dim = k_in_f;
    ins.conv_kernel_output_feature_dim = k_out_f;
    ins.conv_kernel_spatial_dims = std::move(k_sp);
    ins.conv_output_batch_dim = out_b;
    ins.conv_output_feature_dim = out_f;
    ins.conv_output_spatial_dims = std::move(out_sp);
    ins.conv_padding_low  = std::move(conv_pad_low);
    ins.conv_padding_high = std::move(conv_pad_high);
    ins.window_strides = std::move(strides);
    break;
  }
  case OpShape::IsFinite: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.is_finite' expects 1 operand at "
             + locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.is_finite' operand: " + err +
             " at " + locString(&op);
    if (in_elem != PJRT_Buffer_Type_F32)
      return "@" + funcName + ": 'stablehlo.is_finite' v1 supports f32 "
             "input only at " + locString(&op);
    if (result_elem != PJRT_Buffer_Type_PRED || in_dims != result_dims)
      return "@" + funcName + ": 'stablehlo.is_finite' result must be PRED "
             "with the same shape as input at " + locString(&op);
    break;
  }
  case OpShape::Reverse: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.reverse' expects 1 operand at " +
             locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.reverse' operand: " + err +
             " at " + locString(&op);
    if (in_elem != result_elem || in_dims != result_dims)
      return "@" + funcName + ": 'stablehlo.reverse' must preserve "
             "shape + dtype at " + locString(&op);
    auto a = op.getAttrOfType<mlir::DenseI64ArrayAttr>("dimensions");
    if (!a)
      return "@" + funcName + ": 'stablehlo.reverse' missing 'dimensions' "
             "DenseI64ArrayAttr at " + locString(&op);
    llvm::ArrayRef<int64_t> r = a.asArrayRef();
    int64_t R = (int64_t)in_dims.size();
    for (int64_t d : r)
      if (d < 0 || d >= R)
        return "@" + funcName + ": 'stablehlo.reverse' dimension " +
               std::to_string(d) + " out of range at " + locString(&op);
    ins.reverse_dimensions.assign(r.begin(), r.end());
    break;
  }
  case OpShape::BitcastConvert: {
    if (op.getNumOperands() != 1)
      return "@" + funcName + ": 'stablehlo.bitcast_convert' expects 1 "
             "operand at " + locString(&op);
    std::vector<int64_t> in_dims;
    PJRT_Buffer_Type in_elem;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), in_dims, in_elem, err))
      return "@" + funcName + ": 'stablehlo.bitcast_convert' operand: " +
             err + " at " + locString(&op);
    // v1 restriction: same shape AND same total byte count. Same shape +
    // same elementBytes → bytes are 1:1 preserved.
    if (in_dims != result_dims)
      return "@" + funcName + ": 'stablehlo.bitcast_convert' v1 requires "
             "same shape (got " + std::to_string(in_dims.size()) + "d vs " +
             std::to_string(result_dims.size()) + "d) at " + locString(&op);
    size_t in_b = elementBytes(in_elem);
    size_t out_b = elementBytes(result_elem);
    if (in_b == 0 || out_b == 0 || in_b != out_b)
      return "@" + funcName + ": 'stablehlo.bitcast_convert' v1 requires "
             "same elementBytes on both sides (" + std::to_string(in_b) +
             " vs " + std::to_string(out_b) + ") at " + locString(&op);
    break;
  }
  case OpShape::Case:
    // stablehlo.case is dispatched via lowerCase before this switch is
    // reached. This arm is present only to keep -Wswitch happy.
    break;
  case OpShape::BinarySameType:
  case OpShape::UnarySameType: {
    unsigned expected = (recognized->shape == OpShape::BinarySameType) ? 2 : 1;
    if (op.getNumOperands() != expected)
      return "@" + funcName + ": '" + op_name.str() + "' expects " +
             std::to_string(expected) + " operands, got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    bool need_pred = kindExpectsPredOperand(recognized->kind);
    // stablehlo.{and,or,xor,not} are logical-on-PRED *or* bitwise-on-integer.
    // The single op-name is reused for both. Accept either: PRED → logical,
    // integer → bitwise. The executor branches on element_type at runtime.
    if (need_pred && result_elem != PJRT_Buffer_Type_PRED &&
        !isIntegerLike(result_elem))
      return "@" + funcName + ": '" + op_name.str() +
             "' result dtype must be PRED or an integer type at " +
             locString(&op);
    if (!need_pred && !isFloatLike(result_elem) &&
        !isIntegerLike(result_elem))
      return "@" + funcName + ": '" + op_name.str() +
             "' result dtype must be a numeric type (float or integer) at " +
             locString(&op);
    // Integer Power/Atan2 have no typed kernel: they would route through
    // the double path, where pow() loses precision above 2^53 and the
    // float→int store is out-of-range UB — silent wrong results. Per the
    // StableHLO spec atan2 is float-only anyway. Fail loudly at compile
    // time instead (DESIGN.md C3). JAX never emits these (integer `**`
    // lowers to multiply chains; jnp.atan2 promotes integers to float).
    if ((recognized->kind == HostOp::Power ||
         recognized->kind == HostOp::Atan2) &&
        isIntegerLike(result_elem))
      return "@" + funcName + ": '" + op_name.str() +
             "' on integer tensors is not supported (no typed integer "
             "kernel; the double path would silently lose precision) at " +
             locString(&op);
    for (mlir::Value operand : op.getOperands()) {
      std::vector<int64_t> opDims;
      PJRT_Buffer_Type opT;
      std::string err;
      if (!extractTensor(operand.getType(), opDims, opT, err))
        return "@" + funcName + ": '" + op_name.str() + "' operand: " + err +
               " at " + locString(&op);
      if (opT != result_elem || opDims != result_dims)
        return "@" + funcName + ": '" + op_name.str() +
               "' operand must have the same shape and dtype as the result "
               "(no broadcasting / no implicit dtype promotion in v1) at " +
               locString(&op);
    }
    break;
  }
  case OpShape::TernarySelect: {
    if (op.getNumOperands() != 3)
      return "@" + funcName + ": '" + op_name.str() +
             "' expects 3 operands, got " +
             std::to_string(op.getNumOperands()) + " at " + locString(&op);
    if (recognized->kind == HostOp::Clamp) {
      // stablehlo.clamp(min, x, max): all three operands and the result
      // share the result's dtype. The min/max may be a scalar (broadcast
      // to everywhere) — like select's scalar pred. Numeric dtype only.
      if (!isFloatLike(result_elem) && !isIntegerLike(result_elem))
        return "@" + funcName + ": 'stablehlo.clamp' result dtype must be "
               "numeric at " + locString(&op);
      for (unsigned arg : {0u, 1u, 2u}) {
        std::vector<int64_t> d;
        PJRT_Buffer_Type t;
        std::string e;
        if (!extractTensor(op.getOperand(arg).getType(), d, t, e))
          return "@" + funcName + ": 'stablehlo.clamp' operand " +
                 std::to_string(arg) + ": " + e + " at " + locString(&op);
        if (t != result_elem)
          return "@" + funcName + ": 'stablehlo.clamp' operand " +
                 std::to_string(arg) + " dtype must match the result at " +
                 locString(&op);
        // min and max may be scalar broadcasts (arg 0 and 2). x (arg 1)
        // must match the result shape.
        bool allow_scalar = (arg == 0 || arg == 2);
        if (d != result_dims && !(allow_scalar && d.empty()))
          return "@" + funcName + ": 'stablehlo.clamp' operand " +
                 std::to_string(arg) +
                 (allow_scalar ? " must match the result shape or be scalar"
                               : " must match the result shape") + " at " +
                 locString(&op);
      }
      break;
    }
    // pred (i1/PRED) — same shape as result. true/false — any matching
    // dtype, same shape.
    std::vector<int64_t> predDims;
    PJRT_Buffer_Type predT;
    std::string err;
    if (!extractTensor(op.getOperand(0).getType(), predDims, predT, err))
      return "@" + funcName + ": 'stablehlo.select' pred: " + err + " at " +
             locString(&op);
    // StableHLO allows pred to either match the result shape (per-element
    // select) or be a scalar (i.e. shape []) — in the scalar case the same
    // branch is selected for every output element.
    if (predT != PJRT_Buffer_Type_PRED ||
        (predDims != result_dims && !predDims.empty()))
      return "@" + funcName + ": 'stablehlo.select' pred must be a PRED "
             "tensor with the same shape as the result, or a PRED scalar at " +
             locString(&op);
    // true/false must match the result dtype + shape (any supported dtype).
    for (unsigned arg : {1u, 2u}) {
      std::vector<int64_t> d;
      PJRT_Buffer_Type t;
      std::string e;
      if (!extractTensor(op.getOperand(arg).getType(), d, t, e))
        return "@" + funcName + ": 'stablehlo.select' operand " +
               std::to_string(arg) + ": " + e + " at " + locString(&op);
      if (t != result_elem || d != result_dims)
        return "@" + funcName + ": 'stablehlo.select' operand " +
               std::to_string(arg) + " must share dtype + shape with the "
               "result at " + locString(&op);
    }
    break;
  }
  case OpShape::BinaryCompare: {
    if (op.getNumOperands() != 2)
      return "@" + funcName + ": 'stablehlo.compare' expects 2 operands, got "
             + std::to_string(op.getNumOperands()) + " at " + locString(&op);
    if (result_elem != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.compare' result must be a PRED "
             "tensor at " + locString(&op);
    // Read comparison_direction as a StringAttr — see HostOp comment.
    auto dirAttr = op.getAttrOfType<mlir::StringAttr>("comparison_direction");
    if (!dirAttr)
      return "@" + funcName + ": 'stablehlo.compare' is missing required "
             "string attribute 'comparison_direction' (S1c expects "
             "comparison_direction = \"EQ|NE|LT|LE|GT|GE\"; bytecode_to_text.py "
             "will eventually translate stablehlo's pretty form to this) at " +
             locString(&op);
    auto kindOpt = compareDirectionToKind(dirAttr.getValue());
    if (!kindOpt)
      return "@" + funcName +
             ": 'stablehlo.compare' unsupported comparison_direction '" +
             dirAttr.getValue().str() + "' at " + locString(&op);
    ins.kind = *kindOpt;
    // Operands must match in shape and share a float dtype (v1).
    std::vector<int64_t> opDims0;
    PJRT_Buffer_Type opT0;
    {
      std::string err;
      if (!extractTensor(op.getOperand(0).getType(), opDims0, opT0, err))
        return "@" + funcName + ": '" + op_name.str() + "' operand: " + err +
               " at " + locString(&op);
    }
    if (!isFloatLike(opT0) && !isIntegerLike(opT0) &&
        opT0 != PJRT_Buffer_Type_PRED)
      return "@" + funcName + ": 'stablehlo.compare' v1 supports "
             "float/integer/PRED operands (got PJRT id " +
             std::to_string(opT0) + ") at " + locString(&op);
    for (mlir::Value operand : op.getOperands()) {
      std::vector<int64_t> opDims;
      PJRT_Buffer_Type opT;
      std::string err;
      if (!extractTensor(operand.getType(), opDims, opT, err))
        return "@" + funcName + ": '" + op_name.str() + "' operand: " + err +
               " at " + locString(&op);
      if (opT != opT0 || opDims != result_dims)
        return "@" + funcName + ": '" + op_name.str() +
               "' operands must share shape + dtype (no broadcasting in "
               "v1) at " + locString(&op);
    }
    break;
  }
  }

  // Record operand SSA indices.
  for (auto [idx, operand] : llvm::enumerate(op.getOperands())) {
    auto it = ssa.find(operand);
    if (it == ssa.end())
      return "@" + funcName + ": '" + op_name.str() +
             "' operand #" + std::to_string(idx) +
             " is not a known SSA value (forward references not "
             "supported) at " + locString(&op);
    ins.operand_ssa.push_back(it->second);
  }
  ins.result_ssa = program.num_ssa++;
  ssa[op.getResult(0)] = ins.result_ssa;
  program.instructions.push_back(std::move(ins));
  return "";
}

// Analyze the parsed module. Returns "" on success, or an error message
// (with location info baked in) ready to be handed to the caller.
std::string analyzeModule(mlir::ModuleOp module, CompileResult &result) {
  // Find the entry function. JAX names it @main by convention; if there's
  // only one func.func we accept that too.
  mlir::func::FuncOp entry;
  module.walk([&](mlir::func::FuncOp f) {
    if (f.getName() == "main" || !entry) entry = f;
  });
  if (!entry) return "no func.func found in module";
  std::string funcName = entry.getName().str();

  llvm::DenseMap<mlir::Value, int> ssa;
  // Block args are SSA values 0..N-1; instruction results pick up from N.
  for (mlir::BlockArgument arg : entry.getArguments()) {
    std::vector<int64_t> dims;
    PJRT_Buffer_Type pt;
    std::string err;
    if (!extractTensor(arg.getType(), dims, pt, err))
      return "@" + funcName + ": arg " +
             std::to_string(arg.getArgNumber()) + ": " + err;
    result.input_dims.push_back(std::move(dims));
    result.input_types.push_back(pt);
    ssa[arg] = result.program.num_ssa++;
  }

  if (entry.getBlocks().size() != 1)
    return "@" + funcName + ": expected single block, got " +
           std::to_string(entry.getBlocks().size());
  mlir::Block &body = entry.getBlocks().front();

  // Inline-lower @main, recursing into func.call sites so private helpers
  // (which JAX often emits — main calls @f) get inlined into the host
  // bytecode rather than needing a real call instruction. The SSA map
  // grows with the parent function's indices; for each callee we build a
  // fresh map binding the callee's block args to the caller's operand SSA
  // indices, walk the callee body, and on return write each callee return
  // value's SSA index back into the parent map at the call's result Value.
  for (mlir::Operation &op : body.without_terminator()) {
    if (auto call = mlir::dyn_cast<mlir::func::CallOp>(&op)) {
      if (auto e = inlineFuncCall(call, ssa, funcName, result.program);
          !e.empty()) return e;
      continue;
    }
    std::string err = lowerOp(op, ssa, funcName, result.program);
    if (!err.empty()) return err;
  }

  mlir::Operation *term = body.getTerminator();
  auto ret = mlir::dyn_cast<mlir::func::ReturnOp>(term);
  if (!ret)
    return "@" + funcName + ": expected func.return terminator, got '" +
           term->getName().getStringRef().str() + "' at " + locString(term);

  // Build the output dim/type lists from each returned SSA value, and
  // capture its index into output_ssa.
  for (auto [i, v] : llvm::enumerate(ret.getOperands())) {
    auto it = ssa.find(v);
    if (it == ssa.end())
      return "@" + funcName + ": return operand " + std::to_string(i) +
             " is not a known SSA value at " + locString(term);
    result.program.output_ssa.push_back(it->second);

    std::vector<int64_t> dims;
    PJRT_Buffer_Type pt;
    std::string err;
    if (!extractTensor(v.getType(), dims, pt, err))
      return "@" + funcName + ": return operand " + std::to_string(i) +
             ": " + err;
    result.output_dims.push_back(std::move(dims));
    result.output_types.push_back(pt);
  }
  return "";
}

// Detect MLIR bytecode (the format JAX serializes through PJRT). The magic
// is the 4 bytes "MLïR" (= 'M' 'L' 0xef 'R').
bool looksLikeMlirBytecode(const char *data, size_t n) {
  if (n < 4) return false;
  return data[0] == 'M' && data[1] == 'L' &&
         (unsigned char)data[2] == 0xef && data[3] == 'R';
}

// Shell out to the JAX-side bytecode_to_text.py helper. Pipes the bytecode
// to its stdin and reads MLIR text from stdout. Returns the text on success
// or an empty string on failure (with `err` populated).
// The repository root, from this plugin library's own path, or "" if
// unknown. Delegates to the shared marker-based ascent in Simulator.cpp
// (walks up until lib/PJRT/Simulator.h is found) so the dylib and the
// sim-compile tool resolve the same way.
std::string pluginRepoRoot() {
  return cerebrasstablehlo::simulator::repoRootFromBinary();
}

// Helper locations: the env vars the JAX entry point sets, else the repo's
// own `.venv` Python and in-tree script (for frontends that load the plugin
// directly, e.g. Tlaloc).
std::string helperPython() {
  if (const char *e = std::getenv("CEREBRASSTABLEHLO_PYTHON")) return e;
  std::string root = pluginRepoRoot();
  std::string py = root + "/.venv/bin/python";
  return (!root.empty() && ::access(py.c_str(), X_OK) == 0) ? py : "";
}

std::string helperScript() {
  if (const char *e = std::getenv("CEREBRASSTABLEHLO_BYTECODE_TO_TEXT"))
    return e;
  std::string root = pluginRepoRoot();
  std::string script =
      root + "/python/jax_plugins/cerebrasstablehlo/bytecode_to_text.py";
  return (!root.empty() && ::access(script.c_str(), R_OK) == 0) ? script : "";
}

// MLIR text that uses a dialect's custom (pretty) syntax — `%0 =
// stablehlo.add ...` — rather than the generic form our parser reads.
bool looksLikePrettyStablehlo(llvm::StringRef text) {
  return text.contains("= stablehlo.") || text.contains("= chlo.");
}

std::string runBytecodeToTextUntimed(const char *bytecode, size_t n,
                                     std::string &err);

// The helper is a fresh Python process per program; with
// CEREBRASSTABLEHLO_TIMING_LOG set its wall time is logged (KNOWN_ISSUES §5).
// Under the simulator backend the text is kept in the cslc cache's text/
// directory, keyed by the bytecode and the helper script: a second run of
// a program skips the 0.23 s helper process (KNOWN_ISSUES §5).
std::string bytecodeTextCachePath(const char *bytecode, size_t n) {
  namespace sim = cerebrasstablehlo::simulator;
  if (!sim::backendEnabled()) return "";
  const char *br = std::getenv("CEREBRASSTABLEHLO_BUILD_ROOT");
  std::string buildRoot;
  if (br && *br) {
    buildRoot = br;
  } else {
    // Default: <repo>/build, derived from the plugin's own path (was a
    // hardcoded /Users/pedro path). Unresolvable root → cache off.
    std::string repoRoot = pluginRepoRoot();
    if (repoRoot.empty()) return "";
    buildRoot = repoRoot + "/build";
  }
  std::string root = sim::cacheRoot(buildRoot);
  std::string script = helperScript();
  if (root.empty() || script.empty()) return "";
  std::ifstream sf(script, std::ios::binary);
  std::stringstream ss;
  ss << sf.rdbuf();
  return root + "/text/" +
         sim::contentHash({"cerebrasstablehlo-text-cache-v1",
                           std::string(bytecode, n), ss.str()}) +
         ".mlir";
}

std::string runBytecodeToText(const char *bytecode, size_t n,
                              std::string &err) {
  const double t0 = cerebrasstablehlo::simulator::nowSeconds();
  const std::string cachePath = bytecodeTextCachePath(bytecode, n);
  std::string text;
  bool hit = false;
  if (!cachePath.empty()) {
    std::ifstream cf(cachePath, std::ios::binary);
    if (cf) {
      std::stringstream cs;
      cs << cf.rdbuf();
      text = cs.str();
      hit = !text.empty();
    }
  }
  if (!hit) {
    text = runBytecodeToTextUntimed(bytecode, n, err);
    if (!text.empty() && !cachePath.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(
          std::filesystem::path(cachePath).parent_path(), ec);
      std::string tmp = cachePath + ".tmp_" + std::to_string(::getpid());
      {
        std::ofstream of(tmp, std::ios::binary);
        of << text;
      }
      std::filesystem::rename(tmp, cachePath, ec);
    }
  }
  if (cerebrasstablehlo::simulator::timingEnabled()) {
    char buf[160];
    std::snprintf(buf, sizeof buf,
                  "{\"ev\":\"convert\",\"t\":%.3f,\"bytes\":%zu,"
                  "\"cache\":\"%s\",\"total_s\":%.3f}",
                  t0, n, hit ? "hit" : "miss",
                  cerebrasstablehlo::simulator::nowSeconds() - t0);
    cerebrasstablehlo::simulator::timingAppend(buf);
  }
  return text;
}

std::string runBytecodeToTextUntimed(const char *bytecode, size_t n,
                                     std::string &err) {
  std::string pyPath = helperPython();
  std::string scriptPath = helperScript();
  const char *py = pyPath.empty() ? nullptr : pyPath.c_str();
  const char *script = scriptPath.empty() ? nullptr : scriptPath.c_str();
  if (!py || !script) {
    err = "VHLO bytecode received but CEREBRASSTABLEHLO_PYTHON / "
          "CEREBRASSTABLEHLO_BYTECODE_TO_TEXT env vars are not set "
          "(the JAX entry point sets these — was the plugin loaded "
          "through jax_plugins.cerebrasstablehlo?)";
    return "";
  }
  int in_pipe[2];   // parent writes bytecode, child reads
  int out_pipe[2];  // child writes mlir text, parent reads
  if (pipe(in_pipe) < 0 || pipe(out_pipe) < 0) {
    err = "pipe() failed";
    return "";
  }
  pid_t pid = fork();
  if (pid < 0) {
    err = "fork() failed";
    return "";
  }
  if (pid == 0) {
    // Child: wire stdin/stdout to the pipes and exec the helper.
    dup2(in_pipe[0], STDIN_FILENO);
    dup2(out_pipe[1], STDOUT_FILENO);
    ::close(in_pipe[0]); ::close(in_pipe[1]);
    ::close(out_pipe[0]); ::close(out_pipe[1]);
    execl(py, py, script, (char *)nullptr);
    _exit(127);  // exec failed
  }
  // Parent: close ends we don't use, write bytecode, read text.
  ::close(in_pipe[0]);
  ::close(out_pipe[1]);
  size_t written = 0;
  while (written < n) {
    ssize_t w = ::write(in_pipe[1], bytecode + written, n - written);
    if (w < 0) { ::close(in_pipe[1]); ::close(out_pipe[0]);
                 err = "write to bytecode_to_text stdin failed"; return ""; }
    written += (size_t)w;
  }
  ::close(in_pipe[1]);
  std::string text;
  char buf[4096];
  ssize_t r;
  while ((r = ::read(out_pipe[0], buf, sizeof(buf))) > 0)
    text.append(buf, (size_t)r);
  ::close(out_pipe[0]);
  int status = 0;
  // Check waitpid itself: on failure `status` would stay 0, which reads as
  // a clean exit(0) — a false success with partial text.
  if (::waitpid(pid, &status, 0) < 0) {
    err = "waitpid() failed for bytecode_to_text.py";
    return "";
  }
  if (WIFSIGNALED(status)) {
    err = "bytecode_to_text.py killed by signal " +
          std::to_string(WTERMSIG(status));
    return "";
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    err = "bytecode_to_text.py exited with status " +
          std::to_string(WEXITSTATUS(status));
    return "";
  }
  return text;
}

// Read a proto varint at *i, advancing past it. Returns false on truncation.
bool protoReadVarint(llvm::StringRef b, size_t *i, uint64_t *out) {
  uint64_t v = 0;
  int shift = 0;
  while (*i < b.size() && shift < 64) {
    uint8_t byte = static_cast<uint8_t>(b[*i]);
    ++*i;
    v |= static_cast<uint64_t>(byte & 0x7f) << shift;
    if (!(byte & 0x80)) {
      *out = v;
      return true;
    }
    shift += 7;
  }
  return false;
}

// Extract num_replicas/num_partitions from the serialized CompileOptionsProto
// a PJRT client sends. No protobuf dependency in v1, so this is a minimal
// wire-format scanner. Layout verified empirically against jaxlib 0.10's
// CompileOptions.SerializeAsString(): the ExecutableBuildOptions message
// sits in top-level field 3 (wire type 2), with num_replicas at inner field
// 4 and num_partitions at inner field 5, both varints. Unknown fields are
// skipped per wire type; malformed input fails LOUD — a false rejection is
// better than a silently ignored multi-replica request. RE-VERIFY the field
// numbers when the tested jaxlib range in pyproject.toml changes.
std::string scanCompileOptions(llvm::StringRef b, int *num_replicas,
                               int *num_partitions) {
  *num_replicas = 1;
  *num_partitions = 1;
  size_t i = 0;
  while (i < b.size()) {
    uint64_t key;
    if (!protoReadVarint(b, &i, &key))
      return "truncated field key";
    uint64_t field = key >> 3, wire = key & 7;
    if (wire == 0) {
      uint64_t v;
      if (!protoReadVarint(b, &i, &v)) return "truncated varint";
    } else if (wire == 1) {
      if (i + 8 > b.size()) return "truncated fixed64";
      i += 8;
    } else if (wire == 5) {
      if (i + 4 > b.size()) return "truncated fixed32";
      i += 4;
    } else if (wire == 2) {
      uint64_t len;
      if (!protoReadVarint(b, &i, &len)) return "truncated length";
      if (len > b.size() - i) return "truncated length-delimited field";
      if (field == 3) {
        // Embedded ExecutableBuildOptions message: scan its varint fields.
        llvm::StringRef sub = b.substr(i, static_cast<size_t>(len));
        size_t j = 0;
        while (j < sub.size()) {
          uint64_t skey;
          if (!protoReadVarint(sub, &j, &skey))
            return "truncated inner field key";
          uint64_t sfield = skey >> 3, swire = skey & 7;
          if (swire == 0) {
            uint64_t v;
            if (!protoReadVarint(sub, &j, &v))
              return "truncated inner varint";
            if (sfield == 4) *num_replicas = static_cast<int>(v);
            else if (sfield == 5) *num_partitions = static_cast<int>(v);
          } else if (swire == 1) {
            if (j + 8 > sub.size()) return "truncated inner fixed64";
            j += 8;
          } else if (swire == 5) {
            if (j + 4 > sub.size()) return "truncated inner fixed32";
            j += 4;
          } else if (swire == 2) {
            uint64_t slen;
            if (!protoReadVarint(sub, &j, &slen))
              return "truncated inner length";
            if (slen > sub.size() - j) return "truncated inner field";
            j += static_cast<size_t>(slen);
          } else {
            return "unsupported inner wire type";
          }
        }
      }
      i += static_cast<size_t>(len);
    } else {
      return "unsupported wire type";
    }
  }
  return "";
}

// FNV-1a 64 over the program source plus the replica/partition counts — a
// stable, dependency-free executable fingerprint for PJRT compile caches.
std::string fingerprintForSource(llvm::StringRef source, int num_replicas,
                                 int num_partitions) {
  uint64_t h = 14695981039346656037ULL;
  auto mix = [&h](uint8_t byte) {
    h ^= byte;
    h *= 1099511628211ULL;
  };
  for (char c : source) mix(static_cast<uint8_t>(c));
  for (int v : {num_replicas, num_partitions})
    for (int i = 0; i < 4; ++i)
      mix(static_cast<uint8_t>(static_cast<unsigned>(v) >> (8 * i)));
  char buf[32];
  std::snprintf(buf, sizeof(buf), "csm-%016llx",
                static_cast<unsigned long long>(h));
  return buf;
}

PJRT_Error *pjrt_client_compile(PJRT_Client_Compile_Args *args) {
  TRACE("Client_Compile");
  CHECK_ARGS(args);
  if (!args->program || !args->program->code || args->program->code_size == 0)
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                     "Compile: empty program");

  // Read the serialized CompileOptionsProto for num_replicas/num_partitions.
  // v1 is single-device (DESIGN.md C6), so anything but 1/1 is a loud
  // UNIMPLEMENTED rather than a silently wrong executable.
  int num_replicas = 1, num_partitions = 1;
  if (args->compile_options && args->compile_options_size > 0) {
    llvm::StringRef opts(args->compile_options, args->compile_options_size);
    if (std::string err = scanCompileOptions(opts, &num_replicas,
                                             &num_partitions);
        !err.empty())
      return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                       "Compile: malformed compile options: " + err);
    if (num_replicas != 1 || num_partitions != 1)
      return makeError(
          PJRT_Error_Code_UNIMPLEMENTED,
          "Compile: num_replicas=" + std::to_string(num_replicas) +
              " num_partitions=" + std::to_string(num_partitions) +
              " requested, but v1 supports exactly 1 replica / 1 partition "
              "(single device, DESIGN.md C6)");
  }

  llvm::StringRef format(args->program->format, args->program->format_size);
  if (format != "mlir")
    return makeError(PJRT_Error_Code_UNIMPLEMENTED,
                     "Compile: only program format 'mlir' is supported in "
                     "v1 (got '" + format.str() + "'); for VHLO bytecode "
                     "from JAX, route through python/jax_plugins/"
                     "cerebrasstablehlo/bytecode_to_text.py first.");

  // Source: either MLIR text (our hand-written tests) or VHLO bytecode (what
  // JAX serializes). Detect bytecode via the MLIR magic and shell out to
  // the Python helper that calls jaxlib's deserialize_portable_artifact.
  std::string source_owned;
  llvm::StringRef source(args->program->code, args->program->code_size);
  if (looksLikeMlirBytecode(args->program->code, args->program->code_size)) {
    std::string err;
    source_owned = runBytecodeToText(args->program->code,
                                     args->program->code_size, err);
    if (source_owned.empty())
      return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                       "Compile: VHLO bytecode → MLIR text conversion "
                       "failed: " + err);
    source = source_owned;
  } else if (looksLikePrettyStablehlo(source)) {
    // Pretty-printed StableHLO (a frontend emitting text directly): the
    // helper parses it with the real dialects and prints the generic form.
    std::string err;
    source_owned = runBytecodeToText(args->program->code,
                                     args->program->code_size, err);
    if (source_owned.empty())
      return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                       "Compile: pretty-printed StableHLO → generic MLIR "
                       "conversion failed: " + err);
    source = source_owned;
  }

  // Simulator backend short-circuit. When CEREBRASSTABLEHLO_BACKEND=
  // simulator is set, send the MLIR through the Fabric → cslc chain
  // (sibling Simulator.cpp). Compile succeeds iff that chain produces a
  // loadable artifact; anything our --stablehlo-to-fabric pass can't
  // recognize is a typed loud-fail (DESIGN.md C3).
  if (cerebrasstablehlo::simulator::backendEnabled()) {
    std::string buildRoot;
    if (const char *e = std::getenv("CEREBRASSTABLEHLO_BUILD_ROOT")) {
      buildRoot = e;
    } else {
      // Default: <repo>/build, derived from the plugin's own path (was a
      // hardcoded /Users/pedro path).
      std::string repoRoot = pluginRepoRoot();
      if (repoRoot.empty())
        return makeError(
            PJRT_Error_Code_FAILED_PRECONDITION,
            "Compile: cannot determine the repository root from the plugin "
            "path — set CEREBRASSTABLEHLO_BUILD_ROOT");
      buildRoot = repoRoot + "/build";
    }
    auto loaded = std::make_unique<LoadedExecutableImpl>();
    loaded->simulator_backend = true;
    std::string err = cerebrasstablehlo::simulator::compile(
        std::string(source), buildRoot, loaded->sim_artifact);
    if (!err.empty())
      return makeError(PJRT_Error_Code_UNIMPLEMENTED, err);
    // Surface input/output shapes via the regular ExecutableImpl so the
    // rest of the PJRT vtable (NumOutputs, etc.) sees them. Dedup by
    // name and order by the trailing integer of the `in<N>` name —
    // this is the JAX-arg index, which is the order JAX hands us
    // input buffers. The manifest may list `in<N>` entries in operand
    // order rather than name order (e.g. `@linear(X, W, bias)` puts
    // `in2, in1, in0` even though JAX feeds bias first), so manifest
    // iteration order would produce shapes JAX disagrees with.
    //
    // Tier 2: captured-constant indices (numJaxInputs..) are NOT
    // advertised to JAX; their bytes come from the artifact dir.
    loaded->executable = std::make_unique<ExecutableImpl>();
    std::map<int, std::vector<int64_t>> shapeByIdx;
    std::set<int> capturedIdx(loaded->sim_artifact.capturedConstIdxs.begin(),
                              loaded->sim_artifact.capturedConstIdxs.end());
    for (const auto &b : loaded->sim_artifact.inputs) {
      if (b.name.rfind("in", 0) != 0) continue;
      try {
        int idx = std::stoi(b.name.substr(2));
        if (capturedIdx.count(idx)) continue;  // hidden from JAX
        shapeByIdx.emplace(idx, b.shape);
      } catch (...) { /* skip non-conforming names */ }
    }
    // PJRT type for a jax_meta.json host dtype string, or -1 when
    // unrecognized. An unknown dtype must fail loudly: defaulting to F32
    // would silently reinterpret the buffer's bytes as floats. The cases
    // mirror hostDtype() in GenericLowering.cpp, which writes jax_meta.json
    // ("f32" was historically handled by the fallthrough default — it must
    // be explicit now that the default is -1).
    auto simType = [](const std::string &d) -> int {
      return d == "f32"      ? PJRT_Buffer_Type_F32
             : d == "i32"    ? PJRT_Buffer_Type_S32
             : d == "pred"   ? PJRT_Buffer_Type_PRED
             : d == "f64"    ? PJRT_Buffer_Type_F64
             : d == "bf16"   ? PJRT_Buffer_Type_BF16
             : d == "f8e4m3fn" ? PJRT_Buffer_Type_F8E4M3FN
             : d == "i8"     ? PJRT_Buffer_Type_S8
             : d == "u8"     ? PJRT_Buffer_Type_U8
             : d == "f16"    ? PJRT_Buffer_Type_F16
             : d == "f8e5m2" ? PJRT_Buffer_Type_F8E5M2
             : d == "f4e2m1fn" ? PJRT_Buffer_Type_F4E2M1FN
             : d == "i16"    ? PJRT_Buffer_Type_S16
             : d == "u16"    ? PJRT_Buffer_Type_U16
             : d == "u32"    ? PJRT_Buffer_Type_U32
             : d == "i64"    ? PJRT_Buffer_Type_S64
             : d == "u64"    ? PJRT_Buffer_Type_U64
                             : -1;
    };
    const auto &art = loaded->sim_artifact;
    if (!art.jaxInputs.empty() || !art.jaxOutputs.empty()) {
      // Generic-lowered artifact: jax_meta.json carries the host-visible
      // dtype and shape of every argument and result.
      for (const auto &b : art.jaxInputs) {
        int t = simType(b.hostDtype);
        if (t < 0)
          return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                           "Compile: unknown host dtype '" + b.hostDtype +
                               "' in jax_meta.json for input " + b.name);
        loaded->executable->input_dims.push_back(b.shape);
        loaded->executable->input_types.push_back((PJRT_Buffer_Type)t);
      }
      for (const auto &b : art.jaxOutputs) {
        int t = simType(b.hostDtype);
        if (t < 0)
          return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                           "Compile: unknown host dtype '" + b.hostDtype +
                               "' in jax_meta.json for output " + b.name);
        loaded->executable->output_dims.push_back(b.shape);
        loaded->executable->output_types.push_back((PJRT_Buffer_Type)t);
      }
    } else {
      // Legacy artifacts (no jax_inputs in jax_meta.json): the manifest
      // carries each buffer's host-visible dtype ("f32", "i32", ...). Use
      // it when recognized — the historical hardcoded F32 misdeclared i32
      // index tensors (inputs) and i32 results (outputs), which made
      // execute-time input validation reject legitimate buffers and
      // returned i32 buffers to JAX as f32. Unrecognized strings keep the
      // historical F32 fallback (staging reads the manifest dtype
      // directly, so only the PJRT-facing declaration is affected).
      std::map<int, int> typeByIdx;
      for (const auto &b : art.inputs) {
        if (b.name.rfind("in", 0) != 0) continue;
        try {
          int idx = std::stoi(b.name.substr(2));
          if (capturedIdx.count(idx)) continue;
          int t = simType(b.hostDtype);
          if (t >= 0) typeByIdx.emplace(idx, t);
        } catch (...) { /* skip non-conforming names */ }
      }
      for (auto &kv : shapeByIdx) {
        loaded->executable->input_dims.push_back(kv.second);
        auto it = typeByIdx.find(kv.first);
        loaded->executable->input_types.push_back(
            it != typeByIdx.end() ? (PJRT_Buffer_Type)it->second
                                  : PJRT_Buffer_Type_F32);
      }
      for (const auto &b : art.outputs) {
        loaded->executable->output_dims.push_back(b.shape);
        int t = simType(b.hostDtype);
        loaded->executable->output_types.push_back(
            t >= 0 ? (PJRT_Buffer_Type)t : PJRT_Buffer_Type_F32);
      }
    }
    loaded->executable->num_outputs = loaded->sim_artifact.outputs.size();
    loaded->executable->fingerprint =
        fingerprintForSource(source, num_replicas, num_partitions);
    loaded->executable->num_replicas = num_replicas;
    loaded->executable->num_partitions = num_partitions;
    auto *client = getImpl<ClientImpl>(args->client->impl);
    loaded->devices = client->device_ptrs;
    args->executable = new PJRT_LoadedExecutable{loaded.release()};
    return nullptr;
  }

  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect>();
  registry.insert<mlir::BuiltinDialect>();
  registry.insert<cerebrasstablehlo::stablehloimport::StablehloImportDialect>();
  mlir::MLIRContext ctx(registry);
  // Allow unregistered dialects too. JAX occasionally emits ops in non-
  // stablehlo dialects (e.g. `chlo.erf_inv` from jax.random.normal). We
  // can't execute them, but accepting them at parse time means we surface
  // a clean "op not implemented" error instead of a parse failure.
  ctx.allowUnregisteredDialects(true);

  // Capture diagnostics so we can surface parse errors back through PJRT.
  std::string diag_buf;
  llvm::raw_string_ostream diag_os(diag_buf);
  mlir::ScopedDiagnosticHandler diag_handler(
      &ctx, [&](mlir::Diagnostic &d) {
        diag_os << d.getLocation() << ": " << d.str() << "\n";
        return mlir::success();
      });

  auto module = mlir::parseSourceString<mlir::ModuleOp>(source, &ctx);
  if (!module)
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                     "Compile: failed to parse MLIR module:\n" + diag_buf);

  CompileResult result;
  std::string err = analyzeModule(*module, result);
  if (!err.empty()) return makeError(PJRT_Error_Code_UNIMPLEMENTED, err);

  auto loaded = std::make_unique<LoadedExecutableImpl>();
  loaded->executable = std::make_unique<ExecutableImpl>();
  loaded->executable->input_dims = std::move(result.input_dims);
  loaded->executable->input_types = std::move(result.input_types);
  loaded->executable->output_dims = std::move(result.output_dims);
  loaded->executable->output_types = std::move(result.output_types);
  loaded->executable->num_outputs = loaded->executable->output_dims.size();
  loaded->executable->program = std::move(result.program);
  loaded->executable->fingerprint =
      fingerprintForSource(source, num_replicas, num_partitions);
  loaded->executable->num_replicas = num_replicas;
  loaded->executable->num_partitions = num_partitions;
  auto *client = getImpl<ClientImpl>(args->client->impl);
  loaded->devices = client->device_ptrs;
  args->executable = new PJRT_LoadedExecutable{loaded.release()};
  return nullptr;
}

PJRT_Error *
pjrt_loaded_executable_destroy(PJRT_LoadedExecutable_Destroy_Args *args) {
  TRACE("LoadedExecutable_Destroy");
  if (!args || !args->executable) return nullptr;
  delete getImpl<LoadedExecutableImpl>(args->executable->impl);
  delete args->executable;
  return nullptr;
}

PJRT_Error *pjrt_loaded_executable_delete(PJRT_LoadedExecutable_Delete_Args *args) {
  CHECK_ARGS(args);
  getImpl<LoadedExecutableImpl>(args->executable->impl)->deleted.store(true);
  return nullptr;
}

PJRT_Error *
pjrt_loaded_executable_is_deleted(PJRT_LoadedExecutable_IsDeleted_Args *args) {
  CHECK_ARGS(args);
  args->is_deleted =
      getImpl<LoadedExecutableImpl>(args->executable->impl)->deleted.load();
  return nullptr;
}

PJRT_Error *pjrt_loaded_executable_get_executable(
    PJRT_LoadedExecutable_GetExecutable_Args *args) {
  TRACE("LoadedExecutable_GetExecutable");
  CHECK_ARGS(args);
  auto *loaded = getImpl<LoadedExecutableImpl>(args->loaded_executable->impl);
  // Hand back a PJRT_Executable that shares ownership of the metadata. The
  // caller will Destroy it independently; we keep a real copy on the loaded
  // executable so multiple GetExecutable calls each yield their own handle.
  auto *exec = new ExecutableImpl(*loaded->executable);
  args->executable = new PJRT_Executable{exec};
  return nullptr;
}

PJRT_Error *pjrt_loaded_executable_addressable_devices(
    PJRT_LoadedExecutable_AddressableDevices_Args *args) {
  TRACE("LoadedExecutable_AddressableDevices");
  CHECK_ARGS(args);
  auto *loaded = getImpl<LoadedExecutableImpl>(args->executable->impl);
  args->addressable_devices = loaded->devices.data();
  args->num_addressable_devices = loaded->devices.size();
  return nullptr;
}

// Serialized DeviceAssignmentProto for the single-device case. JAX requires
// this; UNIMPLEMENTED here triggers a fatal abort in pjrt_c_api_helpers.cc.
// Protobuf encoding for a 1-replica, 1-computation, 1-device assignment:
//   replica_count = 1, computation_count = 1,
//   computation_devices = [{replica_device_ids: [0]}]
static const unsigned char kSingleDeviceAssignmentProto[] = {
    0x08, 0x01,                    // replica_count = 1
    0x10, 0x01,                    // computation_count = 1
    0x1A, 0x02, 0x08, 0x00,        // computation_devices[0] = {device_id: 0}
};

void freeDeviceAssignment(PJRT_DeviceAssignmentSerialized *p) {
  TRACE("(freeDeviceAssignment)");
  std::free(p);
  TRACE("(freeDeviceAssignment done)");
}

PJRT_Error *pjrt_loaded_executable_get_device_assignment(
    PJRT_LoadedExecutable_GetDeviceAssignment_Args *args) {
  TRACE("LoadedExecutable_GetDeviceAssignment");
  CHECK_ARGS(args);
  // Mirror MetalHLO's pattern: malloc a copy of the proto bytes so JAX can
  // free them via the deleter. The serialized_device_assignment opaque
  // pointer is the malloc'd buffer itself; the deleter just frees it.
  size_t n = sizeof(kSingleDeviceAssignmentProto);
  void *buf = std::malloc(n);
  std::memcpy(buf, kSingleDeviceAssignmentProto, n);
  args->serialized_bytes = reinterpret_cast<const char *>(buf);
  args->serialized_bytes_size = n;
  args->serialized_device_assignment =
      reinterpret_cast<PJRT_DeviceAssignmentSerialized *>(buf);
  args->serialized_device_assignment_deleter = &freeDeviceAssignment;
  TRACE("(GetDeviceAssignment returning)");
  return nullptr;
}

PJRT_Error *pjrt_loaded_executable_fingerprint(
    PJRT_LoadedExecutable_Fingerprint_Args *args) {
  TRACE("LoadedExecutable_Fingerprint");
  CHECK_ARGS(args);
  auto *loaded = getImpl<LoadedExecutableImpl>(args->executable->impl);
  if (!loaded->executable)
    return makeError(PJRT_Error_Code_FAILED_PRECONDITION,
                     "LoadedExecutable_Fingerprint on an executable without "
                     "metadata");
  // Per-executable fingerprint derived from the program source at compile
  // time (was a constant shared by every executable — see ExecutableImpl).
  args->executable_fingerprint = loaded->executable->fingerprint.data();
  args->executable_fingerprint_size = loaded->executable->fingerprint.size();
  return nullptr;
}

PJRT_Error *pjrt_executable_destroy(PJRT_Executable_Destroy_Args *args) {
  TRACE("Executable_Destroy");
  if (!args || !args->executable) return nullptr;
  delete getImpl<ExecutableImpl>(args->executable->impl);
  delete args->executable;
  return nullptr;
}

PJRT_Error *pjrt_executable_name(PJRT_Executable_Name_Args *args) {
  CHECK_ARGS(args);
  auto *exec = getImpl<ExecutableImpl>(args->executable->impl);
  args->executable_name = exec->name.c_str();
  args->executable_name_size = exec->name.size();
  return nullptr;
}

PJRT_Error *
pjrt_executable_num_replicas(PJRT_Executable_NumReplicas_Args *args) {
  TRACE("Executable_NumReplicas");
  CHECK_ARGS(args);
  args->num_replicas =
      getImpl<ExecutableImpl>(args->executable->impl)->num_replicas;
  return nullptr;
}

PJRT_Error *
pjrt_executable_num_partitions(PJRT_Executable_NumPartitions_Args *args) {
  TRACE("Executable_NumPartitions");
  CHECK_ARGS(args);
  args->num_partitions =
      getImpl<ExecutableImpl>(args->executable->impl)->num_partitions;
  return nullptr;
}

PJRT_Error *pjrt_executable_num_outputs(PJRT_Executable_NumOutputs_Args *args) {
  TRACE("Executable_NumOutputs");
  CHECK_ARGS(args);
  args->num_outputs = getImpl<ExecutableImpl>(args->executable->impl)
                          ->num_outputs;
  return nullptr;
}

PJRT_Error *pjrt_executable_size_of_generated_code(
    PJRT_Executable_SizeOfGeneratedCodeInBytes_Args *args) {
  CHECK_ARGS(args);
  args->size_in_bytes = 0;
  return nullptr;
}

PJRT_Error *pjrt_executable_fingerprint(PJRT_Executable_Fingerprint_Args *args) {
  CHECK_ARGS(args);
  auto *exe = getImpl<ExecutableImpl>(args->executable->impl);
  args->executable_fingerprint = exe->fingerprint.data();
  args->executable_fingerprint_size = exe->fingerprint.size();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Execute — host-side interpreter over the bytecode populated by Compile.
//
// Buffer storage is a flat std::vector<std::unique_ptr<BufferImpl>> indexed
// by SSA index (matches the Compile-side numbering). Block args populate the
// first N slots; each HostInstruction allocates one new slot for its result.
// Output buffers are fresh deep clones of the storage at output_ssa[i].
//
// For S1c the only ops are stablehlo.add / stablehlo.multiply, both f32
// elementwise. S1d replaces this loop with a Fabric/CSL/SdkRuntime kick-off.
//===----------------------------------------------------------------------===//

void execBinaryF32(const BufferImpl &a, const BufferImpl &b, BufferImpl &out,
                   HostOp kind) {
  size_t n = elementCount(out.dims);
  out.data.assign(n * sizeof(float), 0);
  const float *pa = reinterpret_cast<const float *>(a.data.data());
  const float *pb = reinterpret_cast<const float *>(b.data.data());
  float *po = reinterpret_cast<float *>(out.data.data());
  switch (kind) {
  case HostOp::Add:
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
    break;
  case HostOp::Multiply:
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] * pb[i];
    break;
  case HostOp::Subtract:
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] - pb[i];
    break;
  case HostOp::Divide:
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] / pb[i];
    break;
  case HostOp::Maximum:
    for (size_t i = 0; i < n; ++i) po[i] = xlaMaxF32(pa[i], pb[i]);
    break;
  case HostOp::Minimum:
    for (size_t i = 0; i < n; ++i) po[i] = xlaMinF32(pa[i], pb[i]);
    break;
  case HostOp::Power:
    for (size_t i = 0; i < n; ++i) po[i] = std::pow(pa[i], pb[i]);
    break;
  case HostOp::Atan2:
    for (size_t i = 0; i < n; ++i) po[i] = std::atan2(pa[i], pb[i]);
    break;
  case HostOp::Remainder:
    for (size_t i = 0; i < n; ++i) po[i] = std::fmod(pa[i], pb[i]);
    break;
  default:
    break;  // unreachable; lowerOp + the switch in Execute prevent it
  }
}

// Forward declarations of the dtype-routed read/write helpers (defined
// further below in the convert section). The templates below depend on them.
double readAsDouble(const uint8_t *data, size_t i, PJRT_Buffer_Type t);
void writeFromDouble(uint8_t *data, size_t i, double v, PJRT_Buffer_Type t);

// Apply a binary op element-by-element via the readAsDouble/writeFromDouble
// helpers. Used for F16/F64/BF16 operands; the F32 fast path stays inline.
template <typename Op>
void execBinaryFloatGeneric(const BufferImpl &a, const BufferImpl &b,
                            BufferImpl &out, Op op) {
  size_t n = elementCount(out.dims);
  size_t bytes_per = elementBytes(out.element_type);
  out.data.assign(n * bytes_per, 0);
  for (size_t i = 0; i < n; ++i) {
    double av = readAsDouble(a.data.data(), i, a.element_type);
    double bv = readAsDouble(b.data.data(), i, b.element_type);
    writeFromDouble(out.data.data(), i, op(av, bv), out.element_type);
  }
}

template <typename Op>
void execUnaryFloatGeneric(const BufferImpl &a, BufferImpl &out, Op op) {
  size_t n = elementCount(out.dims);
  size_t bytes_per = elementBytes(out.element_type);
  out.data.assign(n * bytes_per, 0);
  for (size_t i = 0; i < n; ++i) {
    double av = readAsDouble(a.data.data(), i, a.element_type);
    writeFromDouble(out.data.data(), i, op(av), out.element_type);
  }
}

// Dispatcher: pick the right binary lambda for kind, then call the generic.
void execBinaryFloat(const BufferImpl &a, const BufferImpl &b,
                     BufferImpl &out, HostOp kind) {
  switch (kind) {
  case HostOp::Add:
    execBinaryFloatGeneric(a, b, out,
                           [](double x, double y) { return x + y; });
    break;
  case HostOp::Multiply:
    execBinaryFloatGeneric(a, b, out,
                           [](double x, double y) { return x * y; });
    break;
  case HostOp::Subtract:
    execBinaryFloatGeneric(a, b, out,
                           [](double x, double y) { return x - y; });
    break;
  case HostOp::Divide:
    execBinaryFloatGeneric(a, b, out,
                           [](double x, double y) { return x / y; });
    break;
  case HostOp::Maximum:
    execBinaryFloatGeneric(a, b, out, [](double x, double y) {
      return xlaMaxF64(x, y);
    });
    break;
  case HostOp::Minimum:
    execBinaryFloatGeneric(a, b, out, [](double x, double y) {
      return xlaMinF64(x, y);
    });
    break;
  case HostOp::Power:
    execBinaryFloatGeneric(a, b, out, [](double x, double y) {
      return std::pow(x, y);
    });
    break;
  case HostOp::Atan2:
    execBinaryFloatGeneric(a, b, out, [](double x, double y) {
      return std::atan2(x, y);
    });
    break;
  case HostOp::Remainder:
    execBinaryFloatGeneric(a, b, out, [](double x, double y) {
      return std::fmod(x, y);
    });
    break;
  default:
    break;
  }
}

void execUnaryFloat(const BufferImpl &a, BufferImpl &out, HostOp kind) {
  switch (kind) {
  case HostOp::Negate:
    execUnaryFloatGeneric(a, out, [](double x) { return -x; });
    break;
  case HostOp::Abs:
    execUnaryFloatGeneric(a, out, [](double x) { return std::fabs(x); });
    break;
  case HostOp::Exponential:
    execUnaryFloatGeneric(a, out, [](double x) { return std::exp(x); });
    break;
  case HostOp::Log:
    execUnaryFloatGeneric(a, out, [](double x) { return std::log(x); });
    break;
  case HostOp::Tanh:
    execUnaryFloatGeneric(a, out, [](double x) { return std::tanh(x); });
    break;
  case HostOp::Rsqrt:
    execUnaryFloatGeneric(a, out, [](double x) { return 1.0 / std::sqrt(x); });
    break;
  case HostOp::Sqrt:
    execUnaryFloatGeneric(a, out, [](double x) { return std::sqrt(x); });
    break;
  case HostOp::Sign:
    execUnaryFloatGeneric(a, out, [](double x) { return xlaSignF64(x); });
    break;
  case HostOp::Floor:
    execUnaryFloatGeneric(a, out, [](double x) { return std::floor(x); });
    break;
  case HostOp::Ceil:
    execUnaryFloatGeneric(a, out, [](double x) { return std::ceil(x); });
    break;
  case HostOp::Sine:
    execUnaryFloatGeneric(a, out, [](double x) { return std::sin(x); });
    break;
  case HostOp::Cosine:
    execUnaryFloatGeneric(a, out, [](double x) { return std::cos(x); });
    break;
  case HostOp::Logistic:
    execUnaryFloatGeneric(a, out,
                          [](double x) { return 1.0 / (1.0 + std::exp(-x)); });
    break;
  case HostOp::Cosh:
    execUnaryFloatGeneric(a, out, [](double x) { return std::cosh(x); });
    break;
  case HostOp::Sinh:
    execUnaryFloatGeneric(a, out, [](double x) { return std::sinh(x); });
    break;
  case HostOp::Expm1:
    execUnaryFloatGeneric(a, out, [](double x) { return std::expm1(x); });
    break;
  case HostOp::Log1p:
    execUnaryFloatGeneric(a, out, [](double x) { return std::log1p(x); });
    break;
  case HostOp::Erf:
    execUnaryFloatGeneric(a, out, [](double x) { return std::erf(x); });
    break;
  case HostOp::RoundNearestEven:
    execUnaryFloatGeneric(a, out,
                          [](double x) { return roundTiesEvenF64(x); });
    break;
  case HostOp::RoundNearestAfz:
    execUnaryFloatGeneric(a, out, [](double x) { return std::round(x); });
    break;
  default:
    break;
  }
}

void execBinaryPred(const BufferImpl &a, const BufferImpl &b, BufferImpl &out,
                    HostOp kind) {
  size_t n = elementCount(out.dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n * bpe, 0);
  const uint8_t *pa = a.data.data();
  const uint8_t *pb = b.data.data();
  uint8_t *po = out.data.data();
  // Per StableHLO, stablehlo.{and,or,xor} on PRED is logical and on
  // integers is bitwise. Logical: store the per-element {0,1} byte.
  // Bitwise: per-element bitwise op over the raw bytes (the dtype width
  // determines stride; the operation is byte-wise either way because
  // logical AND/OR of bytes commutes with the bit-wise reduction across
  // 1-byte words).
  if (out.element_type == PJRT_Buffer_Type_PRED) {
    switch (kind) {
    case HostOp::And:
      for (size_t i = 0; i < n; ++i) po[i] = (pa[i] && pb[i]) ? 1 : 0;
      break;
    case HostOp::Or:
      for (size_t i = 0; i < n; ++i) po[i] = (pa[i] || pb[i]) ? 1 : 0;
      break;
    case HostOp::Xor:
      for (size_t i = 0; i < n; ++i) po[i] = ((!!pa[i]) ^ (!!pb[i])) ? 1 : 0;
      break;
    default:
      break;  // unreachable
    }
    return;
  }
  // Integer: per-element bitwise op over the whole element width.
  size_t total = n * bpe;
  switch (kind) {
  case HostOp::And:
    for (size_t i = 0; i < total; ++i) po[i] = pa[i] & pb[i];
    break;
  case HostOp::Or:
    for (size_t i = 0; i < total; ++i) po[i] = pa[i] | pb[i];
    break;
  case HostOp::Xor:
    for (size_t i = 0; i < total; ++i) po[i] = pa[i] ^ pb[i];
    break;
  default:
    break;  // unreachable
  }
}

void execNotPred(const BufferImpl &a, BufferImpl &out) {
  size_t n = elementCount(a.dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n * bpe, 0);
  const uint8_t *pa = a.data.data();
  uint8_t *po = out.data.data();
  if (out.element_type == PJRT_Buffer_Type_PRED) {
    for (size_t i = 0; i < n; ++i) po[i] = pa[i] ? 0 : 1;
    return;
  }
  // Bitwise NOT over raw bytes.
  size_t total = n * bpe;
  for (size_t i = 0; i < total; ++i) po[i] = (uint8_t)~pa[i];
}

void execUnaryF32(const BufferImpl &a, BufferImpl &out, HostOp kind) {
  size_t n = elementCount(out.dims);
  out.data.assign(n * sizeof(float), 0);
  const float *pa = reinterpret_cast<const float *>(a.data.data());
  float *po = reinterpret_cast<float *>(out.data.data());
  switch (kind) {
  case HostOp::Negate:
    for (size_t i = 0; i < n; ++i) po[i] = -pa[i];
    break;
  case HostOp::Abs:
    for (size_t i = 0; i < n; ++i) po[i] = std::fabs(pa[i]);
    break;
  case HostOp::Exponential:
    for (size_t i = 0; i < n; ++i) po[i] = std::exp(pa[i]);
    break;
  case HostOp::Log:
    for (size_t i = 0; i < n; ++i) po[i] = std::log(pa[i]);
    break;
  case HostOp::Tanh:
    for (size_t i = 0; i < n; ++i) po[i] = std::tanh(pa[i]);
    break;
  case HostOp::Rsqrt:
    for (size_t i = 0; i < n; ++i) po[i] = 1.0f / std::sqrt(pa[i]);
    break;
  case HostOp::Sqrt:
    for (size_t i = 0; i < n; ++i) po[i] = std::sqrt(pa[i]);
    break;
  case HostOp::Sign:
    for (size_t i = 0; i < n; ++i)
      po[i] = xlaSignF32(pa[i]);
    break;
  case HostOp::Floor:
    for (size_t i = 0; i < n; ++i) po[i] = std::floor(pa[i]);
    break;
  case HostOp::Ceil:
    for (size_t i = 0; i < n; ++i) po[i] = std::ceil(pa[i]);
    break;
  case HostOp::Sine:
    for (size_t i = 0; i < n; ++i) po[i] = std::sin(pa[i]);
    break;
  case HostOp::Cosine:
    for (size_t i = 0; i < n; ++i) po[i] = std::cos(pa[i]);
    break;
  case HostOp::Logistic:
    // sigmoid(x) = 1 / (1 + exp(-x)). Use std::exp; for large negative x the
    // result rounds toward 0, for large positive x toward 1 — same as JAX.
    for (size_t i = 0; i < n; ++i) po[i] = 1.0f / (1.0f + std::exp(-pa[i]));
    break;
  case HostOp::Cosh:
    for (size_t i = 0; i < n; ++i) po[i] = std::cosh(pa[i]);
    break;
  case HostOp::Sinh:
    for (size_t i = 0; i < n; ++i) po[i] = std::sinh(pa[i]);
    break;
  case HostOp::Expm1:
    for (size_t i = 0; i < n; ++i) po[i] = std::expm1(pa[i]);
    break;
  case HostOp::Log1p:
    for (size_t i = 0; i < n; ++i) po[i] = std::log1p(pa[i]);
    break;
  case HostOp::Erf:
    for (size_t i = 0; i < n; ++i) po[i] = std::erf(pa[i]);
    break;
  case HostOp::RoundNearestEven:
    for (size_t i = 0; i < n; ++i) po[i] = roundTiesEvenF32(pa[i]);
    break;
  case HostOp::RoundNearestAfz:
    for (size_t i = 0; i < n; ++i) po[i] = std::round(pa[i]);
    break;
  default:
    break;  // unreachable
  }
}

// PRED is 1 byte (nonzero is true). Byte-copy the selected element from
// `t` or `f` into `out`. Dtype-agnostic.
void execSelectF32(const BufferImpl &pred, const BufferImpl &t,
                   const BufferImpl &f, BufferImpl &out) {
  size_t n = elementCount(out.dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n * bpe, 0);
  const uint8_t *pp = pred.data.data();
  const uint8_t *pt = t.data.data();
  const uint8_t *pf = f.data.data();
  uint8_t *po = out.data.data();
  // Scalar predicate (shape []) — same branch chosen for every element.
  if (pred.dims.empty()) {
    const uint8_t *src = pp[0] ? pt : pf;
    std::memcpy(po, src, n * bpe);
    return;
  }
  for (size_t i = 0; i < n; ++i)
    std::memcpy(po + i * bpe, (pp[i] ? pt : pf) + i * bpe, bpe);
}

// Half-precision helpers. BF16 = top 16 bits of f32 (round-toward-zero on
// narrow). F16 = IEEE 754 binary16 — uses Apple Silicon clang's __fp16 for
// the bit-level conversion.
inline uint16_t f32ToBF16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  // Round-to-nearest-even on the dropped 16 bits. Without this, repeated
  // f32→bf16→f32 cycles drift; this matches JAX/XLA behavior.
  uint32_t rounding_bias = 0x7FFF + ((bits >> 16) & 1);
  bits += rounding_bias;
  return (uint16_t)(bits >> 16);
}
inline float bf16ToF32(uint16_t b) {
  uint32_t bits = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}
inline uint16_t f32ToF16(float f) {
  __fp16 h = (__fp16)f;
  uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}
inline float f16ToF32(uint16_t b) {
  __fp16 h;
  std::memcpy(&h, &b, 2);
  return (float)h;
}

// Read a value as a double from a typed buffer. Covers the dtypes the
// convert op + the type-promotion rules of the parsers expect.
double readAsDouble(const uint8_t *data, size_t i, PJRT_Buffer_Type t) {
  switch (t) {
  case PJRT_Buffer_Type_F32:
    return reinterpret_cast<const float *>(data)[i];
  case PJRT_Buffer_Type_F64:
    return reinterpret_cast<const double *>(data)[i];
  case PJRT_Buffer_Type_F16:
    return f16ToF32(reinterpret_cast<const uint16_t *>(data)[i]);
  case PJRT_Buffer_Type_BF16:
    return bf16ToF32(reinterpret_cast<const uint16_t *>(data)[i]);
  case PJRT_Buffer_Type_S8:
    return (double)reinterpret_cast<const int8_t *>(data)[i];
  case PJRT_Buffer_Type_U8:
    return (double)data[i];
  case PJRT_Buffer_Type_S16:
    return (double)reinterpret_cast<const int16_t *>(data)[i];
  case PJRT_Buffer_Type_U16:
    return (double)reinterpret_cast<const uint16_t *>(data)[i];
  case PJRT_Buffer_Type_S32:
    return (double)reinterpret_cast<const int32_t *>(data)[i];
  case PJRT_Buffer_Type_U32:
    return (double)reinterpret_cast<const uint32_t *>(data)[i];
  case PJRT_Buffer_Type_S64:
    return (double)reinterpret_cast<const int64_t *>(data)[i];
  case PJRT_Buffer_Type_U64:
    return (double)reinterpret_cast<const uint64_t *>(data)[i];
  case PJRT_Buffer_Type_PRED:
    return data[i] ? 1.0 : 0.0;
  default:
    return 0.0;
  }
}

/// XLA float→int conversion semantics (verified empirically against XLA
/// CPU, jax 0.10): truncate toward zero, saturate to the destination
/// range, NaN → 0 (and ±inf saturate like any out-of-range value).
/// A plain C++ float→int cast is UB out of range — UBSan flags it, and
/// x86's cvttsd2si returns the "integer indefinite" value, which does not
/// match XLA — so clamp explicitly. `lo` is the exact double lower bound
/// (inclusive) and `hiPlusOne` the exact double upper bound (exclusive);
/// both are exactly representable as double, and every double in
/// [lo, hiPlusOne) fits the destination type, so the final cast is
/// well-defined.
static int64_t f2s(double v, double lo, double hiPlusOne, int64_t loVal,
                   int64_t hiVal) {
  if (std::isnan(v)) return 0;
  if (v >= hiPlusOne) return hiVal;
  if (v < lo) return loVal;
  return (int64_t)v;
}

static uint64_t f2u(double v, double hiPlusOne, uint64_t hiVal) {
  if (std::isnan(v)) return 0;
  if (v >= hiPlusOne) return hiVal;
  if (v <= 0) return 0;  // negatives truncate to 0 for unsigned (XLA)
  return (uint64_t)v;
}

void writeFromDouble(uint8_t *data, size_t i, double v, PJRT_Buffer_Type t) {
  switch (t) {
  case PJRT_Buffer_Type_F32:
    reinterpret_cast<float *>(data)[i] = (float)v;
    break;
  case PJRT_Buffer_Type_F64:
    reinterpret_cast<double *>(data)[i] = v;
    break;
  case PJRT_Buffer_Type_F16:
    reinterpret_cast<uint16_t *>(data)[i] = f32ToF16((float)v);
    break;
  case PJRT_Buffer_Type_BF16:
    reinterpret_cast<uint16_t *>(data)[i] = f32ToBF16((float)v);
    break;
  case PJRT_Buffer_Type_S8:
    reinterpret_cast<int8_t *>(data)[i] =
        (int8_t)f2s(v, -128.0, 128.0, INT8_MIN, INT8_MAX);
    break;
  case PJRT_Buffer_Type_U8:
    data[i] = (uint8_t)f2u(v, 256.0, UINT8_MAX);
    break;
  case PJRT_Buffer_Type_S16:
    reinterpret_cast<int16_t *>(data)[i] =
        (int16_t)f2s(v, -32768.0, 32768.0, INT16_MIN, INT16_MAX);
    break;
  case PJRT_Buffer_Type_U16:
    reinterpret_cast<uint16_t *>(data)[i] =
        (uint16_t)f2u(v, 65536.0, UINT16_MAX);
    break;
  case PJRT_Buffer_Type_S32:
    reinterpret_cast<int32_t *>(data)[i] = (int32_t)f2s(
        v, -2147483648.0, 2147483648.0, INT32_MIN, INT32_MAX);
    break;
  case PJRT_Buffer_Type_U32:
    reinterpret_cast<uint32_t *>(data)[i] =
        (uint32_t)f2u(v, 4294967296.0, UINT32_MAX);
    break;
  case PJRT_Buffer_Type_S64:
    reinterpret_cast<int64_t *>(data)[i] =
        f2s(v, -9223372036854775808.0, 9223372036854775808.0, INT64_MIN,
            INT64_MAX);
    break;
  case PJRT_Buffer_Type_U64:
    reinterpret_cast<uint64_t *>(data)[i] =
        f2u(v, 18446744073709551616.0, UINT64_MAX);
    break;
  case PJRT_Buffer_Type_PRED:
    data[i] = v != 0.0 ? 1 : 0;
    break;
  default:
    break;
  }
}

void execConvert(const BufferImpl &src, BufferImpl &dst) {
  size_t n = elementCount(dst.dims);
  size_t bytes_per = elementBytes(dst.element_type);
  dst.data.assign(n * bytes_per, 0);
  // i64/u64 -> f32 must round ONCE from the integer, like XLA's SIToFP.
  // Routing through double first (readAsDouble) double-rounds: e.g.
  // 2^54 + 2^30 + 1 is 2^54 + 2^31 rounded directly but 2^54 via double
  // (proven against XLA:CPU; the old path mismatched on 10 constructed
  // values). Smaller integers are exact in double, and the f16/bf16/f64
  // destinations match XLA through the double path (verified
  // empirically on 5600+ values each), so only this case needs the
  // direct cast.
  if (dst.element_type == PJRT_Buffer_Type_F32 &&
      (src.element_type == PJRT_Buffer_Type_S64 ||
       src.element_type == PJRT_Buffer_Type_U64)) {
    float *po = reinterpret_cast<float *>(dst.data.data());
    if (src.element_type == PJRT_Buffer_Type_S64) {
      const int64_t *pi = reinterpret_cast<const int64_t *>(src.data.data());
      for (size_t i = 0; i < n; ++i)
        po[i] = static_cast<float>(pi[i]);
    } else {
      const uint64_t *pi =
          reinterpret_cast<const uint64_t *>(src.data.data());
      for (size_t i = 0; i < n; ++i)
        po[i] = static_cast<float>(pi[i]);
    }
    return;
  }
  for (size_t i = 0; i < n; ++i) {
    double v = readAsDouble(src.data.data(), i, src.element_type);
    writeFromDouble(dst.data.data(), i, v, dst.element_type);
  }
}

//===----------------------------------------------------------------------===//
// Native typed integer kernels.
//
// Integer arithmetic must not route through double (execBinaryFloat and
// friends): wrapping add/mul on ui32/ui64 — the threefry2x32 RNG is the
// prominent user — loses all precision above 2^53, signed overflow routed
// through double is UB, and ui64 values lose their low bits on the way
// back. These kernels operate on the raw element type instead.
//
// Semantics mirror XLA CPU (verified empirically against jax 0.10) and the
// CSL prelude helpers in GenericLowering.cpp (sh_divi/sh_remi):
//   - add/sub/mul/negate: two's-complement wrapping
//   - divide: truncating toward zero; divisor 0 → all-ones (-1 bit pattern,
//     for signed and unsigned alike); INT_MIN / -1 → INT_MIN (wrapping)
//   - remainder: sign follows the dividend; divisor 0 → dividend;
//     INT_MIN % -1 → 0
//   - maximum/minimum/compare: native typed comparison (full ui64 range)
//   - convert int↔int (and PRED↔int): modular narrowing, sign/zero
//     extension on widening per the source signedness
// Integer power and atan2 deliberately stay on the double path: atan2 on
// integers is not valid StableHLO, and integer power through double is
// exact for |result| < 2^53 (JAX also rejects negative integer exponents
// at trace time).
//===----------------------------------------------------------------------===//

// Bit-preserving unsigned→signed store. C++17 leaves out-of-range unsigned
// → signed conversion implementation-defined; memcpy makes the two's-
// complement bit pattern explicit and portable.
template <typename T>
T intFromBits(typename std::make_unsigned<T>::type v) {
  T r;
  static_assert(sizeof(r) == sizeof(v), "width mismatch");
  std::memcpy(&r, &v, sizeof(r));
  return r;
}

template <typename T>
void execBinaryIntTyped(const BufferImpl &a, const BufferImpl &b,
                        BufferImpl &out, HostOp kind) {
  size_t n = elementCount(out.dims);
  out.data.assign(n * sizeof(T), 0);
  const T *pa = reinterpret_cast<const T *>(a.data.data());
  const T *pb = reinterpret_cast<const T *>(b.data.data());
  T *po = reinterpret_cast<T *>(out.data.data());
  using U = typename std::make_unsigned<T>::type;
  constexpr bool kSigned = std::is_signed<T>::value;
  for (size_t i = 0; i < n; ++i) {
    T x = pa[i], y = pb[i];
    switch (kind) {
    case HostOp::Add:
      po[i] = intFromBits<T>((U)x + (U)y);
      break;
    case HostOp::Subtract:
      po[i] = intFromBits<T>((U)x - (U)y);
      break;
    case HostOp::Multiply:
      po[i] = intFromBits<T>((U)x * (U)y);
      break;
    case HostOp::Maximum:
      po[i] = x > y ? x : y;
      break;
    case HostOp::Minimum:
      po[i] = x < y ? x : y;
      break;
    case HostOp::Divide:
      if (y == 0) {
        po[i] = intFromBits<T>(~(U)0);  // all-ones, signed or unsigned
      } else if constexpr (kSigned) {
        if (y == (T)-1)
          po[i] = intFromBits<T>((U)0 - (U)x);  // INT_MIN / -1 wraps
        else
          po[i] = x / y;  // truncating; INT_MIN / -1 excluded above
      } else {
        po[i] = x / y;
      }
      break;
    case HostOp::Remainder:
      if (y == 0) {
        po[i] = x;
      } else if constexpr (kSigned) {
        if (y == (T)-1)
          po[i] = 0;  // INT_MIN % -1
        else
          po[i] = x % y;  // sign follows dividend
      } else {
        po[i] = x % y;
      }
      break;
    default:
      // Unreachable: the dispatcher only routes the kinds above here.
      po[i] = 0;
      break;
    }
  }
}

void execBinaryInt(const BufferImpl &a, const BufferImpl &b, BufferImpl &out,
                   HostOp kind) {
  switch (out.element_type) {
  case PJRT_Buffer_Type_S8:  execBinaryIntTyped<int8_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U8:  execBinaryIntTyped<uint8_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_S16: execBinaryIntTyped<int16_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U16: execBinaryIntTyped<uint16_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_S32: execBinaryIntTyped<int32_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U32: execBinaryIntTyped<uint32_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_S64: execBinaryIntTyped<int64_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U64: execBinaryIntTyped<uint64_t>(a, b, out, kind); break;
  default: break;  // unreachable: dispatcher checks isIntegerLike
  }
}

template <typename T>
void execUnaryIntTyped(const BufferImpl &a, BufferImpl &out, HostOp kind) {
  size_t n = elementCount(out.dims);
  out.data.assign(n * sizeof(T), 0);
  const T *pa = reinterpret_cast<const T *>(a.data.data());
  T *po = reinterpret_cast<T *>(out.data.data());
  using U = typename std::make_unsigned<T>::type;
  constexpr bool kSigned = std::is_signed<T>::value;
  for (size_t i = 0; i < n; ++i) {
    T x = pa[i];
    switch (kind) {
    case HostOp::Negate:
      po[i] = intFromBits<T>((U)0 - (U)x);  // wrapping
      break;
    case HostOp::Abs:
      if constexpr (kSigned)
        // abs(INT_MIN) wraps to INT_MIN, matching XLA.
        po[i] = x < 0 ? intFromBits<T>((U)0 - (U)x) : x;
      else
        po[i] = x;
      break;
    case HostOp::Sign:
      if constexpr (kSigned)
        po[i] = (T)((x > 0) - (x < 0));
      else
        po[i] = (T)(x > 0 ? 1 : 0);
      break;
    default:
      po[i] = x;  // unreachable
      break;
    }
  }
}

void execUnaryInt(const BufferImpl &a, BufferImpl &out, HostOp kind) {
  switch (out.element_type) {
  case PJRT_Buffer_Type_S8:  execUnaryIntTyped<int8_t>(a, out, kind); break;
  case PJRT_Buffer_Type_U8:  execUnaryIntTyped<uint8_t>(a, out, kind); break;
  case PJRT_Buffer_Type_S16: execUnaryIntTyped<int16_t>(a, out, kind); break;
  case PJRT_Buffer_Type_U16: execUnaryIntTyped<uint16_t>(a, out, kind); break;
  case PJRT_Buffer_Type_S32: execUnaryIntTyped<int32_t>(a, out, kind); break;
  case PJRT_Buffer_Type_U32: execUnaryIntTyped<uint32_t>(a, out, kind); break;
  case PJRT_Buffer_Type_S64: execUnaryIntTyped<int64_t>(a, out, kind); break;
  case PJRT_Buffer_Type_U64: execUnaryIntTyped<uint64_t>(a, out, kind); break;
  default: break;  // unreachable
  }
}

template <typename T>
void execCompareIntTyped(const BufferImpl &a, const BufferImpl &b,
                         BufferImpl &out, HostOp kind) {
  size_t n = elementCount(out.dims);
  out.data.assign(n, 0);  // PRED = 1 byte
  uint8_t *po = out.data.data();
  const T *pa = reinterpret_cast<const T *>(a.data.data());
  const T *pb = reinterpret_cast<const T *>(b.data.data());
  for (size_t i = 0; i < n; ++i) {
    switch (kind) {
    case HostOp::CompareEq: po[i] = pa[i] == pb[i] ? 1 : 0; break;
    case HostOp::CompareNe: po[i] = pa[i] != pb[i] ? 1 : 0; break;
    case HostOp::CompareLt: po[i] = pa[i] < pb[i] ? 1 : 0; break;
    case HostOp::CompareLe: po[i] = pa[i] <= pb[i] ? 1 : 0; break;
    case HostOp::CompareGt: po[i] = pa[i] > pb[i] ? 1 : 0; break;
    case HostOp::CompareGe: po[i] = pa[i] >= pb[i] ? 1 : 0; break;
    default: break;  // unreachable
    }
  }
}

void execCompareInt(const BufferImpl &a, const BufferImpl &b, BufferImpl &out,
                    HostOp kind) {
  // Operands share one dtype (validator enforces); the result is PRED.
  switch (a.element_type) {
  case PJRT_Buffer_Type_S8:  execCompareIntTyped<int8_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U8:  execCompareIntTyped<uint8_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_S16: execCompareIntTyped<int16_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U16: execCompareIntTyped<uint16_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_S32: execCompareIntTyped<int32_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U32: execCompareIntTyped<uint32_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_S64: execCompareIntTyped<int64_t>(a, b, out, kind); break;
  case PJRT_Buffer_Type_U64: execCompareIntTyped<uint64_t>(a, b, out, kind); break;
  default: break;  // unreachable
  }
}

// Integer↔integer (and PRED↔integer) convert. Reads the source with sign
// extension per its signedness into a uint64, then keeps the low bytes for
// the destination — exactly modular narrowing / extending widening.
// Float↔int converts stay on the double path (execConvert).
uint64_t readIntBits(const uint8_t *data, size_t i, PJRT_Buffer_Type t) {
  switch (t) {
  case PJRT_Buffer_Type_S8:  return (uint64_t)(int64_t)reinterpret_cast<const int8_t *>(data)[i];
  case PJRT_Buffer_Type_U8:  return data[i];
  case PJRT_Buffer_Type_S16: return (uint64_t)(int64_t)reinterpret_cast<const int16_t *>(data)[i];
  case PJRT_Buffer_Type_U16: return reinterpret_cast<const uint16_t *>(data)[i];
  case PJRT_Buffer_Type_S32: return (uint64_t)(int64_t)reinterpret_cast<const int32_t *>(data)[i];
  case PJRT_Buffer_Type_U32: return reinterpret_cast<const uint32_t *>(data)[i];
  case PJRT_Buffer_Type_S64: return (uint64_t)reinterpret_cast<const int64_t *>(data)[i];
  case PJRT_Buffer_Type_U64: return reinterpret_cast<const uint64_t *>(data)[i];
  case PJRT_Buffer_Type_PRED: return data[i] ? 1 : 0;
  default: return 0;  // unreachable: dispatcher checks integer/PRED types
  }
}

void writeIntBits(uint8_t *data, size_t i, uint64_t v, PJRT_Buffer_Type t) {
  // Keeping the low bytes is modular narrowing; the bit pattern is the
  // two's-complement value for signed destinations.
  switch (t) {
  case PJRT_Buffer_Type_S8:
  case PJRT_Buffer_Type_U8:  data[i] = (uint8_t)v; break;
  case PJRT_Buffer_Type_S16:
  case PJRT_Buffer_Type_U16: reinterpret_cast<uint16_t *>(data)[i] = (uint16_t)v; break;
  case PJRT_Buffer_Type_S32:
  case PJRT_Buffer_Type_U32: reinterpret_cast<uint32_t *>(data)[i] = (uint32_t)v; break;
  case PJRT_Buffer_Type_S64:
  case PJRT_Buffer_Type_U64: reinterpret_cast<uint64_t *>(data)[i] = v; break;
  case PJRT_Buffer_Type_PRED: data[i] = v ? 1 : 0; break;
  default: break;  // unreachable
  }
}

void execConvertInt(const BufferImpl &src, BufferImpl &dst) {
  size_t n = elementCount(dst.dims);
  size_t bytes_per = elementBytes(dst.element_type);
  dst.data.assign(n * bytes_per, 0);
  for (size_t i = 0; i < n; ++i) {
    uint64_t v = readIntBits(src.data.data(), i, src.element_type);
    writeIntBits(dst.data.data(), i, v, dst.element_type);
  }
}

// Sort: for each (kept-axis) slice of the input along `axis`, sort the
// elements with std::sort and write to the corresponding slice of the
// output. v1 = single-tensor, f32.
void execSortF32(const BufferImpl &input, BufferImpl &out, int64_t axis,
                 bool ascending) {
  const auto &dims = input.dims;
  out.data = input.data;  // start from a copy; then in-place sort each slice.
  size_t n = elementCount(dims);
  float *p = reinterpret_cast<float *>(out.data.data());
  int64_t R = (int64_t)dims.size();
  // axis stride: product of dims after axis (row-major).
  size_t inner = 1;
  for (int64_t i = axis + 1; i < R; ++i) inner *= dims[i];
  int64_t L = dims[axis];
  // The "block size" for one full (kept-axes) iteration is L * inner.
  size_t block = (size_t)L * inner;
  // Empty tensor (any dim is 0): nothing to sort, the copy above is the
  // result. Guard against division by zero when block == 0.
  if (block == 0 || n == 0)
    return;
  size_t n_blocks = n / block;
  std::vector<float> buf((size_t)L);
  for (size_t b = 0; b < n_blocks; ++b) {
    float *base = p + b * block;
    for (size_t i = 0; i < inner; ++i) {
      // Gather the L values at base + j*inner + i for j in [0, L).
      for (int64_t j = 0; j < L; ++j) buf[j] = base[j * inner + i];
      if (ascending)
        std::sort(buf.begin(), buf.end());
      else
        std::sort(buf.begin(), buf.end(), std::greater<float>());
      for (int64_t j = 0; j < L; ++j) base[j * inner + i] = buf[j];
    }
  }
}

// General N-D convolution (no padding, no dilation, no groups in v1).
// Maps logical (batch, feature, spatial) ↔ physical axes via the
// dimension_numbers fields; supports any input/kernel/output layout.
void execConvolutionF32(const BufferImpl &input, const BufferImpl &kernel,
                        BufferImpl &out,
                        int64_t in_b, int64_t in_f,
                        const std::vector<int64_t> &in_sp,
                        int64_t k_in_f, int64_t k_out_f,
                        const std::vector<int64_t> &k_sp,
                        int64_t out_b, int64_t out_f,
                        const std::vector<int64_t> &out_sp,
                        const std::vector<int64_t> &strides,
                        const std::vector<int64_t> &pad_low) {
  const auto &in_dims = input.dims;
  const auto &kr_dims = kernel.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  out.data.assign(n_out * sizeof(float), 0);
  const float *pi = reinterpret_cast<const float *>(input.data.data());
  const float *pk = reinterpret_cast<const float *>(kernel.data.data());
  float *po = reinterpret_cast<float *>(out.data.data());
  int64_t S = (int64_t)in_sp.size();

  std::vector<int64_t> out_idx(out_dims.size(), 0);
  std::vector<int64_t> in_idx(in_dims.size(), 0);
  std::vector<int64_t> kr_idx(kr_dims.size(), 0);
  std::vector<int64_t> w_idx(S, 0);
  int64_t C_in = in_dims[in_f];

  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    // Pull out batch + spatial output indices.
    int64_t n = out_idx[out_b];
    int64_t c_out = out_idx[out_f];
    std::vector<int64_t> sp_out(S);
    for (int64_t i = 0; i < S; ++i) sp_out[i] = out_idx[out_sp[i]];

    float acc = 0.0f;
    // Walk window + input feature.
    std::fill(w_idx.begin(), w_idx.end(), 0);
    while (true) {
      // Compute the (possibly padded) input spatial index. If any axis
      // falls outside the unpadded range, this window position contributes
      // 0 — skip it entirely (saves the dot-product loop).
      bool inside = true;
      std::vector<int64_t> in_sp_idx(S);
      for (int64_t i = 0; i < S; ++i) {
        int64_t lo = pad_low.empty() ? 0 : pad_low[i];
        int64_t v = sp_out[i] * strides[i] + w_idx[i] - lo;
        if (v < 0 || v >= in_dims[in_sp[i]]) { inside = false; break; }
        in_sp_idx[i] = v;
      }
      if (inside) for (int64_t c_in = 0; c_in < C_in; ++c_in) {
        in_idx[in_b] = n;
        in_idx[in_f] = c_in;
        for (int64_t i = 0; i < S; ++i)
          in_idx[in_sp[i]] = in_sp_idx[i];
        kr_idx[k_in_f] = c_in;
        kr_idx[k_out_f] = c_out;
        for (int64_t i = 0; i < S; ++i)
          kr_idx[k_sp[i]] = w_idx[i];
        size_t flat_in = 0;
        for (size_t j = 0; j < in_dims.size(); ++j)
          flat_in = flat_in * in_dims[j] + in_idx[j];
        size_t flat_kr = 0;
        for (size_t j = 0; j < kr_dims.size(); ++j)
          flat_kr = flat_kr * kr_dims[j] + kr_idx[j];
        acc += pi[flat_in] * pk[flat_kr];
      }
      // Increment w_idx.
      int d = (int)S - 1;
      while (d >= 0) {
        if (++w_idx[d] < kr_dims[k_sp[d]]) break;
        w_idx[d] = 0;
        --d;
      }
      if (d < 0) break;
    }
    po[flat_out] = acc;

    // Increment out_idx.
    for (int d = (int)out_dims.size() - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

// reduce_window: for each output position, accumulate the input values
// within the window centered at (out_idx * stride) using the body's combine
// op, starting from init_value. v1: no padding, no dilation.
void execReduceWindowF32(const BufferImpl &input, const BufferImpl &init,
                         BufferImpl &out,
                         const std::vector<int64_t> &window,
                         const std::vector<int64_t> &strides,
                         const std::vector<int64_t> &pad_low,
                         HostOp kind) {
  const auto &in_dims = input.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  out.data.assign(n_out * sizeof(float), 0);
  const float *pi = reinterpret_cast<const float *>(input.data.data());
  const float init_val =
      reinterpret_cast<const float *>(init.data.data())[0];
  float *po = reinterpret_cast<float *>(out.data.data());
  int64_t R = (int64_t)in_dims.size();
  std::vector<int64_t> out_idx(R, 0);
  std::vector<int64_t> w_idx(R, 0);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    float acc = init_val;
    std::fill(w_idx.begin(), w_idx.end(), 0);
    while (true) {
      // Logical input index in the padded coordinate space, then peel off
      // pad_low to map back into the unpadded input. Positions that fall
      // outside [0, in_dims[j]) contribute the init value, so we skip them.
      bool inside = true;
      size_t flat_in = 0;
      for (int64_t j = 0; j < R; ++j) {
        int64_t in_i = out_idx[j] * strides[j] + w_idx[j] - pad_low[j];
        if (in_i < 0 || in_i >= in_dims[j]) { inside = false; break; }
        flat_in = flat_in * in_dims[j] + in_i;
      }
      if (inside) {
        float v = pi[flat_in];
        switch (kind) {
        case HostOp::ReduceWindowAdd: acc = acc + v; break;
        case HostOp::ReduceWindowMul: acc = acc * v; break;
        case HostOp::ReduceWindowMax: acc = xlaMaxF32(acc, v); break;
        case HostOp::ReduceWindowMin: acc = xlaMinF32(acc, v); break;
        default: break;
        }
      }
      // Increment w_idx.
      int d = (int)R - 1;
      while (d >= 0) {
        if (++w_idx[d] < window[d]) break;
        w_idx[d] = 0;
        --d;
      }
      if (d < 0) break;
    }
    po[flat_out] = acc;
    // Increment out_idx.
    for (int d = (int)R - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

// Integer/PRED reduce_window: same walk as execReduceWindowF32 with the
// uint64-lane accumulation of execReduceInt (wrapping add/mul, typed
// max/min). Padding positions contribute nothing, exactly like the f32
// path skipping out-of-input positions.
void execReduceWindowInt(const BufferImpl &input, const BufferImpl &init,
                         BufferImpl &out,
                         const std::vector<int64_t> &window,
                         const std::vector<int64_t> &strides,
                         const std::vector<int64_t> &pad_low,
                         HostOp kind) {
  const auto &in_dims = input.dims;
  const auto &out_dims = out.dims;
  PJRT_Buffer_Type t = input.element_type;
  bool is_signed = (t == PJRT_Buffer_Type_S8 || t == PJRT_Buffer_Type_S16 ||
                    t == PJRT_Buffer_Type_S32 || t == PJRT_Buffer_Type_S64);
  size_t bpe = elementBytes(t);
  size_t n_out = elementCount(out_dims);
  out.data.assign(n_out * bpe, 0);
  int64_t R = (int64_t)in_dims.size();
  auto laneMax = [&](uint64_t a, uint64_t b) -> uint64_t {
    if (is_signed) return (int64_t)a > (int64_t)b ? a : b;
    return a > b ? a : b;
  };
  auto laneMin = [&](uint64_t a, uint64_t b) -> uint64_t {
    if (is_signed) return (int64_t)a < (int64_t)b ? a : b;
    return a < b ? a : b;
  };
  uint64_t init_val = readIntBits(init.data.data(), 0, t);
  std::vector<int64_t> out_idx(R, 0);
  std::vector<int64_t> w_idx(R, 0);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    uint64_t acc = init_val;
    std::fill(w_idx.begin(), w_idx.end(), 0);
    while (true) {
      bool inside = true;
      size_t flat_in = 0;
      for (int64_t j = 0; j < R; ++j) {
        int64_t in_i = out_idx[j] * strides[j] + w_idx[j] - pad_low[j];
        if (in_i < 0 || in_i >= in_dims[j]) { inside = false; break; }
        flat_in = flat_in * in_dims[j] + in_i;
      }
      if (inside) {
        uint64_t v = readIntBits(input.data.data(), flat_in, t);
        switch (kind) {
        case HostOp::ReduceWindowAdd: acc = acc + v; break;
        case HostOp::ReduceWindowMul: acc = acc * v; break;
        case HostOp::ReduceWindowMax: acc = laneMax(acc, v); break;
        case HostOp::ReduceWindowMin: acc = laneMin(acc, v); break;
        default: break;
        }
      }
      int d = (int)R - 1;
      while (d >= 0) {
        if (++w_idx[d] < window[d]) break;
        w_idx[d] = 0;
        --d;
      }
      if (d < 0) break;
    }
    writeIntBits(out.data.data(), flat_out, acc, t);
    for (int d = (int)R - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

// Scatter: copy input → output, then for each scatter "batch" position, read
// the index vector, write each element of the corresponding update window
// into the operand position. v1 covers replacement (op = take update) and
// accumulate (op = add).
void execScatterF32(const BufferImpl &input, const BufferImpl &scatter_indices,
                    const BufferImpl &updates, BufferImpl &out,
                    const std::vector<int64_t> &update_window_dims,
                    const std::vector<int64_t> &inserted_window_dims,
                    const std::vector<int64_t> &scatter_dims_to_operand_dims,
                    int64_t index_vector_dim,
                    const std::vector<int64_t> &input_batching_dims,
                    const std::vector<int64_t> &scatter_indices_batching_dims,
                    bool accumulate) {
  // Despite the name this executor is dtype-aware: overwrites are byte-wise
  // and accumulates dispatch on the element type (float add, wrapping
  // integer add, double-routed for the remaining floats).
  out.data = input.data;
  const auto &op_dims = input.dims;
  const auto &si_dims = scatter_indices.dims;
  const auto &up_dims = updates.dims;
  int64_t Rop = (int64_t)op_dims.size();
  int64_t Rsi = (int64_t)si_dims.size();
  int64_t Rup = (int64_t)up_dims.size();
  int64_t ivl = (index_vector_dim == Rsi) ? 1 : si_dims[index_vector_dim];

  std::vector<bool> isUpdateWin(Rup, false);
  for (int64_t d : update_window_dims) isUpdateWin[d] = true;
  std::vector<bool> isInsertedWin(Rop, false);
  for (int64_t d : inserted_window_dims) isInsertedWin[d] = true;
  std::vector<bool> isScattered(Rop, false);
  for (int64_t d : scatter_dims_to_operand_dims) isScattered[d] = true;

  auto readIndex = [&](size_t flat_si) -> int64_t {
    if (scatter_indices.element_type == PJRT_Buffer_Type_S32)
      return reinterpret_cast<const int32_t *>(scatter_indices.data.data())[flat_si];
    return reinterpret_cast<const int64_t *>(scatter_indices.data.data())[flat_si];
  };

  // Iterate every update position (the full updates tensor).
  std::vector<int64_t> up_idx(Rup, 0);
  size_t n_up = elementCount(up_dims);
  std::vector<int64_t> si_idx(Rsi, 0);
  std::vector<int64_t> idx_vec(ivl, 0);
  std::vector<int64_t> op_idx(Rop, 0);

  for (size_t flat_up = 0; flat_up < n_up; ++flat_up) {
    // Decompose up_idx into batch dims (not in update_window_dims) and
    // window dims (in update_window_dims). The batch positions tell us the
    // scatter_indices position; the window positions tell us where in the
    // window to write.
    {
      size_t b_i = 0;
      for (int64_t i = 0; i < Rsi; ++i) {
        if (i == index_vector_dim) continue;
        // Find the b_i-th update dim that is NOT a window dim.
        while (b_i < (size_t)Rup && isUpdateWin[b_i]) ++b_i;
        si_idx[i] = (b_i < (size_t)Rup) ? up_idx[b_i] : 0;
        ++b_i;
      }
    }
    // Read the index vector (scalar or fully).
    if (index_vector_dim == Rsi) {
      size_t flat_si = 0;
      for (int64_t j = 0; j < Rsi; ++j)
        flat_si = flat_si * si_dims[j] + si_idx[j];
      idx_vec[0] = readIndex(flat_si);
    } else {
      for (int64_t k = 0; k < ivl; ++k) {
        si_idx[index_vector_dim] = k;
        size_t flat_si = 0;
        for (int64_t j = 0; j < Rsi; ++j)
          flat_si = flat_si * si_dims[j] + si_idx[j];
        idx_vec[k] = readIndex(flat_si);
      }
    }
    // Build op_idx: scattered dims come from idx_vec (clamped), inserted
    // dims get 0 (their up_dim was 1 in the window), batching dims come
    // from the matched scatter_indices batching position, and other dims
    // come from the corresponding update window dim.
    std::vector<bool> isOpBatch(Rop, false);
    for (size_t k = 0; k < input_batching_dims.size(); ++k) {
      int64_t d_op = input_batching_dims[k];
      int64_t d_si = scatter_indices_batching_dims[k];
      op_idx[d_op] = si_idx[d_si];
      isOpBatch[d_op] = true;
    }
    // Window size along each operand dim: the paired update window dim's
    // size, or 1 for dims that are not window dims (mirrors the generic
    // lowering's winSize). An update window that does not fit inside the
    // operand is skipped whole (XLA's choice; DESIGN.md "Indexing") —
    // never clamped into the operand edge, which would write the wrong
    // element.
    std::vector<int64_t> winSize(Rop, 1);
    {
      size_t w_i = 0;
      for (int64_t i = 0; i < Rop; ++i) {
        if (isScattered[i] || isInsertedWin[i] || isOpBatch[i]) continue;
        if (w_i < update_window_dims.size())
          winSize[i] = up_dims[update_window_dims[w_i]];
        ++w_i;
      }
    }
    bool windowFits = true;
    for (size_t k = 0; k < scatter_dims_to_operand_dims.size() &&
                        k < (size_t)ivl; ++k) {
      int64_t d = scatter_dims_to_operand_dims[k];
      int64_t v = idx_vec[k];
      if (v < 0 || v > op_dims[d] - winSize[d]) windowFits = false;
      op_idx[d] = v;
    }
    {
      size_t w_i = 0;
      for (int64_t i = 0; i < Rop; ++i) {
        if (isScattered[i] || isInsertedWin[i] || isOpBatch[i]) {
          if (isInsertedWin[i] && !isScattered[i] && !isOpBatch[i])
            op_idx[i] = 0;
          continue;
        }
        // Non-scattered, non-inserted, non-batching operand dim — comes
        // from a window dim of updates (the w_i-th update_window_dim).
        if (w_i >= update_window_dims.size()) {
          op_idx[i] = 0;
        } else {
          op_idx[i] = up_idx[update_window_dims[w_i]];
        }
        ++w_i;
      }
    }
    size_t flat_op = 0;
    for (int64_t j = 0; j < Rop; ++j)
      flat_op = flat_op * op_dims[j] + op_idx[j];
    if (windowFits) {
      PJRT_Buffer_Type t = out.element_type;
      size_t bpe = elementBytes(t);
      if (!accumulate) {
        // Byte-wise overwrite: correct for every dtype.
        std::memcpy(out.data.data() + flat_op * bpe,
                    updates.data.data() + flat_up * bpe, bpe);
      } else if (t == PJRT_Buffer_Type_F32) {
        float *pout = reinterpret_cast<float *>(out.data.data());
        const float *pup =
            reinterpret_cast<const float *>(updates.data.data());
        pout[flat_op] += pup[flat_up];
      } else if (isIntegerLike(t)) {
        // Wrapping add at the element width: the mod-2^64 sum truncated to
        // the low bytes is exactly addition mod 2^width.
        uint64_t cur = readIntBits(out.data.data(), flat_op, t);
        uint64_t upd = readIntBits(updates.data.data(), flat_up, t);
        writeIntBits(out.data.data(), flat_op, cur + upd, t);
      } else {
        // Remaining floats (F64/F16/BF16) and PRED: double-routed add.
        double cur = readAsDouble(out.data.data(), flat_op, t);
        double upd = readAsDouble(updates.data.data(), flat_up, t);
        writeFromDouble(out.data.data(), flat_op, cur + upd, t);
      }
    }

    // Increment up_idx.
    for (int d = (int)Rup - 1; d >= 0; --d) {
      if (++up_idx[d] < up_dims[d]) break;
      up_idx[d] = 0;
    }
  }
}

// Gather: for each result position, decode batch_idx and offset_idx, look up
// the index vector at start_indices[batch_idx with index_vector_dim filled],
// project to operand_idx (clamped on the indexed dims), copy operand[idx]
// into result[out]. This is the general algorithm per StableHLO spec.
void execGatherF32(const BufferImpl &operand, const BufferImpl &start_indices,
                   BufferImpl &out,
                   const std::vector<int64_t> &offset_dims,
                   const std::vector<int64_t> &collapsed_slice_dims,
                   const std::vector<int64_t> &start_index_map,
                   const std::vector<int64_t> &slice_sizes,
                   int64_t index_vector_dim,
                   const std::vector<int64_t> &operand_batching_dims,
                   const std::vector<int64_t> &start_indices_batching_dims) {
  const auto &op_dims = operand.dims;
  const auto &si_dims = start_indices.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n_out * bpe, 0);
  const uint8_t *po = operand.data.data();
  uint8_t *pout = out.data.data();

  int64_t Rop = (int64_t)op_dims.size();
  int64_t Rsi = (int64_t)si_dims.size();
  int64_t Rres = (int64_t)out_dims.size();
  int64_t ivl = (index_vector_dim == Rsi) ? 1 : si_dims[index_vector_dim];

  std::vector<bool> isOffset(Rres, false);
  for (int64_t d : offset_dims) isOffset[d] = true;
  std::vector<bool> isCollapsed(Rop, false);
  for (int64_t d : collapsed_slice_dims) isCollapsed[d] = true;
  std::vector<bool> isIndexed(Rop, false);
  for (int64_t d : start_index_map) isIndexed[d] = true;

  std::vector<int64_t> out_idx(Rres, 0);
  std::vector<int64_t> op_idx(Rop, 0);
  std::vector<int64_t> si_idx(Rsi, 0);
  std::vector<int64_t> idx_vec(ivl, 0);

  auto readIndex = [&](size_t flat_si) -> int64_t {
    if (start_indices.element_type == PJRT_Buffer_Type_S32)
      return reinterpret_cast<const int32_t *>(start_indices.data.data())[flat_si];
    return reinterpret_cast<const int64_t *>(start_indices.data.data())[flat_si];
  };

  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    // Split out_idx into batch part (positions not in offset_dims) and
    // offset part (positions in offset_dims). Walk si_idx by skipping
    // index_vector_dim; the batch positions fill the remaining si slots.
    {
      size_t b_i = 0;
      for (int64_t i = 0; i < Rsi; ++i) {
        if (i == index_vector_dim) continue;
        while (b_i < (size_t)Rres && isOffset[b_i]) ++b_i;
        si_idx[i] = out_idx[b_i];
        ++b_i;
      }
    }

    // Read the index vector: scalar case (index_vector_dim == Rsi) reads one
    // element at si_idx; otherwise iterate the index_vector_dim axis.
    if (index_vector_dim == Rsi) {
      size_t flat_si = 0;
      for (int64_t j = 0; j < Rsi; ++j)
        flat_si = flat_si * si_dims[j] + si_idx[j];
      idx_vec[0] = readIndex(flat_si);
    } else {
      for (int64_t k = 0; k < ivl; ++k) {
        si_idx[index_vector_dim] = k;
        size_t flat_si = 0;
        for (int64_t j = 0; j < Rsi; ++j)
          flat_si = flat_si * si_dims[j] + si_idx[j];
        idx_vec[k] = readIndex(flat_si);
      }
    }

    // Build operand_idx:
    //   - indexed dims (in start_index_map): clamp(idx_vec[k], 0, op.dim - slice)
    //   - non-indexed dims: 0 for collapsed; otherwise from offset_idx
    for (int64_t k = 0; k < ivl && k < (int64_t)start_index_map.size(); ++k) {
      int64_t d = start_index_map[k];
      int64_t v = idx_vec[k];
      int64_t max_start = op_dims[d] - slice_sizes[d];
      if (v < 0) v = 0;
      if (v > max_start) v = max_start;
      op_idx[d] = v;
    }
    // Batching dims: pull the operand index straight from the matched
    // start_indices batching position. Track them so the offset-pairing
    // loop below skips over batched operand slots.
    std::vector<bool> isOpBatch(Rop, false);
    for (size_t k = 0; k < operand_batching_dims.size(); ++k) {
      int64_t d_op = operand_batching_dims[k];
      int64_t d_si = start_indices_batching_dims[k];
      op_idx[d_op] = si_idx[d_si];
      isOpBatch[d_op] = true;
    }
    {
      // The off_i-th offset dim walks the window along the off_i-th
      // non-collapsed, non-batching operand dim — indexed dims included:
      // they add the window offset to their clamped start (the generic
      // lowering does the same). The old code skipped indexed dims
      // entirely, so an indexed non-collapsed dim never received its
      // window offset and every later offset dim was mispaired.
      size_t off_i = 0;
      for (int64_t i = 0; i < Rop; ++i) {
        if (isOpBatch[i]) continue;
        if (isCollapsed[i]) continue;  // clamped start already in op_idx
        int64_t off = (off_i < offset_dims.size())
                          ? out_idx[offset_dims[off_i]]
                          : 0;
        ++off_i;
        if (isIndexed[i]) op_idx[i] += off;
        else op_idx[i] = off;
      }
    }

    // Read operand at op_idx.
    size_t flat_op = 0;
    for (int64_t j = 0; j < Rop; ++j)
      flat_op = flat_op * op_dims[j] + op_idx[j];
    std::memcpy(pout + flat_out * bpe, po + flat_op * bpe, bpe);

    // Increment out_idx (row-major).
    for (int d = (int)Rres - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

// dynamic_update_slice: copy input → output, then overwrite the rectangle
// at the runtime (clamped) start indices with the update tensor. Byte-copy,
// any dtype.
void execDynamicUpdateSliceF32(const BufferImpl &input,
                               const BufferImpl &update,
                               const std::vector<const BufferImpl *> &starts,
                               BufferImpl &out) {
  out.data = input.data;
  const auto &in_dims = input.dims;
  const auto &up_dims = update.dims;
  size_t n_up = elementCount(up_dims);
  if (n_up == 0) return;
  size_t bpe = elementBytes(out.element_type);
  const uint8_t *pu = update.data.data();
  uint8_t *po = out.data.data();
  size_t R = in_dims.size();
  std::vector<int64_t> start(R);
  for (size_t i = 0; i < R; ++i) {
    int64_t s = 0;
    if (starts[i]->element_type == PJRT_Buffer_Type_S32)
      s = reinterpret_cast<const int32_t *>(starts[i]->data.data())[0];
    else
      s = reinterpret_cast<const int64_t *>(starts[i]->data.data())[0];
    int64_t max_start = in_dims[i] - up_dims[i];
    if (s < 0) s = 0;
    if (s > max_start) s = max_start;
    start[i] = s;
  }
  std::vector<int64_t> idx(R, 0);
  for (size_t flat_up = 0; flat_up < n_up; ++flat_up) {
    size_t flat_out = 0;
    for (size_t j = 0; j < R; ++j)
      flat_out = flat_out * in_dims[j] + (start[j] + idx[j]);
    std::memcpy(po + flat_out * bpe, pu + flat_up * bpe, bpe);
    for (int d = (int)R - 1; d >= 0; --d) {
      if (++idx[d] < up_dims[d]) break;
      idx[d] = 0;
    }
  }
}


// Clamp each start to [0, in_dim - slice_size]. Byte-copy, any dtype.
void execDynamicSliceF32(const BufferImpl &input,
                         const std::vector<const BufferImpl *> &starts,
                         BufferImpl &out,
                         const std::vector<int64_t> &slice_sizes) {
  const auto &in_dims = input.dims;
  size_t n_out = elementCount(out.dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n_out * bpe, 0);
  const uint8_t *pi = input.data.data();
  uint8_t *po = out.data.data();
  size_t R = in_dims.size();

  std::vector<int64_t> start(R);
  for (size_t i = 0; i < R; ++i) {
    int64_t s = 0;
    if (starts[i]->element_type == PJRT_Buffer_Type_S32)
      s = reinterpret_cast<const int32_t *>(starts[i]->data.data())[0];
    else
      s = reinterpret_cast<const int64_t *>(starts[i]->data.data())[0];
    int64_t max_start = in_dims[i] - slice_sizes[i];
    if (s < 0) s = 0;
    if (s > max_start) s = max_start;
    start[i] = s;
  }

  std::vector<int64_t> idx(R, 0);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    size_t flat_in = 0;
    for (size_t j = 0; j < R; ++j)
      flat_in = flat_in * in_dims[j] + (start[j] + idx[j]);
    std::memcpy(po + flat_out * bpe, pi + flat_in * bpe, bpe);
    for (int d = (int)R - 1; d >= 0; --d) {
      if (++idx[d] < slice_sizes[d]) break;
      idx[d] = 0;
    }
  }
}

// Pad: fill the output with `pad_value` (broadcast from its element bytes),
// then overwrite the inner rectangle [low, low + in_dim) along each axis
// with the input bytes. Dtype-agnostic — works for f32/f16/bf16/i32/...
void execPadF32(const BufferImpl &input, const BufferImpl &pv, BufferImpl &out,
                const std::vector<int64_t> &low) {
  const auto &in_dims = input.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n_out * bpe, 0);
  // Fill with pad_value (one element's bytes, repeated).
  const uint8_t *pv_bytes = pv.data.data();
  uint8_t *po = out.data.data();
  for (size_t i = 0; i < n_out; ++i)
    std::memcpy(po + i * bpe, pv_bytes, bpe);
  if (input.data.empty()) return;
  const uint8_t *pi = input.data.data();
  size_t n_in = elementCount(in_dims);
  size_t R = in_dims.size();
  std::vector<int64_t> in_idx(R, 0);
  for (size_t flat_in = 0; flat_in < n_in; ++flat_in) {
    size_t flat_out = 0;
    for (size_t j = 0; j < R; ++j)
      flat_out = flat_out * out_dims[j] + (low[j] + in_idx[j]);
    std::memcpy(po + flat_out * bpe, pi + flat_in * bpe, bpe);
    for (int d = (int)R - 1; d >= 0; --d) {
      if (++in_idx[d] < in_dims[d]) break;
      in_idx[d] = 0;
    }
  }
}

// Convert a buffer of any supported float dtype into a fresh f32 buffer.
// Used by ops whose fast path is f32-only (dot_general, etc.) when their
// operands are f16/bf16/f64.
BufferImpl convertToF32(const BufferImpl &src) {
  BufferImpl out;
  out.dims = src.dims;
  out.element_type = PJRT_Buffer_Type_F32;
  out.device = src.device;
  out.memory = src.memory;
  size_t n = elementCount(src.dims);
  out.data.assign(n * 4, 0);
  float *po = reinterpret_cast<float *>(out.data.data());
  for (size_t i = 0; i < n; ++i)
    po[i] = (float)readAsDouble(src.data.data(), i, src.element_type);
  return out;
}

// Convert an f32 buffer back into `dst`'s dtype, filling dst.data.
void convertFromF32(const BufferImpl &src_f32, BufferImpl &dst) {
  size_t n = elementCount(src_f32.dims);
  size_t bytes_per = elementBytes(dst.element_type);
  dst.data.assign(n * bytes_per, 0);
  const float *p = reinterpret_cast<const float *>(src_f32.data.data());
  for (size_t i = 0; i < n; ++i)
    writeFromDouble(dst.data.data(), i, (double)p[i], dst.element_type);
}

// dot_general: walk every result position, decompose into (batch indices,
// lhs non-contracting/non-batch indices, rhs non-contracting/non-batch
// indices), then sum over the contracting axes. Result layout matches the
// validation in lowerOp: result_dims = [lhs_batch...] ++ [lhs_nc...] ++
// [rhs_nc...].
void execDotGeneralF32(const BufferImpl &lhs, const BufferImpl &rhs,
                       BufferImpl &out,
                       const std::vector<int64_t> &lhs_b,
                       const std::vector<int64_t> &rhs_b,
                       const std::vector<int64_t> &lhs_c,
                       const std::vector<int64_t> &rhs_c) {
  const auto &lhs_dims = lhs.dims;
  const auto &rhs_dims = rhs.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  out.data.assign(n_out * sizeof(float), 0);
  const float *plhs = reinterpret_cast<const float *>(lhs.data.data());
  const float *prhs = reinterpret_cast<const float *>(rhs.data.data());
  float *po = reinterpret_cast<float *>(out.data.data());

  // Build lhs/rhs non-batch non-contracting axis lists in input order.
  auto isIn = [](const std::vector<int64_t> &v, int64_t x) {
    for (int64_t e : v) if (e == x) return true;
    return false;
  };
  std::vector<int64_t> lhs_nc, rhs_nc;
  for (size_t i = 0; i < lhs_dims.size(); ++i)
    if (!isIn(lhs_b, (int64_t)i) && !isIn(lhs_c, (int64_t)i))
      lhs_nc.push_back((int64_t)i);
  for (size_t i = 0; i < rhs_dims.size(); ++i)
    if (!isIn(rhs_b, (int64_t)i) && !isIn(rhs_c, (int64_t)i))
      rhs_nc.push_back((int64_t)i);

  size_t n_batch = lhs_b.size();
  size_t n_lhs_nc = lhs_nc.size();
  size_t n_rhs_nc = rhs_nc.size();
  size_t n_contract = lhs_c.size();

  std::vector<int64_t> out_idx(out_dims.size(), 0);
  std::vector<int64_t> lhs_idx(lhs_dims.size(), 0);
  std::vector<int64_t> rhs_idx(rhs_dims.size(), 0);
  std::vector<int64_t> c_idx(n_contract, 0);

  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    // Decompose out_idx: first n_batch slots = batch indices,
    // next n_lhs_nc = lhs non-contracting, next n_rhs_nc = rhs non-contracting.
    for (size_t i = 0; i < n_batch; ++i) {
      lhs_idx[lhs_b[i]] = out_idx[i];
      rhs_idx[rhs_b[i]] = out_idx[i];
    }
    for (size_t i = 0; i < n_lhs_nc; ++i)
      lhs_idx[lhs_nc[i]] = out_idx[n_batch + i];
    for (size_t i = 0; i < n_rhs_nc; ++i)
      rhs_idx[rhs_nc[i]] = out_idx[n_batch + n_lhs_nc + i];

    // Sum over contracting axes via a mixed-radix walk on c_idx.
    std::fill(c_idx.begin(), c_idx.end(), 0);
    float acc = 0.0f;
    while (true) {
      for (size_t i = 0; i < n_contract; ++i) {
        lhs_idx[lhs_c[i]] = c_idx[i];
        rhs_idx[rhs_c[i]] = c_idx[i];
      }
      size_t flat_lhs = 0;
      for (size_t j = 0; j < lhs_dims.size(); ++j)
        flat_lhs = flat_lhs * lhs_dims[j] + lhs_idx[j];
      size_t flat_rhs = 0;
      for (size_t j = 0; j < rhs_dims.size(); ++j)
        flat_rhs = flat_rhs * rhs_dims[j] + rhs_idx[j];
      acc += plhs[flat_lhs] * prhs[flat_rhs];

      if (n_contract == 0) break;
      int d = (int)n_contract - 1;
      while (d >= 0) {
        // c_idx[d] runs over lhs_dims[lhs_c[d]] (== rhs_dims[rhs_c[d]] by the
        // validator).
        if (++c_idx[d] < lhs_dims[lhs_c[d]]) break;
        c_idx[d] = 0;
        --d;
      }
      if (d < 0) break;
    }
    po[flat_out] = acc;

    // Increment out_idx row-major.
    for (int d = (int)out_dims.size() - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

// Concatenate: walk each input and byte-copy its elements at the right
// output offset along the concat axis. Dtype-agnostic.
void execConcatenateF32(const std::vector<const BufferImpl *> &inputs,
                        BufferImpl &out, int64_t axis) {
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n_out * bpe, 0);
  uint8_t *po = out.data.data();
  int64_t R = (int64_t)out_dims.size();
  int64_t offset = 0;
  std::vector<int64_t> idx(R, 0);
  for (const BufferImpl *inp : inputs) {
    const auto &in_dims = inp->dims;
    const uint8_t *pi = inp->data.data();
    size_t n_in = elementCount(in_dims);
    std::fill(idx.begin(), idx.end(), 0);
    for (size_t flat = 0; flat < n_in; ++flat) {
      size_t out_flat = 0;
      for (int64_t j = 0; j < R; ++j) {
        int64_t v = (j == axis) ? idx[j] + offset : idx[j];
        out_flat = out_flat * out_dims[j] + v;
      }
      std::memcpy(po + out_flat * bpe, pi + flat * bpe, bpe);
      for (int d = (int)R - 1; d >= 0; --d) {
        if (++idx[d] < in_dims[d]) break;
        idx[d] = 0;
      }
    }
    offset += in_dims[axis];
  }
}

// Iota: fill the output with the index along `axis`, written into the
// result's dtype via writeFromDouble.
void execIotaF32(BufferImpl &out, int64_t axis) {
  const auto &dims = out.dims;
  size_t n = elementCount(dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n * bpe, 0);
  uint8_t *po = out.data.data();
  size_t inner = 1;
  for (size_t i = (size_t)axis + 1; i < dims.size(); ++i) inner *= dims[i];
  int64_t axis_size = dims[axis];
  for (size_t flat = 0; flat < n; ++flat) {
    int64_t v = (int64_t)((flat / inner) % axis_size);
    writeFromDouble(po, flat, (double)v, out.element_type);
  }
}

// Reduce: project the input axes into "kept" (output) and "reduced" sets.
// For each output position, iterate every position in the reduced axes,
// accumulate starting from `init` using the inner op given by kind.
void execReduceF32(const BufferImpl &input, const BufferImpl &init,
                   BufferImpl &out,
                   const std::vector<int64_t> &reduce_dims,
                   HostOp kind) {
  const auto &in_dims = input.dims;
  int64_t R = (int64_t)in_dims.size();
  size_t n_out = elementCount(out.dims);
  out.data.assign(n_out * sizeof(float), 0);
  // Empty input (any dim is 0): every output is the init value.
  if (elementCount(in_dims) == 0) {
    float init_val = reinterpret_cast<const float *>(init.data.data())[0];
    float *po = reinterpret_cast<float *>(out.data.data());
    for (size_t i = 0; i < n_out; ++i) po[i] = init_val;
    return;
  }
  // Build is_reduce mask + per-axis lists of kept / reduced axis indices.
  std::vector<bool> is_reduce(R, false);
  for (int64_t d : reduce_dims) is_reduce[d] = true;
  std::vector<int64_t> kept_axes, red_axes;
  for (int64_t i = 0; i < R; ++i)
    (is_reduce[i] ? red_axes : kept_axes).push_back(i);

  const float *pi = reinterpret_cast<const float *>(input.data.data());
  const float init_val = reinterpret_cast<const float *>(init.data.data())[0];
  float *po = reinterpret_cast<float *>(out.data.data());

  // Iterate output (kept-axis) positions, then for each one iterate the
  // reduced axes and accumulate.
  std::vector<int64_t> out_idx(kept_axes.size(), 0);
  std::vector<int64_t> red_idx(red_axes.size(), 0);
  std::vector<int64_t> in_idx(R, 0);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    float acc = init_val;
    // Reset red_idx for this output position.
    std::fill(red_idx.begin(), red_idx.end(), 0);
    // Walk all positions in the reduce dims.
    while (true) {
      // Compose in_idx from kept (= out_idx) and reduced (= red_idx).
      for (size_t i = 0; i < kept_axes.size(); ++i)
        in_idx[kept_axes[i]] = out_idx[i];
      for (size_t i = 0; i < red_axes.size(); ++i)
        in_idx[red_axes[i]] = red_idx[i];
      size_t flat_in = 0;
      for (int64_t j = 0; j < R; ++j)
        flat_in = flat_in * in_dims[j] + in_idx[j];
      float v = pi[flat_in];
      switch (kind) {
      case HostOp::ReduceAdd: acc = acc + v; break;
      case HostOp::ReduceMul: acc = acc * v; break;
      case HostOp::ReduceMax: acc = xlaMaxF32(acc, v); break;
      case HostOp::ReduceMin: acc = xlaMinF32(acc, v); break;
      default: break;
      }
      // Increment red_idx; break out when it overflows.
      if (red_axes.empty()) break;
      int d = (int)red_axes.size() - 1;
      while (d >= 0) {
        if (++red_idx[d] < in_dims[red_axes[d]]) break;
        red_idx[d] = 0;
        --d;
      }
      if (d < 0) break;
    }
    po[flat_out] = acc;
    // Increment out_idx (kept dims).
    if (!kept_axes.empty()) {
      int d = (int)kept_axes.size() - 1;
      while (d >= 0) {
        if (++out_idx[d] < out.dims[d]) break;
        out_idx[d] = 0;
        --d;
      }
    }
  }
}

// Integer/PRED reduce: same index walk as execReduceF32, but lanes are
// uint64 bit patterns read with sign extension per the element dtype
// (readIntBits) and written back truncated to the element width
// (writeIntBits). Add/mul therefore wrap modulo 2^width exactly (the low
// width bits of a mod-2^64 sum are the mod-2^width sum); max/min compare as
// signed or unsigned per the dtype. This keeps integer reduces off the f32
// round-trip, which silently loses every bit above 2^24.
void execReduceInt(const BufferImpl &input, const BufferImpl &init,
                   BufferImpl &out,
                   const std::vector<int64_t> &reduce_dims,
                   HostOp kind) {
  const auto &in_dims = input.dims;
  int64_t R = (int64_t)in_dims.size();
  PJRT_Buffer_Type t = input.element_type;
  size_t bpe = elementBytes(t);
  size_t n_out = elementCount(out.dims);
  out.data.assign(n_out * bpe, 0);
  // Empty input (any dim is 0): every output is the init value.
  if (elementCount(in_dims) == 0) {
    uint64_t init_val = readIntBits(init.data.data(), 0, t);
    for (size_t i = 0; i < n_out; ++i)
      writeIntBits(out.data.data(), i, init_val, t);
    return;
  }
  std::vector<bool> is_reduce(R, false);
  for (int64_t d : reduce_dims) is_reduce[d] = true;
  std::vector<int64_t> kept_axes, red_axes;
  for (int64_t i = 0; i < R; ++i)
    (is_reduce[i] ? red_axes : kept_axes).push_back(i);

  bool is_signed = (t == PJRT_Buffer_Type_S8 || t == PJRT_Buffer_Type_S16 ||
                    t == PJRT_Buffer_Type_S32 || t == PJRT_Buffer_Type_S64);

  auto laneMax = [&](uint64_t a, uint64_t b) -> uint64_t {
    if (is_signed) return (int64_t)a > (int64_t)b ? a : b;
    return a > b ? a : b;
  };
  auto laneMin = [&](uint64_t a, uint64_t b) -> uint64_t {
    if (is_signed) return (int64_t)a < (int64_t)b ? a : b;
    return a < b ? a : b;
  };

  std::vector<int64_t> out_idx(kept_axes.size(), 0);
  std::vector<int64_t> red_idx(red_axes.size(), 0);
  std::vector<int64_t> in_idx(R, 0);
  uint64_t init_val = readIntBits(init.data.data(), 0, t);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    uint64_t acc = init_val;
    std::fill(red_idx.begin(), red_idx.end(), 0);
    while (true) {
      for (size_t i = 0; i < kept_axes.size(); ++i)
        in_idx[kept_axes[i]] = out_idx[i];
      for (size_t i = 0; i < red_axes.size(); ++i)
        in_idx[red_axes[i]] = red_idx[i];
      size_t flat_in = 0;
      for (int64_t j = 0; j < R; ++j)
        flat_in = flat_in * in_dims[j] + in_idx[j];
      uint64_t v = readIntBits(input.data.data(), flat_in, t);
      switch (kind) {
      case HostOp::ReduceAdd: acc = acc + v; break;  // wraps mod 2^64
      case HostOp::ReduceMul: acc = acc * v; break;
      case HostOp::ReduceMax: acc = laneMax(acc, v); break;
      case HostOp::ReduceMin: acc = laneMin(acc, v); break;
      default: break;
      }
      if (red_axes.empty()) break;
      int d = (int)red_axes.size() - 1;
      while (d >= 0) {
        if (++red_idx[d] < in_dims[red_axes[d]]) break;
        red_idx[d] = 0;
        --d;
      }
      if (d < 0) break;
    }
    writeIntBits(out.data.data(), flat_out, acc, t);
    if (!kept_axes.empty()) {
      int d = (int)kept_axes.size() - 1;
      while (d >= 0) {
        if (++out_idx[d] < out.dims[d]) break;
        out_idx[d] = 0;
        --d;
      }
    }
  }
}

// Slice: result[out_0..out_{R-1}] = input[start[i] + out_i * stride[i]] for
// each axis i. Layout-only — byte-copy per element so any dtype works.
void execSliceF32(const BufferImpl &input, BufferImpl &out,
                  const std::vector<int64_t> &start,
                  const std::vector<int64_t> &strides) {
  const auto &in_dims = input.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n_out * bpe, 0);
  const uint8_t *pi = input.data.data();
  uint8_t *po = out.data.data();
  size_t R = out_dims.size();
  std::vector<int64_t> out_idx(R, 0);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    size_t flat_in = 0;
    for (size_t i = 0; i < R; ++i)
      flat_in = flat_in * in_dims[i] + (start[i] + out_idx[i] * strides[i]);
    std::memcpy(po + flat_out * bpe, pi + flat_in * bpe, bpe);
    for (int d = (int)R - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

// Transpose: result[out_0..out_{R-1}] = input[in_0..in_{R-1}] where
// in_{perm[i]} = out_i. Layout-only — byte-copy per element so any dtype
// works.
void execTransposeF32(const BufferImpl &input, BufferImpl &out,
                      const std::vector<int64_t> &perm) {
  const auto &in_dims = input.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n_out * bpe, 0);
  const uint8_t *pi = input.data.data();
  uint8_t *po = out.data.data();
  size_t R = perm.size();
  std::vector<int64_t> out_idx(R, 0);
  std::vector<int64_t> in_idx(R, 0);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    for (size_t i = 0; i < R; ++i) in_idx[perm[i]] = out_idx[i];
    size_t flat_in = 0;
    for (size_t j = 0; j < R; ++j) flat_in = flat_in * in_dims[j] + in_idx[j];
    std::memcpy(po + flat_out * bpe, pi + flat_in * bpe, bpe);
    for (int d = (int)R - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

// Broadcast `input` (shape `input.dims`) into `out` (shape `out.dims`) per
// `broadcast_dimensions`. Layout-only — bytes are copied per element with no
// dtype assumption, so this works for F32/F64/F16/BF16/S32/S64/PRED.
void execBroadcastInDimF32(const BufferImpl &input, BufferImpl &out,
                            const std::vector<int64_t> &bd) {
  const auto &in_dims = input.dims;
  const auto &out_dims = out.dims;
  size_t n_out = elementCount(out_dims);
  size_t bpe = elementBytes(out.element_type);
  out.data.assign(n_out * bpe, 0);
  const uint8_t *pi = input.data.data();
  uint8_t *po = out.data.data();
  std::vector<int64_t> out_idx(out_dims.size(), 0);
  for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
    size_t flat_in = 0;
    for (size_t i = 0; i < in_dims.size(); ++i) {
      int64_t op_i = (in_dims[i] == 1) ? 0 : out_idx[bd[i]];
      flat_in = flat_in * in_dims[i] + op_i;
    }
    std::memcpy(po + flat_out * bpe, pi + flat_in * bpe, bpe);
    for (int d = (int)out_dims.size() - 1; d >= 0; --d) {
      if (++out_idx[d] < out_dims[d]) break;
      out_idx[d] = 0;
    }
  }
}

void execCompareF32(const BufferImpl &a, const BufferImpl &b, BufferImpl &out,
                    HostOp kind) {
  size_t n = elementCount(out.dims);
  out.data.assign(n, 0);  // PRED = 1 byte
  uint8_t *po = out.data.data();
  // Read operands through readAsDouble so f16/bf16/f64 work the same as f32.
  for (size_t i = 0; i < n; ++i) {
    double av = readAsDouble(a.data.data(), i, a.element_type);
    double bv = readAsDouble(b.data.data(), i, b.element_type);
    switch (kind) {
    case HostOp::CompareEq: po[i] = av == bv ? 1 : 0; break;
    case HostOp::CompareNe: po[i] = av != bv ? 1 : 0; break;
    case HostOp::CompareLt: po[i] = av < bv ? 1 : 0; break;
    case HostOp::CompareLe: po[i] = av <= bv ? 1 : 0; break;
    case HostOp::CompareGt: po[i] = av > bv ? 1 : 0; break;
    case HostOp::CompareGe: po[i] = av >= bv ? 1 : 0; break;
    default: break;  // unreachable
    }
  }
}

// Returns "" on success or an error message, which callers propagate so
// Execute can turn it into a PJRT error — a truncated execution (e.g. the
// while iteration cap) must never report success.
std::string runProgram(const ProgramFragment &program,
                       std::vector<const BufferImpl *> &ssa_view,
                       std::vector<std::unique_ptr<BufferImpl>> &ssa_owned,
                       PJRT_Device *device_handle, PJRT_Memory *memory_handle) {
  for (const HostInstruction &ins : program.instructions) {
    if (ins.kind == HostOp::Case) {
      // Read the i32/i64 scalar index, clamp into [0, N-1] (StableHLO spec
      // says out-of-range selects the last branch).
      const BufferImpl &ix = *ssa_view[ins.operand_ssa[0]];
      int64_t idx;
      if (ix.element_type == PJRT_Buffer_Type_S32)
        idx = reinterpret_cast<const int32_t *>(ix.data.data())[0];
      else
        idx = reinterpret_cast<const int64_t *>(ix.data.data())[0];
      int64_t N = (int64_t)ins.case_branches.size();
      if (idx < 0 || idx >= N) idx = N - 1;
      const ProgramFragment &branch = *ins.case_branches[idx];
      const std::vector<int> &caps = ins.case_captures[idx];
      // Inner SSA storage: pre-populate slots 0..K-1 with the outer
      // capture values.
      std::vector<const BufferImpl *> bv(branch.num_ssa, nullptr);
      std::vector<std::unique_ptr<BufferImpl>> bo(branch.num_ssa);
      for (size_t k = 0; k < caps.size(); ++k)
        bv[k] = ssa_view[caps[k]];
      if (std::string e =
              runProgram(branch, bv, bo, device_handle, memory_handle);
          !e.empty())
        return e;
      // Copy each branch output into a fresh buffer at the case op's
      // corresponding result_ssa slot. For single-result case, result_ssas
      // has length 1 == result_ssa.
      for (size_t r = 0; r < ins.result_ssas.size(); ++r) {
        const BufferImpl &src = *bv[branch.output_ssa[r]];
        auto out_buf = std::make_unique<BufferImpl>();
        out_buf->dims = src.dims;
        out_buf->element_type = src.element_type;
        out_buf->data = src.data;
        out_buf->device = device_handle;
        out_buf->memory = memory_handle;
        int sid = ins.result_ssas[r];
        ssa_view[sid] = out_buf.get();
        ssa_owned[sid] = std::move(out_buf);
      }
      continue;
    }
    // While has variadic results and manages its own SSA writes; it skips
    // the default single-result allocation/write path below.
    if (ins.kind == HostOp::While) {
      // Initial state: the operand_ssa values.
      size_t N = ins.operand_ssa.size();
      // Allocate per-iteration owned state buffers (we always replace them
      // with body outputs, so the initial copies are short-lived).
      std::vector<std::unique_ptr<BufferImpl>> state(N);
      std::vector<const BufferImpl *> state_view(N);
      for (size_t i = 0; i < N; ++i) {
        const BufferImpl &src = *ssa_view[ins.operand_ssa[i]];
        state[i] = std::make_unique<BufferImpl>();
        state[i]->dims = src.dims;
        state[i]->element_type = src.element_type;
        state[i]->data = src.data;
        state[i]->device = device_handle;
        state[i]->memory = memory_handle;
        state_view[i] = state[i].get();
      }
      // Hard cap on iterations to prevent runaway loops in tests.
      constexpr int kMaxIters = 1'000'000;
      int iters = 0;
      for (;; ++iters) {
        if (iters > kMaxIters)
          return "stablehlo.while exceeded the 1,000,000-iteration safety "
                 "cap (runaway loop?)";
        // cond region: implicit captures fill slots 0..K_c-1, state fills
        // K_c..K_c+N-1, then ops; output_ssa[0] is the PRED scalar.
        size_t Kc = ins.while_cond_captures.size();
        std::vector<const BufferImpl *> cv(ins.cond_program->num_ssa, nullptr);
        std::vector<std::unique_ptr<BufferImpl>> co(ins.cond_program->num_ssa);
        for (size_t k = 0; k < Kc; ++k)
          cv[k] = ssa_view[ins.while_cond_captures[k]];
        for (size_t i = 0; i < N; ++i) cv[Kc + i] = state_view[i];
        if (std::string e = runProgram(*ins.cond_program, cv, co,
                                       device_handle, memory_handle);
            !e.empty())
          return e;
        const BufferImpl &pred = *cv[ins.cond_program->output_ssa[0]];
        // PRED = 1 byte; nonzero = true.
        if (pred.data.empty() || pred.data[0] == 0) break;
        // body region: captures + state laid out the same way.
        size_t Kb = ins.while_body_captures.size();
        std::vector<const BufferImpl *> bv(ins.body_program->num_ssa, nullptr);
        std::vector<std::unique_ptr<BufferImpl>> bo(ins.body_program->num_ssa);
        for (size_t k = 0; k < Kb; ++k)
          bv[k] = ssa_view[ins.while_body_captures[k]];
        for (size_t i = 0; i < N; ++i) bv[Kb + i] = state_view[i];
        if (std::string e = runProgram(*ins.body_program, bv, bo,
                                       device_handle, memory_handle);
            !e.empty())
          return e;
        // Copy the body's outputs into fresh BufferImpls FIRST (without
        // destroying the previous state slots), then swap them in. Doing
        // the assignment in place — `state[i] = make_unique<...>` followed
        // by reads from `bv[sid]` — would destroy the old state[i] while
        // `bv[sid]` still points to it (the body's identity-passthrough
        // case binds bv[i+Kb] = state_view[i] to one of the outputs).
        std::vector<std::unique_ptr<BufferImpl>> new_state(N);
        for (size_t i = 0; i < N; ++i) {
          int sid = ins.body_program->output_ssa[i];
          const BufferImpl &nb = *bv[sid];
          new_state[i] = std::make_unique<BufferImpl>();
          new_state[i]->dims = nb.dims;
          new_state[i]->element_type = nb.element_type;
          new_state[i]->data = nb.data;
          new_state[i]->device = device_handle;
          new_state[i]->memory = memory_handle;
        }
        for (size_t i = 0; i < N; ++i) {
          state[i] = std::move(new_state[i]);
          state_view[i] = state[i].get();
        }
      }
      // Publish the final state as the op's result SSAs.
      for (size_t i = 0; i < N; ++i) {
        int sid = ins.result_ssas[i];
        ssa_view[sid] = state[i].get();
        ssa_owned[sid] = std::move(state[i]);
      }
      continue;
    }
    if (ins.kind == HostOp::ReduceVariadic) {
      // N inputs + N inits, body returns N scalars. operand_ssa layout:
      // [N input SSAs, N init SSAs]. result_ssas has N entries.
      size_t N = ins.result_ssas.size();
      const std::vector<int64_t> &in_dims = ins.input_dims;
      int64_t R = (int64_t)in_dims.size();
      const std::vector<int64_t> &red_axes = ins.reduce_dimensions;
      std::vector<bool> is_red(R, false);
      for (int64_t d : red_axes) is_red[d] = true;
      std::vector<int64_t> kept_axes;
      for (int64_t i = 0; i < R; ++i)
        if (!is_red[i]) kept_axes.push_back(i);

      // Output buffers (N), each with kept-axis dims and per_result_elem dtype.
      std::vector<std::unique_ptr<BufferImpl>> outs(N);
      for (size_t k = 0; k < N; ++k) {
        outs[k] = std::make_unique<BufferImpl>();
        outs[k]->dims = ins.per_result_dims[k];
        outs[k]->element_type = ins.per_result_elem[k];
        outs[k]->device = device_handle;
        outs[k]->memory = memory_handle;
        size_t n_out = elementCount(outs[k]->dims);
        outs[k]->data.assign(n_out * elementBytes(outs[k]->element_type), 0);
      }
      size_t n_out = elementCount(outs[0]->dims);

      // Inputs and inits.
      std::vector<const BufferImpl *> ins_in(N), ins_init(N);
      for (size_t k = 0; k < N; ++k) {
        ins_in[k] = ssa_view[ins.operand_ssa[k]];
        ins_init[k] = ssa_view[ins.operand_ssa[N + k]];
      }

      // Empty input (any dim is 0): every output is the init value.
      // Without this guard the while(true) loop below would read
      // ins_in[k]->data.begin() + 0 .. + bpe on an empty buffer (OOB).
      if (elementCount(in_dims) == 0) {
        for (size_t k = 0; k < N; ++k) {
          size_t bpe = elementBytes(outs[k]->element_type);
          const uint8_t *init_bytes = ins_init[k]->data.data();
          for (size_t i = 0; i < n_out; ++i)
            std::memcpy(outs[k]->data.data() + i * bpe, init_bytes, bpe);
        }
        for (size_t k = 0; k < N; ++k) {
          int sid = ins.result_ssas[k];
          ssa_view[sid] = outs[k].get();
          ssa_owned[sid] = std::move(outs[k]);
        }
        continue;
      }

      // Per-iteration scalar buffers for body inputs (2N) and outputs (N).
      // We allocate them once per output position and reuse byte storage by
      // overwriting data each step.
      std::vector<int64_t> out_idx(kept_axes.size(), 0);
      std::vector<int64_t> red_idx(red_axes.size(), 0);
      std::vector<int64_t> in_idx(R, 0);
      for (size_t flat_out = 0; flat_out < n_out; ++flat_out) {
        // State scalars (N) — start from inits.
        std::vector<std::unique_ptr<BufferImpl>> state(N);
        for (size_t k = 0; k < N; ++k) {
          state[k] = std::make_unique<BufferImpl>();
          state[k]->dims = {};
          state[k]->element_type = ins.per_result_elem[k];
          state[k]->data = ins_init[k]->data;  // scalar bytes
          state[k]->device = device_handle;
          state[k]->memory = memory_handle;
        }
        // Walk the reduce dims for this output position.
        std::fill(red_idx.begin(), red_idx.end(), 0);
        bool first_iter = true;
        while (true) {
          if (first_iter) {
            first_iter = false;
          } else {
            // Increment red_idx after the previous step ran; break when done.
            if (red_axes.empty()) break;
            int d = (int)red_axes.size() - 1;
            while (d >= 0) {
              if (++red_idx[d] < in_dims[red_axes[d]]) break;
              red_idx[d] = 0;
              --d;
            }
            if (d < 0) break;
          }
          for (size_t i = 0; i < kept_axes.size(); ++i)
            in_idx[kept_axes[i]] = out_idx[i];
          for (size_t i = 0; i < red_axes.size(); ++i)
            in_idx[red_axes[i]] = red_idx[i];
          size_t flat_in = 0;
          for (int64_t j = 0; j < R; ++j)
            flat_in = flat_in * in_dims[j] + in_idx[j];

          // Build body args: [N current elements, N accumulators].
          std::vector<std::unique_ptr<BufferImpl>> elems(N);
          for (size_t k = 0; k < N; ++k) {
            size_t bpe = elementBytes(ins.per_result_elem[k]);
            elems[k] = std::make_unique<BufferImpl>();
            elems[k]->dims = {};
            elems[k]->element_type = ins.per_result_elem[k];
            elems[k]->data.assign(
                ins_in[k]->data.begin() + (flat_in * bpe),
                ins_in[k]->data.begin() + ((flat_in + 1) * bpe));
            elems[k]->device = device_handle;
            elems[k]->memory = memory_handle;
          }
          std::vector<const BufferImpl *> bv(ins.body_program->num_ssa,
                                             nullptr);
          std::vector<std::unique_ptr<BufferImpl>> bo(ins.body_program->num_ssa);
          for (size_t k = 0; k < N; ++k) bv[k] = elems[k].get();
          for (size_t k = 0; k < N; ++k) bv[N + k] = state[k].get();
          if (std::string e = runProgram(*ins.body_program, bv, bo,
                                         device_handle, memory_handle);
              !e.empty())
            return e;

          // New state = body outputs. Two phases, mirroring the while
          // path: copy every output into a fresh buffer FIRST, then
          // replace the state slots. Body outputs may alias the current
          // state buffers — an identity body returns its accumulator
          // arguments, a swapped body returns the other slot — so
          // replacing state[k] in the same loop that reads bv[sid] would
          // free a buffer a later read still references (use-after-free;
          // the identity body segfaulted before this fix).
          std::vector<std::unique_ptr<BufferImpl>> new_state(N);
          for (size_t k = 0; k < N; ++k) {
            int sid = ins.body_program->output_ssa[k];
            const BufferImpl &nb = *bv[sid];
            new_state[k] = std::make_unique<BufferImpl>();
            new_state[k]->dims = {};
            new_state[k]->element_type = ins.per_result_elem[k];
            new_state[k]->data = nb.data;
            new_state[k]->device = device_handle;
            new_state[k]->memory = memory_handle;
          }
          for (size_t k = 0; k < N; ++k)
            state[k] = std::move(new_state[k]);
        }
        // Write state[k] into output[k] at this position.
        for (size_t k = 0; k < N; ++k) {
          size_t bpe = elementBytes(ins.per_result_elem[k]);
          std::memcpy(outs[k]->data.data() + flat_out * bpe,
                      state[k]->data.data(), bpe);
        }
        // Increment out_idx (kept dims).
        if (!kept_axes.empty()) {
          int d = (int)kept_axes.size() - 1;
          while (d >= 0) {
            if (++out_idx[d] < outs[0]->dims[d]) break;
            out_idx[d] = 0;
            --d;
          }
        }
      }
      // Publish N results.
      for (size_t k = 0; k < N; ++k) {
        int sid = ins.result_ssas[k];
        ssa_view[sid] = outs[k].get();
        ssa_owned[sid] = std::move(outs[k]);
      }
      continue;
    }
    if (ins.kind == HostOp::SortVariadic) {
      // Variadic sort: sort the indices once via the body comparator
      // (which reads from every input), then permute every input tensor
      // accordingly along `sort_dimension`. The body's args are
      // interleaved (a_0, b_0, a_1, b_1, …), preceded by any implicit
      // captures stored in while_body_captures.
      size_t N = ins.result_ssas.size();
      const std::vector<int64_t> &dims = ins.input_dims;
      int64_t R = (int64_t)dims.size();
      int64_t axis = ins.sort_dimension;
      size_t axis_len = (size_t)dims[axis];
      // Per-axis stride in element units.
      auto stride_of = [&](int64_t d) {
        size_t s = 1;
        for (int64_t i = d + 1; i < R; ++i) s *= (size_t)dims[i];
        return s;
      };
      size_t stride = stride_of(axis);
      // Each input has a different bpe.
      std::vector<size_t> bpe_per(N);
      for (size_t k = 0; k < N; ++k)
        bpe_per[k] = elementBytes(ins.per_result_elem[k]);

      // Allocate N outputs (initialized from inputs; we'll permute in-place).
      std::vector<std::unique_ptr<BufferImpl>> outs(N);
      for (size_t k = 0; k < N; ++k) {
        outs[k] = std::make_unique<BufferImpl>();
        outs[k]->dims = dims;
        outs[k]->element_type = ins.per_result_elem[k];
        outs[k]->data = ssa_view[ins.operand_ssa[k]]->data;
        outs[k]->device = device_handle;
        outs[k]->memory = memory_handle;
      }

      // Scratch scalar buffers for body args: one (a, b) pair per input.
      std::vector<std::unique_ptr<BufferImpl>> ascr(N), bscr(N);
      for (size_t k = 0; k < N; ++k) {
        ascr[k] = std::make_unique<BufferImpl>();
        ascr[k]->dims = {};
        ascr[k]->element_type = ins.per_result_elem[k];
        ascr[k]->data.assign(bpe_per[k], 0);
        ascr[k]->device = device_handle;
        ascr[k]->memory = memory_handle;
        bscr[k] = std::make_unique<BufferImpl>();
        bscr[k]->dims = {};
        bscr[k]->element_type = ins.per_result_elem[k];
        bscr[k]->data.assign(bpe_per[k], 0);
        bscr[k]->device = device_handle;
        bscr[k]->memory = memory_handle;
      }

      size_t Kc = ins.while_body_captures.size();
      std::vector<int64_t> kept_dims;
      for (int64_t i = 0; i < R; ++i)
        if (i != axis) kept_dims.push_back(dims[i]);
      size_t n_kept = 1;
      for (int64_t d : kept_dims) n_kept *= (size_t)d;
      std::vector<int64_t> out_idx(kept_dims.size(), 0);
      for (size_t prefix = 0; prefix < n_kept; ++prefix) {
        // Base offset (element units, indexed at axis=0 along the sort axis).
        size_t base = 0;
        {
          size_t s = 1;
          size_t kept_pos = kept_dims.size();
          for (int64_t i = R - 1; i >= 0; --i) {
            if (i == axis) { s *= (size_t)dims[i]; continue; }
            --kept_pos;
            base += (size_t)out_idx[kept_pos] * s;
            s *= (size_t)dims[i];
          }
        }
        std::vector<size_t> order(axis_len);
        for (size_t i = 0; i < axis_len; ++i) order[i] = i;
        std::string cmpErr;
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) {
          // Load scalars from each input.
          for (size_t k = 0; k < N; ++k) {
            std::memcpy(ascr[k]->data.data(),
                        outs[k]->data.data() + (base + a * stride) * bpe_per[k],
                        bpe_per[k]);
            std::memcpy(bscr[k]->data.data(),
                        outs[k]->data.data() + (base + b * stride) * bpe_per[k],
                        bpe_per[k]);
          }
          std::vector<const BufferImpl *> bv(
              ins.body_program->num_ssa, nullptr);
          std::vector<std::unique_ptr<BufferImpl>> bo(
              ins.body_program->num_ssa);
          for (size_t kc = 0; kc < Kc; ++kc)
            bv[kc] = ssa_view[ins.while_body_captures[kc]];
          // StableHLO body args are interleaved: (a_0, b_0, a_1, b_1, …).
          for (size_t k = 0; k < N; ++k) {
            bv[Kc + 2 * k    ] = ascr[k].get();
            bv[Kc + 2 * k + 1] = bscr[k].get();
          }
          if (std::string e = runProgram(*ins.body_program, bv, bo,
                                         device_handle, memory_handle);
              !e.empty()) {
            cmpErr = e;
            return false;
          }
          const BufferImpl &pred = *bv[ins.body_program->output_ssa[0]];
          return !pred.data.empty() && pred.data[0];
        });
        if (!cmpErr.empty()) return cmpErr;
        // Permute each input's slice by `order` into a temp, then copy back.
        for (size_t k = 0; k < N; ++k) {
          std::vector<uint8_t> sorted_axis(axis_len * bpe_per[k]);
          for (size_t i = 0; i < axis_len; ++i)
            std::memcpy(sorted_axis.data() + i * bpe_per[k],
                        outs[k]->data.data() +
                            (base + order[i] * stride) * bpe_per[k],
                        bpe_per[k]);
          for (size_t i = 0; i < axis_len; ++i)
            std::memcpy(outs[k]->data.data() +
                            (base + i * stride) * bpe_per[k],
                        sorted_axis.data() + i * bpe_per[k], bpe_per[k]);
        }
        if (!kept_dims.empty()) {
          int d = (int)kept_dims.size() - 1;
          while (d >= 0) {
            if (++out_idx[d] < kept_dims[d]) break;
            out_idx[d] = 0;
            --d;
          }
        }
      }
      for (size_t k = 0; k < N; ++k) {
        int sid = ins.result_ssas[k];
        ssa_view[sid] = outs[k].get();
        ssa_owned[sid] = std::move(outs[k]);
      }
      continue;
    }
    auto result = std::make_unique<BufferImpl>();
    result->dims = ins.dims;
    result->element_type = ins.elem_type;
    result->device = device_handle;
    result->memory = memory_handle;
    switch (ins.kind) {
    case HostOp::Constant:
      result->data = ins.constant_data;
      break;
    case HostOp::BroadcastInDim:
      execBroadcastInDimF32(*ssa_view[ins.operand_ssa[0]], *result,
                            ins.broadcast_dimensions);
      break;
    case HostOp::Convert: {
      const BufferImpl &src = *ssa_view[ins.operand_ssa[0]];
      bool src_int = isIntegerLike(src.element_type) ||
                     src.element_type == PJRT_Buffer_Type_PRED;
      bool dst_int = isIntegerLike(result->element_type) ||
                     result->element_type == PJRT_Buffer_Type_PRED;
      // int↔int (incl. PRED) converts are exact bit operations; anything
      // involving a float keeps the double-routed path.
      if (src_int && dst_int)
        execConvertInt(src, *result);
      else
        execConvert(src, *result);
      break;
    }
    case HostOp::Reshape:
      result->data = ssa_view[ins.operand_ssa[0]]->data;
      break;
    case HostOp::Transpose:
      execTransposeF32(*ssa_view[ins.operand_ssa[0]], *result, ins.permutation);
      break;
    case HostOp::Slice:
      execSliceF32(*ssa_view[ins.operand_ssa[0]], *result,
                   ins.start_indices, ins.strides);
      break;
    case HostOp::ReduceAdd:
    case HostOp::ReduceMul:
    case HostOp::ReduceMax:
    case HostOp::ReduceMin: {
      const BufferImpl &in = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &init = *ssa_view[ins.operand_ssa[1]];
      if (result->element_type == PJRT_Buffer_Type_F32) {
        execReduceF32(in, init, *result, ins.reduce_dimensions, ins.kind);
      } else if (isIntegerLike(result->element_type) ||
                 result->element_type == PJRT_Buffer_Type_PRED) {
        // Native integer lanes: the f32 round-trip below would lose every
        // bit above 2^24.
        execReduceInt(in, init, *result, ins.reduce_dimensions, ins.kind);
      } else {
        BufferImpl in_f32 = convertToF32(in);
        BufferImpl init_f32 = convertToF32(init);
        BufferImpl res_f32;
        res_f32.dims = result->dims;
        res_f32.element_type = PJRT_Buffer_Type_F32;
        execReduceF32(in_f32, init_f32, res_f32, ins.reduce_dimensions,
                      ins.kind);
        convertFromF32(res_f32, *result);
      }
      break;
    }
    case HostOp::Iota:
      execIotaF32(*result, ins.iota_dimension);
      break;
    case HostOp::Concatenate: {
      std::vector<const BufferImpl *> inputs;
      inputs.reserve(ins.operand_ssa.size());
      for (int s : ins.operand_ssa) inputs.push_back(ssa_view[s]);
      execConcatenateF32(inputs, *result, ins.concat_dimension);
      break;
    }
    case HostOp::DotGeneral: {
      const BufferImpl &lhs = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &rhs = *ssa_view[ins.operand_ssa[1]];
      if (result->element_type == PJRT_Buffer_Type_F32) {
        execDotGeneralF32(lhs, rhs, *result,
                          ins.lhs_batching_dimensions,
                          ins.rhs_batching_dimensions,
                          ins.lhs_contracting_dimensions,
                          ins.rhs_contracting_dimensions);
      } else {
        // Convert to f32, run the fast path, convert back.
        BufferImpl lhs_f32 = convertToF32(lhs);
        BufferImpl rhs_f32 = convertToF32(rhs);
        BufferImpl res_f32;
        res_f32.dims = result->dims;
        res_f32.element_type = PJRT_Buffer_Type_F32;
        execDotGeneralF32(lhs_f32, rhs_f32, res_f32,
                          ins.lhs_batching_dimensions,
                          ins.rhs_batching_dimensions,
                          ins.lhs_contracting_dimensions,
                          ins.rhs_contracting_dimensions);
        convertFromF32(res_f32, *result);
      }
      break;
    }
    case HostOp::Pad:
      execPadF32(*ssa_view[ins.operand_ssa[0]],
                 *ssa_view[ins.operand_ssa[1]], *result,
                 ins.edge_padding_low);
      break;
    case HostOp::DynamicSlice: {
      std::vector<const BufferImpl *> starts;
      starts.reserve(ins.operand_ssa.size() - 1);
      for (size_t i = 1; i < ins.operand_ssa.size(); ++i)
        starts.push_back(ssa_view[ins.operand_ssa[i]]);
      execDynamicSliceF32(*ssa_view[ins.operand_ssa[0]], starts, *result,
                          ins.slice_sizes);
      break;
    }
    case HostOp::DynamicUpdateSlice: {
      std::vector<const BufferImpl *> starts;
      starts.reserve(ins.operand_ssa.size() - 2);
      for (size_t i = 2; i < ins.operand_ssa.size(); ++i)
        starts.push_back(ssa_view[ins.operand_ssa[i]]);
      execDynamicUpdateSliceF32(*ssa_view[ins.operand_ssa[0]],
                                *ssa_view[ins.operand_ssa[1]], starts, *result);
      break;
    }
    case HostOp::Gather:
      execGatherF32(*ssa_view[ins.operand_ssa[0]],
                    *ssa_view[ins.operand_ssa[1]], *result,
                    ins.offset_dims, ins.collapsed_slice_dims,
                    ins.start_index_map, ins.slice_sizes,
                    ins.index_vector_dim,
                    ins.operand_batching_dims,
                    ins.start_indices_batching_dims);
      break;
    case HostOp::SortAsc:
    case HostOp::SortDesc: {
      const BufferImpl &in = *ssa_view[ins.operand_ssa[0]];
      bool asc = (ins.kind == HostOp::SortAsc);
      if (result->element_type == PJRT_Buffer_Type_F32) {
        execSortF32(in, *result, ins.sort_dimension, asc);
      } else {
        // Sort doesn't introduce values, so f32-sort-then-back is exact
        // because the f32↔bf16/f16 mapping is monotonic.
        BufferImpl in_f32 = convertToF32(in);
        BufferImpl res_f32;
        res_f32.dims = result->dims;
        res_f32.element_type = PJRT_Buffer_Type_F32;
        execSortF32(in_f32, res_f32, ins.sort_dimension, asc);
        convertFromF32(res_f32, *result);
      }
      break;
    }
    case HostOp::SortByBody: {
      // Generic sort: run the body as a pairwise comparator. Slow O(n²
      // body invocations) for now — fine for the small tensors a host
      // interpreter handles.
      const BufferImpl &in = *ssa_view[ins.operand_ssa[0]];
      const auto &dims = in.dims;
      int64_t R = (int64_t)dims.size();
      int64_t axis = ins.sort_dimension;
      size_t bpe = elementBytes(in.element_type);
      result->data = in.data;
      uint8_t *p = result->data.data();
      // Stride product helpers (row-major).
      auto strideOf = [&](int64_t d) {
        size_t s = 1;
        for (int64_t i = d + 1; i < R; ++i) s *= (size_t)dims[i];
        return s;
      };
      size_t stride = strideOf(axis);
      size_t axis_len = (size_t)dims[axis];
      // Iterate over all (kept) prefixes: every combination of indices
      // for the non-axis dimensions. For each prefix, sort the axis_len
      // elements along `axis` using the body as comparator.
      std::vector<int64_t> kept_dims;
      for (int64_t i = 0; i < R; ++i)
        if (i != axis) kept_dims.push_back(dims[i]);
      size_t n_kept = 1;
      for (int64_t d : kept_dims) n_kept *= (size_t)d;
      // Helper: scratch buffer for a/b scalar inputs and PRED result.
      auto scalarBuf = [&]() {
        auto b = std::make_unique<BufferImpl>();
        b->dims = {};
        b->element_type = in.element_type;
        b->data.assign(bpe, 0);
        b->device = device_handle;
        b->memory = memory_handle;
        return b;
      };
      auto buf_a = scalarBuf();
      auto buf_b = scalarBuf();
      // Compute the base byte offset for each prefix (= flat index into
      // the axis-coordinate-0 slice). The base is the dot product of
      // out-axis indices with their corresponding strides.
      std::vector<int64_t> out_idx(kept_dims.size(), 0);
      for (size_t prefix = 0; prefix < n_kept; ++prefix) {
        size_t base = 0;
        {
          size_t s = 1;
          // Build base from out_idx walking from the last kept axis
          // backward, accumulating stride.
          size_t kept_pos = kept_dims.size();
          for (int64_t i = R - 1; i >= 0; --i) {
            if (i == axis) { s *= (size_t)dims[i]; continue; }
            --kept_pos;
            base += (size_t)out_idx[kept_pos] * s;
            s *= (size_t)dims[i];
          }
        }
        // Indirect sort via index array; the body comparator returns
        // PRED = "a sorts before b".
        std::vector<size_t> order(axis_len);
        for (size_t i = 0; i < axis_len; ++i) order[i] = i;
        size_t Kc = ins.while_body_captures.size();
        std::string cmpErr;
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) {
          std::memcpy(buf_a->data.data(), p + (base + a * stride) * bpe, bpe);
          std::memcpy(buf_b->data.data(), p + (base + b * stride) * bpe, bpe);
          std::vector<const BufferImpl *> bv(
              ins.body_program->num_ssa, nullptr);
          std::vector<std::unique_ptr<BufferImpl>> bo(
              ins.body_program->num_ssa);
          for (size_t k = 0; k < Kc; ++k)
            bv[k] = ssa_view[ins.while_body_captures[k]];
          bv[Kc + 0] = buf_a.get();
          bv[Kc + 1] = buf_b.get();
          if (std::string e = runProgram(*ins.body_program, bv, bo,
                                         device_handle, memory_handle);
              !e.empty()) {
            cmpErr = e;
            return false;
          }
          const BufferImpl &pred = *bv[ins.body_program->output_ssa[0]];
          return !pred.data.empty() && pred.data[0];
        });
        if (!cmpErr.empty()) return cmpErr;
        // Materialize sorted data into a temp, then copy back.
        std::vector<uint8_t> sorted_axis(axis_len * bpe);
        for (size_t i = 0; i < axis_len; ++i)
          std::memcpy(sorted_axis.data() + i * bpe,
                      p + (base + order[i] * stride) * bpe, bpe);
        for (size_t i = 0; i < axis_len; ++i)
          std::memcpy(p + (base + i * stride) * bpe,
                      sorted_axis.data() + i * bpe, bpe);
        // Increment out_idx (kept dims).
        if (!kept_dims.empty()) {
          int d = (int)kept_dims.size() - 1;
          while (d >= 0) {
            if (++out_idx[d] < kept_dims[d]) break;
            out_idx[d] = 0;
            --d;
          }
        }
      }
      break;
    }
    case HostOp::ScatterReplace:
    case HostOp::ScatterAdd: {
      const BufferImpl &in = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &si = *ssa_view[ins.operand_ssa[1]];
      const BufferImpl &up = *ssa_view[ins.operand_ssa[2]];
      bool acc = (ins.kind == HostOp::ScatterAdd);
      // execScatterF32 is dtype-aware (byte-wise overwrites, typed
      // accumulates), so every dtype takes the direct path — the old f32
      // round-trip corrupted unsigned values above 2^24.
      execScatterF32(in, si, up, *result, ins.update_window_dims,
                     ins.inserted_window_dims,
                     ins.scatter_dims_to_operand_dims,
                     ins.scatter_index_vector_dim,
                     ins.input_batching_dims,
                     ins.scatter_indices_batching_dims, acc);
      break;
    }
    case HostOp::ReduceWindowAdd:
    case HostOp::ReduceWindowMul:
    case HostOp::ReduceWindowMax:
    case HostOp::ReduceWindowMin: {
      const BufferImpl &in = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &init = *ssa_view[ins.operand_ssa[1]];
      if (result->element_type == PJRT_Buffer_Type_F32) {
        execReduceWindowF32(in, init, *result, ins.window_dimensions,
                            ins.window_strides, ins.window_padding_low,
                            ins.kind);
      } else if (isIntegerLike(result->element_type) ||
                 result->element_type == PJRT_Buffer_Type_PRED) {
        execReduceWindowInt(in, init, *result, ins.window_dimensions,
                            ins.window_strides, ins.window_padding_low,
                            ins.kind);
      } else {
        BufferImpl in_f32 = convertToF32(in);
        BufferImpl init_f32 = convertToF32(init);
        BufferImpl res_f32;
        res_f32.dims = result->dims;
        res_f32.element_type = PJRT_Buffer_Type_F32;
        execReduceWindowF32(in_f32, init_f32, res_f32, ins.window_dimensions,
                            ins.window_strides, ins.window_padding_low,
                            ins.kind);
        convertFromF32(res_f32, *result);
      }
      break;
    }
    case HostOp::Convolution: {
      const BufferImpl &lhs = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &rhs = *ssa_view[ins.operand_ssa[1]];
      if (result->element_type == PJRT_Buffer_Type_F32) {
        execConvolutionF32(lhs, rhs, *result,
                           ins.conv_input_batch_dim, ins.conv_input_feature_dim,
                           ins.conv_input_spatial_dims,
                           ins.conv_kernel_input_feature_dim,
                           ins.conv_kernel_output_feature_dim,
                           ins.conv_kernel_spatial_dims,
                           ins.conv_output_batch_dim,
                           ins.conv_output_feature_dim,
                           ins.conv_output_spatial_dims,
                           ins.window_strides, ins.conv_padding_low);
      } else {
        BufferImpl lhs_f32 = convertToF32(lhs);
        BufferImpl rhs_f32 = convertToF32(rhs);
        BufferImpl res_f32;
        res_f32.dims = result->dims;
        res_f32.element_type = PJRT_Buffer_Type_F32;
        execConvolutionF32(lhs_f32, rhs_f32, res_f32,
                           ins.conv_input_batch_dim, ins.conv_input_feature_dim,
                           ins.conv_input_spatial_dims,
                           ins.conv_kernel_input_feature_dim,
                           ins.conv_kernel_output_feature_dim,
                           ins.conv_kernel_spatial_dims,
                           ins.conv_output_batch_dim,
                           ins.conv_output_feature_dim,
                           ins.conv_output_spatial_dims,
                           ins.window_strides, ins.conv_padding_low);
        convertFromF32(res_f32, *result);
      }
      break;
    }
    case HostOp::Add:
    case HostOp::Multiply:
    case HostOp::Subtract:
    case HostOp::Divide:
    case HostOp::Maximum:
    case HostOp::Minimum:
    case HostOp::Power:
    case HostOp::Atan2:
    case HostOp::Remainder:
      // Fast path for f32; native typed kernels for integer dtypes (wrapping
      // semantics — the double path would lose precision above 2^53 and
      // invokes UB on signed overflow); generic path (double-routed) for
      // f16/bf16/f64 and for integer Power/Atan2. The validator enforces
      // operand and result share the same numeric type.
      if (result->element_type == PJRT_Buffer_Type_F32)
        execBinaryF32(*ssa_view[ins.operand_ssa[0]],
                      *ssa_view[ins.operand_ssa[1]], *result, ins.kind);
      else if (isIntegerLike(result->element_type) &&
               (ins.kind == HostOp::Add || ins.kind == HostOp::Subtract ||
                ins.kind == HostOp::Multiply || ins.kind == HostOp::Divide ||
                ins.kind == HostOp::Remainder || ins.kind == HostOp::Maximum ||
                ins.kind == HostOp::Minimum))
        execBinaryInt(*ssa_view[ins.operand_ssa[0]],
                      *ssa_view[ins.operand_ssa[1]], *result, ins.kind);
      else
        execBinaryFloat(*ssa_view[ins.operand_ssa[0]],
                        *ssa_view[ins.operand_ssa[1]], *result, ins.kind);
      break;
    case HostOp::ShiftLeft:
    case HostOp::ShiftRightArithmetic:
    case HostOp::ShiftRightLogical: {
      const BufferImpl &a = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &b = *ssa_view[ins.operand_ssa[1]];
      size_t n = elementCount(result->dims);
      size_t bpe = elementBytes(result->element_type);
      result->data.assign(n * bpe, 0);
      PJRT_Buffer_Type t = result->element_type;
      bool is_signed = (t == PJRT_Buffer_Type_S8 || t == PJRT_Buffer_Type_S16 ||
                        t == PJRT_Buffer_Type_S32 || t == PJRT_Buffer_Type_S64);
      auto loadInt = [&](const uint8_t *p, size_t i) -> uint64_t {
        switch (bpe) {
          case 1: return p[i];
          case 2: return reinterpret_cast<const uint16_t *>(p)[i];
          case 4: return reinterpret_cast<const uint32_t *>(p)[i];
          default: return reinterpret_cast<const uint64_t *>(p)[i];
        }
      };
      auto storeInt = [&](uint8_t *p, size_t i, uint64_t v) {
        switch (bpe) {
          case 1: p[i] = (uint8_t)v; return;
          case 2: reinterpret_cast<uint16_t *>(p)[i] = (uint16_t)v; return;
          case 4: reinterpret_cast<uint32_t *>(p)[i] = (uint32_t)v; return;
          default: reinterpret_cast<uint64_t *>(p)[i] = v; return;
        }
      };
      int width = (int)(bpe * 8);
      uint64_t mask = (width == 64) ? ~0ULL : ((1ULL << width) - 1);
      for (size_t i = 0; i < n; ++i) {
        uint64_t lhs = loadInt(a.data.data(), i);
        // The shift count is signed: sign-extend it from `width` bits and
        // validate the FULL count before shifting. Out-of-range counts
        // (negative or >= width) follow XLA and the generic prelude
        // (sh_shli / sh_shrli / sh_shrai): shl and shrl give 0, shra gives
        // the sign of the left operand. The old code masked the count with
        // & 63 first, so a count of 64 became a shift by 0 and negative
        // counts wrapped into range — silently wrong results.
        uint64_t sign_bit = 1ULL << (width - 1);
        int64_t cnt =
            (int64_t)((loadInt(b.data.data(), i) ^ sign_bit) - sign_bit);
        uint64_t out;
        if (cnt < 0 || cnt >= width) {
          if (ins.kind == HostOp::ShiftRightArithmetic) {
            int64_t s = is_signed ? (int64_t)((lhs ^ sign_bit) - sign_bit)
                                  : (int64_t)(lhs & mask);
            out = (uint64_t)(s < 0 ? -1 : 0);
          } else {
            out = 0;
          }
        } else if (ins.kind == HostOp::ShiftLeft) {
          out = lhs << (uint64_t)cnt;
        } else if (ins.kind == HostOp::ShiftRightLogical) {
          // Zero-extend to width before shifting.
          lhs &= mask;
          out = lhs >> (uint64_t)cnt;
        } else {
          // Arithmetic: sign-extend to int64 first, then >> (implementation-
          // defined on signed in C, but on common platforms is arithmetic).
          int64_t s;
          if (is_signed) {
            s = (int64_t)((lhs ^ sign_bit) - sign_bit);
          } else {
            s = (int64_t)(lhs & mask);
          }
          s >>= cnt;
          out = (uint64_t)s;
        }
        storeInt(result->data.data(), i, out & mask);
      }
      break;
    }
    case HostOp::Negate:
    case HostOp::Abs:
    case HostOp::Exponential:
    case HostOp::Log:
    case HostOp::Tanh:
    case HostOp::Rsqrt:
    case HostOp::Sqrt:
    case HostOp::Sign:
    case HostOp::Floor:
    case HostOp::Ceil:
    case HostOp::Sine:
    case HostOp::Cosine:
    case HostOp::Logistic:
    case HostOp::Cosh:
    case HostOp::Sinh:
    case HostOp::Expm1:
    case HostOp::Log1p:
    case HostOp::Erf:
    case HostOp::RoundNearestEven:
    case HostOp::RoundNearestAfz:
      if (result->element_type == PJRT_Buffer_Type_F32)
        execUnaryF32(*ssa_view[ins.operand_ssa[0]], *result, ins.kind);
      else if (isIntegerLike(result->element_type) &&
               (ins.kind == HostOp::Negate || ins.kind == HostOp::Abs ||
                ins.kind == HostOp::Sign))
        execUnaryInt(*ssa_view[ins.operand_ssa[0]], *result, ins.kind);
      else
        execUnaryFloat(*ssa_view[ins.operand_ssa[0]], *result, ins.kind);
      break;
    case HostOp::Reverse: {
      // Layout-only: walk output indices, project each through "flip along
      // reverse_dimensions" to an input index, byte-copy.
      const BufferImpl &input = *ssa_view[ins.operand_ssa[0]];
      const auto &dims = input.dims;
      size_t n = elementCount(dims);
      size_t bpe = elementBytes(result->element_type);
      result->data.assign(n * bpe, 0);
      const uint8_t *pi = input.data.data();
      uint8_t *po = result->data.data();
      std::vector<bool> is_rev(dims.size(), false);
      for (int64_t d : ins.reverse_dimensions) is_rev[d] = true;
      int64_t R = (int64_t)dims.size();
      std::vector<int64_t> idx(R, 0);
      for (size_t flat_out = 0; flat_out < n; ++flat_out) {
        size_t flat_in = 0;
        for (int64_t j = 0; j < R; ++j) {
          int64_t v = is_rev[j] ? (dims[j] - 1 - idx[j]) : idx[j];
          flat_in = flat_in * dims[j] + v;
        }
        std::memcpy(po + flat_out * bpe, pi + flat_in * bpe, bpe);
        for (int d = R - 1; d >= 0; --d) {
          if (++idx[d] < dims[d]) break;
          idx[d] = 0;
        }
      }
      break;
    }
    case HostOp::Select: {
      const BufferImpl &pred = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &tv = *ssa_view[ins.operand_ssa[1]];
      const BufferImpl &fv = *ssa_view[ins.operand_ssa[2]];
      execSelectF32(pred, tv, fv, *result);
      break;
    }
    case HostOp::Clamp: {
      const BufferImpl &lo = *ssa_view[ins.operand_ssa[0]];
      const BufferImpl &xv = *ssa_view[ins.operand_ssa[1]];
      const BufferImpl &hi = *ssa_view[ins.operand_ssa[2]];
      size_t n = elementCount(result->dims);
      size_t bpe = elementBytes(result->element_type);
      result->data.assign(n * bpe, 0);
      bool lo_scalar = lo.dims.empty();
      bool hi_scalar = hi.dims.empty();
      if (isIntegerLike(result->element_type)) {
        // Integer clamp: compare natively to avoid double round-trip
        // precision loss above 2^53.
        PJRT_Buffer_Type t = result->element_type;
        bool is_signed = (t == PJRT_Buffer_Type_S8 || t == PJRT_Buffer_Type_S16 ||
                          t == PJRT_Buffer_Type_S32 || t == PJRT_Buffer_Type_S64);
        for (size_t i = 0; i < n; ++i) {
          uint64_t lov = readIntBits(lo.data.data(), lo_scalar ? 0 : i, lo.element_type);
          uint64_t hiv = readIntBits(hi.data.data(), hi_scalar ? 0 : i, hi.element_type);
          uint64_t v   = readIntBits(xv.data.data(), i, xv.element_type);
          // Sequential min(max(x, lo), hi), matching the float path below.
          // Computing both comparisons before updating v would give the
          // wrong result for reversed bounds (x=-1, lo=10, hi=0 → 10
          // instead of 0).
          if (is_signed) {
            if ((int64_t)v < (int64_t)lov) v = lov;
            if ((int64_t)v > (int64_t)hiv) v = hiv;
          } else {
            if (v < lov) v = lov;
            if (v > hiv) v = hiv;
          }
          writeIntBits(result->data.data(), i, v, t);
        }
      } else {
        for (size_t i = 0; i < n; ++i) {
          double lov = readAsDouble(lo.data.data(), lo_scalar ? 0 : i,
                                    lo.element_type);
          double hiv = readAsDouble(hi.data.data(), hi_scalar ? 0 : i,
                                    hi.element_type);
          double v   = readAsDouble(xv.data.data(), i, xv.element_type);
          if (v < lov) v = lov;
          if (v > hiv) v = hiv;
          writeFromDouble(result->data.data(), i, v, result->element_type);
        }
      }
      break;
    }
    case HostOp::CompareEq:
    case HostOp::CompareNe:
    case HostOp::CompareLt:
    case HostOp::CompareLe:
    case HostOp::CompareGt:
    case HostOp::CompareGe:
      // Integer operands compare natively (full ui64 range); floats go
      // through readAsDouble so f16/bf16/f64 match f32 behavior.
      if (isIntegerLike(ssa_view[ins.operand_ssa[0]]->element_type))
        execCompareInt(*ssa_view[ins.operand_ssa[0]],
                       *ssa_view[ins.operand_ssa[1]], *result, ins.kind);
      else
        execCompareF32(*ssa_view[ins.operand_ssa[0]],
                       *ssa_view[ins.operand_ssa[1]], *result, ins.kind);
      break;
    case HostOp::And:
    case HostOp::Or:
    case HostOp::Xor:
      execBinaryPred(*ssa_view[ins.operand_ssa[0]],
                     *ssa_view[ins.operand_ssa[1]], *result, ins.kind);
      break;
    case HostOp::Not:
      execNotPred(*ssa_view[ins.operand_ssa[0]], *result);
      break;
    case HostOp::IsFinite: {
      const BufferImpl &a = *ssa_view[ins.operand_ssa[0]];
      size_t n = elementCount(a.dims);
      result->data.assign(n, 0);
      const float *pa = reinterpret_cast<const float *>(a.data.data());
      uint8_t *po = result->data.data();
      for (size_t i = 0; i < n; ++i) po[i] = std::isfinite(pa[i]) ? 1 : 0;
      break;
    }
    case HostOp::BitcastConvert: {
      // Bytes are unchanged; just reinterpret as the result dtype.
      result->data = ssa_view[ins.operand_ssa[0]]->data;
      break;
    }
    case HostOp::While:
    case HostOp::Case:
    case HostOp::ReduceVariadic:
    case HostOp::SortVariadic:
      // Handled before the switch via the early `continue`; these arms are
      // present to keep -Wswitch happy.
      break;
    }
    ssa_view[ins.result_ssa] = result.get();
    ssa_owned[ins.result_ssa] = std::move(result);
  }
  return "";
}

/// Validate a client buffer against the compiled program's declared input
/// type/shape. Without this a mismatched buffer is silently reinterpreted
/// (wrong dtype) or read out of bounds (too-small shape). Returns "" when
/// the buffer matches (or the program declares no type/shape for slot i),
/// else a human-readable mismatch description. Used by both the host
/// interpreter and the simulator execute paths.
static std::string executeInputMismatch(const BufferImpl &src,
                                        const ExecutableImpl &exe, size_t i) {
  if (i >= exe.input_types.size() || i >= exe.input_dims.size())
    return "";
  if (src.element_type == exe.input_types[i] && src.dims == exe.input_dims[i])
    return "";
  std::string got_dims, want_dims;
  for (int64_t d : src.dims) got_dims += std::to_string(d) + "x";
  for (int64_t d : exe.input_dims[i]) want_dims += std::to_string(d) + "x";
  return "Execute input " + std::to_string(i) + " type/shape mismatch: " +
         "program expects dtype " + std::to_string((int)exe.input_types[i]) +
         " shape [" + want_dims + "], got dtype " +
         std::to_string((int)src.element_type) + " shape [" + got_dims + "]";
}

PJRT_Error *
pjrt_loaded_executable_execute(PJRT_LoadedExecutable_Execute_Args *args) {
  TRACE("LoadedExecutable_Execute");
  CHECK_ARGS(args);
  auto *loaded = getImpl<LoadedExecutableImpl>(args->executable->impl);
  if (loaded->deleted.load())
    return makeError(PJRT_Error_Code_FAILED_PRECONDITION,
                     "Execute on a deleted LoadedExecutable");
  const ExecutableImpl &exe = *loaded->executable;

  size_t num_devices = args->num_devices;
  size_t num_args = args->num_args;
  if (num_devices != 1)
    return makeError(PJRT_Error_Code_UNIMPLEMENTED,
                     "multi-device Execute not supported (v1, C6)");
  if (num_args != exe.input_dims.size())
    return makeError(PJRT_Error_Code_INVALID_ARGUMENT,
                     "Execute num_args mismatch: program expects " +
                         std::to_string(exe.input_dims.size()) + ", got " +
                         std::to_string(num_args));

  PJRT_Buffer *const *in = args->argument_lists[0];
  PJRT_Buffer **out = args->output_lists[0];

  PJRT_Device *device_handle =
      loaded->devices.empty() ? nullptr : loaded->devices[0];
  PJRT_Memory *memory_handle = nullptr;
  if (device_handle)
    memory_handle = getImpl<DeviceImpl>(device_handle->impl)->default_memory;

  // Simulator backend: send each input buffer's bytes through the
  // sim_artifact, then unpack outputs into fresh PJRT_Buffers.
  if (loaded->simulator_backend) {
    std::vector<std::vector<uint8_t>> in_bytes(num_args);
    for (size_t i = 0; i < num_args; ++i) {
      auto *src = getImpl<BufferImpl>(in[i]->impl);
      if (src->deleted)
        return makeError(PJRT_Error_Code_FAILED_PRECONDITION,
                         "Execute on a deleted input buffer");
      // Same dtype/shape validation as the host path: the simulator
      // stages these bytes as the artifact's input files, so a mismatched
      // buffer would be silently reinterpreted or read out of bounds.
      if (std::string m = executeInputMismatch(*src, exe, i); !m.empty())
        return makeError(PJRT_Error_Code_INVALID_ARGUMENT, m);
      in_bytes[i] = src->data;
    }
    std::vector<std::vector<uint8_t>> out_bytes;
    std::string err = cerebrasstablehlo::simulator::execute(
        loaded->sim_artifact, in_bytes, out_bytes);
    if (!err.empty())
      return makeError(PJRT_Error_Code_UNKNOWN, err);
    for (size_t i = 0; i < out_bytes.size(); ++i) {
      auto *clone = new BufferImpl();
      clone->dims = loaded->executable->output_dims[i];
      clone->element_type = loaded->executable->output_types[i];
      clone->data = std::move(out_bytes[i]);
      clone->device = device_handle;
      clone->memory = memory_handle;
      out[i] = new PJRT_Buffer{clone};
    }
    if (args->device_complete_events)
      args->device_complete_events[0] = makeReadyEvent();
    return nullptr;
  }

  std::vector<const BufferImpl *> ssa_view(exe.program.num_ssa, nullptr);
  std::vector<std::unique_ptr<BufferImpl>> ssa_owned(exe.program.num_ssa);
  for (size_t i = 0; i < num_args; ++i) {
    auto *src = getImpl<BufferImpl>(in[i]->impl);
    if (src->deleted)
      return makeError(PJRT_Error_Code_FAILED_PRECONDITION,
                       "Execute on a deleted input buffer");
    // Validate the client buffer against the compiled program's declared
    // input type/shape (shared with the simulator path).
    if (std::string m = executeInputMismatch(*src, exe, i); !m.empty())
      return makeError(PJRT_Error_Code_INVALID_ARGUMENT, m);
    ssa_view[i] = src;
  }

  if (std::string runErr = runProgram(exe.program, ssa_view, ssa_owned,
                                      device_handle, memory_handle);
      !runErr.empty())
    return makeError(PJRT_Error_Code_RESOURCE_EXHAUSTED, runErr);

  for (size_t i = 0; i < exe.program.output_ssa.size(); ++i) {
    int idx = exe.program.output_ssa[i];
    const BufferImpl &src = *ssa_view[idx];
    auto *clone = new BufferImpl();
    clone->dims = src.dims;
    clone->element_type = src.element_type;
    clone->data = src.data;
    clone->device = src.device;
    clone->memory = src.memory;
    out[i] = new PJRT_Buffer{clone};
  }

  if (args->device_complete_events)
    args->device_complete_events[0] = makeReadyEvent();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// API vtable
//===----------------------------------------------------------------------===//

// Generic UNIMPLEMENTED stubs for vtable entries we don't implement. Each
// traces a synthetic name (the field it was wired to) and returns an
// UNIMPLEMENTED error so JAX surfaces it rather than segfaulting on a NULL
// pointer.
#define UNIMP_STUB(field)                                                       \
  PJRT_Error *unimp_##field(void *) {                                           \
    traceFn(#field " [UNIMP]");                                                 \
    return makeError(PJRT_Error_Code_UNIMPLEMENTED,                             \
                     "PJRT entry point '" #field "' is not implemented");      \
  }
UNIMP_STUB(Client_UpdateGlobalProcessInfo)
UNIMP_STUB(Client_DmaMap)
UNIMP_STUB(Client_DmaUnmap)
UNIMP_STUB(Client_CreateViewOfDeviceBuffer)
UNIMP_STUB(Client_CreateBuffersForAsyncHostToDevice)
UNIMP_STUB(Client_CreateUninitializedBuffer)
UNIMP_STUB(Client_CreateAliasBuffer)
UNIMP_STUB(Client_FulfillAliasBuffer)
UNIMP_STUB(Client_CreateErrorBuffer)
UNIMP_STUB(Executable_GetCompileOptions)
UNIMP_STUB(Executable_GetCompiledMemoryStats)
UNIMP_STUB(Executable_OutputMemoryKinds)
UNIMP_STUB(Executable_OptimizedProgram)
UNIMP_STUB(Executable_GetCostAnalysis)
UNIMP_STUB(Executable_OutputDimensions)
UNIMP_STUB(Executable_OutputElementTypes)
UNIMP_STUB(Executable_Serialize)
UNIMP_STUB(Buffer_CopyToDevice)
UNIMP_STUB(Buffer_GetMemoryLayout)
UNIMP_STUB(Buffer_CopyToMemory)
UNIMP_STUB(Buffer_CopyRawToHost)
UNIMP_STUB(Buffer_CopyRawToHostFuture)
UNIMP_STUB(Buffer_DonateWithControlDependency)
UNIMP_STUB(Executable_DeserializeAndLoad)
UNIMP_STUB(ExecuteContext_Create)
UNIMP_STUB(ExecuteContext_Destroy)
UNIMP_STUB(Device_PoisonExecution)
UNIMP_STUB(Device_CreateAsyncTrackingEvent)
UNIMP_STUB(AsyncTrackingEvent_Destroy)
UNIMP_STUB(TopologyDescription_Create)
UNIMP_STUB(TopologyDescription_Destroy)
UNIMP_STUB(TopologyDescription_Deserialize)
UNIMP_STUB(Compile)
UNIMP_STUB(CopyToDeviceStream_Destroy)
UNIMP_STUB(CopyToDeviceStream_AddChunk)
UNIMP_STUB(CopyToDeviceStream_TotalBytes)
UNIMP_STUB(CopyToDeviceStream_GranuleSize)
UNIMP_STUB(CopyToDeviceStream_CurrentBytes)
UNIMP_STUB(AsyncHostToDeviceTransferManager_Destroy)
UNIMP_STUB(AsyncHostToDeviceTransferManager_TransferData)
UNIMP_STUB(AsyncHostToDeviceTransferManager_RetrieveBuffer)
UNIMP_STUB(AsyncHostToDeviceTransferManager_Device)
UNIMP_STUB(AsyncHostToDeviceTransferManager_BufferCount)
UNIMP_STUB(AsyncHostToDeviceTransferManager_BufferSize)
UNIMP_STUB(AsyncHostToDeviceTransferManager_SetBufferError)
UNIMP_STUB(AsyncHostToDeviceTransferManager_AddMetadata)
UNIMP_STUB(AsyncHostToDeviceTransferManager_TransferLiteral)
UNIMP_STUB(Event_Create)
UNIMP_STUB(Event_Set)
#undef UNIMP_STUB

PJRT_Api BuildApi() {
  PJRT_Api api{};
  api.struct_size = PJRT_Api_STRUCT_SIZE;
  api.extension_start = nullptr;

  api.pjrt_api_version.struct_size = PJRT_Api_Version_STRUCT_SIZE;
  api.pjrt_api_version.major_version = PJRT_API_MAJOR;
  api.pjrt_api_version.minor_version = PJRT_API_MINOR;

  api.PJRT_Error_Destroy = pjrt_error_destroy;
  api.PJRT_Error_Message = pjrt_error_message;
  api.PJRT_Error_GetCode = pjrt_error_get_code;

  api.PJRT_Plugin_Initialize = pjrt_plugin_initialize;
  api.PJRT_Plugin_Attributes = pjrt_plugin_attributes;

  api.PJRT_Client_Create = pjrt_client_create;
  api.PJRT_Client_Destroy = pjrt_client_destroy;
  api.PJRT_Client_PlatformName = pjrt_client_platform_name;
  api.PJRT_Client_PlatformVersion = pjrt_client_platform_version;
  api.PJRT_Client_ProcessIndex = pjrt_client_process_index;
  api.PJRT_Client_Devices = pjrt_client_devices;
  api.PJRT_Client_AddressableDevices = pjrt_client_addressable_devices;
  api.PJRT_Client_AddressableMemories = pjrt_client_addressable_memories;
  api.PJRT_Client_LookupDevice = pjrt_client_lookup_device;
  api.PJRT_Client_LookupAddressableDevice = pjrt_client_lookup_addressable_device;
  api.PJRT_Client_DefaultDeviceAssignment = pjrt_client_default_device_assignment;
  api.PJRT_Client_Compile = pjrt_client_compile;
  api.PJRT_Client_BufferFromHostBuffer = pjrt_client_buffer_from_host_buffer;

  api.PJRT_Device_GetDescription = pjrt_device_get_description;
  api.PJRT_Device_IsAddressable = pjrt_device_is_addressable;
  api.PJRT_Device_LocalHardwareId = pjrt_device_local_hardware_id;
  api.PJRT_Device_AddressableMemories = pjrt_device_addressable_memories;
  api.PJRT_Device_DefaultMemory = pjrt_device_default_memory;
  api.PJRT_Device_MemoryStats = pjrt_device_memory_stats;

  api.PJRT_DeviceDescription_Id = pjrt_device_description_id;
  api.PJRT_DeviceDescription_ProcessIndex = pjrt_device_description_process_index;
  api.PJRT_DeviceDescription_Attributes = pjrt_device_description_attributes;
  api.PJRT_DeviceDescription_Kind = pjrt_device_description_kind;
  api.PJRT_DeviceDescription_DebugString = pjrt_device_description_debug_string;
  api.PJRT_DeviceDescription_ToString = pjrt_device_description_to_string;

  api.PJRT_Memory_Id = pjrt_memory_id;
  api.PJRT_Memory_Kind = pjrt_memory_kind;
  api.PJRT_Memory_Kind_Id = pjrt_memory_kind_id;
  api.PJRT_Memory_DebugString = pjrt_memory_debug_string;
  api.PJRT_Memory_ToString = pjrt_memory_to_string;
  api.PJRT_Memory_AddressableByDevices = pjrt_memory_addressable_by_devices;

  api.PJRT_Client_TopologyDescription = pjrt_client_topology_description;
  api.PJRT_TopologyDescription_PlatformName = pjrt_topology_description_platform_name;
  api.PJRT_TopologyDescription_PlatformVersion = pjrt_topology_description_platform_version;
  api.PJRT_TopologyDescription_GetDeviceDescriptions =
      pjrt_topology_description_get_device_descriptions;
  api.PJRT_TopologyDescription_Attributes = pjrt_topology_description_attributes;
  api.PJRT_TopologyDescription_Serialize = pjrt_topology_description_serialize;

  api.PJRT_Event_Destroy = pjrt_event_destroy;
  api.PJRT_Event_IsReady = pjrt_event_is_ready;
  api.PJRT_Event_Error = pjrt_event_error;
  api.PJRT_Event_Await = pjrt_event_await;
  api.PJRT_Event_OnReady = pjrt_event_on_ready;

  api.PJRT_Buffer_Destroy = pjrt_buffer_destroy;
  api.PJRT_Buffer_Delete = pjrt_buffer_delete;
  api.PJRT_Buffer_IsDeleted = pjrt_buffer_is_deleted;
  api.PJRT_Buffer_ElementType = pjrt_buffer_element_type;
  api.PJRT_Buffer_Dimensions = pjrt_buffer_dimensions;
  api.PJRT_Buffer_UnpaddedDimensions = pjrt_buffer_unpadded_dimensions;
  api.PJRT_Buffer_DynamicDimensionIndices = pjrt_buffer_dynamic_dimension_indices;
  api.PJRT_Buffer_OnDeviceSizeInBytes = pjrt_buffer_on_device_size_in_bytes;
  api.PJRT_Buffer_Device = pjrt_buffer_device;
  api.PJRT_Buffer_Memory = pjrt_buffer_memory;
  api.PJRT_Buffer_IsOnCpu = pjrt_buffer_is_on_cpu;
  api.PJRT_Buffer_ReadyEvent = pjrt_buffer_ready_event;
  api.PJRT_Buffer_ToHostBuffer = pjrt_buffer_to_host_buffer;
  api.PJRT_Buffer_IncreaseExternalReferenceCount =
      pjrt_buffer_increase_external_reference_count;
  api.PJRT_Buffer_DecreaseExternalReferenceCount =
      pjrt_buffer_decrease_external_reference_count;
  api.PJRT_Buffer_OpaqueDeviceMemoryDataPointer =
      pjrt_buffer_opaque_device_memory_data_pointer;
  api.PJRT_Buffer_UnsafePointer = pjrt_buffer_unsafe_pointer;

  api.PJRT_Executable_Destroy = pjrt_executable_destroy;
  api.PJRT_Executable_Name = pjrt_executable_name;
  api.PJRT_Executable_NumReplicas = pjrt_executable_num_replicas;
  api.PJRT_Executable_NumPartitions = pjrt_executable_num_partitions;
  api.PJRT_Executable_NumOutputs = pjrt_executable_num_outputs;
  api.PJRT_Executable_SizeOfGeneratedCodeInBytes =
      pjrt_executable_size_of_generated_code;
  api.PJRT_Executable_Fingerprint = pjrt_executable_fingerprint;

  api.PJRT_LoadedExecutable_Destroy = pjrt_loaded_executable_destroy;
  api.PJRT_LoadedExecutable_Delete = pjrt_loaded_executable_delete;
  api.PJRT_LoadedExecutable_IsDeleted = pjrt_loaded_executable_is_deleted;
  api.PJRT_LoadedExecutable_GetExecutable = pjrt_loaded_executable_get_executable;
  api.PJRT_LoadedExecutable_AddressableDevices =
      pjrt_loaded_executable_addressable_devices;
  api.PJRT_LoadedExecutable_Execute = pjrt_loaded_executable_execute;
  api.PJRT_LoadedExecutable_Fingerprint = pjrt_loaded_executable_fingerprint;
  api.PJRT_LoadedExecutable_GetDeviceAssignment =
      pjrt_loaded_executable_get_device_assignment;

  // UNIMPLEMENTED stubs for the long tail of entry points we don't service.
  // These let JAX surface a real error message rather than segfaulting on a
  // NULL function pointer. Casts are needed because each Args struct has its
  // own type.
#define ASSIGN_UNIMP(field) \
  api.PJRT_##field = reinterpret_cast<decltype(api.PJRT_##field)>(&unimp_##field)
  ASSIGN_UNIMP(Client_UpdateGlobalProcessInfo);
  ASSIGN_UNIMP(Client_DmaMap);
  ASSIGN_UNIMP(Client_DmaUnmap);
  ASSIGN_UNIMP(Client_CreateViewOfDeviceBuffer);
  ASSIGN_UNIMP(Client_CreateBuffersForAsyncHostToDevice);
  ASSIGN_UNIMP(Client_CreateUninitializedBuffer);
  ASSIGN_UNIMP(Client_CreateAliasBuffer);
  ASSIGN_UNIMP(Client_FulfillAliasBuffer);
  ASSIGN_UNIMP(Client_CreateErrorBuffer);
  ASSIGN_UNIMP(Executable_GetCompileOptions);
  ASSIGN_UNIMP(Executable_GetCompiledMemoryStats);
  ASSIGN_UNIMP(Executable_OutputMemoryKinds);
  ASSIGN_UNIMP(Executable_OptimizedProgram);
  ASSIGN_UNIMP(Executable_GetCostAnalysis);
  ASSIGN_UNIMP(Executable_OutputDimensions);
  ASSIGN_UNIMP(Executable_OutputElementTypes);
  ASSIGN_UNIMP(Executable_Serialize);
  ASSIGN_UNIMP(Buffer_CopyToDevice);
  ASSIGN_UNIMP(Buffer_GetMemoryLayout);
  ASSIGN_UNIMP(Buffer_CopyToMemory);
  ASSIGN_UNIMP(Buffer_CopyRawToHost);
  ASSIGN_UNIMP(Buffer_CopyRawToHostFuture);
  ASSIGN_UNIMP(Buffer_DonateWithControlDependency);
  ASSIGN_UNIMP(Executable_DeserializeAndLoad);
  ASSIGN_UNIMP(ExecuteContext_Create);
  ASSIGN_UNIMP(ExecuteContext_Destroy);
  ASSIGN_UNIMP(Device_PoisonExecution);
  ASSIGN_UNIMP(Device_CreateAsyncTrackingEvent);
  ASSIGN_UNIMP(AsyncTrackingEvent_Destroy);
  ASSIGN_UNIMP(TopologyDescription_Create);
  ASSIGN_UNIMP(TopologyDescription_Destroy);
  ASSIGN_UNIMP(TopologyDescription_Deserialize);
  ASSIGN_UNIMP(Compile);
  ASSIGN_UNIMP(CopyToDeviceStream_Destroy);
  ASSIGN_UNIMP(CopyToDeviceStream_AddChunk);
  ASSIGN_UNIMP(CopyToDeviceStream_TotalBytes);
  ASSIGN_UNIMP(CopyToDeviceStream_GranuleSize);
  ASSIGN_UNIMP(CopyToDeviceStream_CurrentBytes);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_Destroy);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_TransferData);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_RetrieveBuffer);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_Device);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_BufferCount);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_BufferSize);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_SetBufferError);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_AddMetadata);
  ASSIGN_UNIMP(AsyncHostToDeviceTransferManager_TransferLiteral);
  ASSIGN_UNIMP(Event_Create);
  ASSIGN_UNIMP(Event_Set);
#undef ASSIGN_UNIMP
  return api;
}

const PJRT_Api &GetStaticApi() {
  static PJRT_Api api = BuildApi();
  return api;
}

} // namespace

//===----------------------------------------------------------------------===//
// Entry point — JAX dlsyms "GetPjrtApi" after dlopen'ing the plugin.
//===----------------------------------------------------------------------===//

extern "C" {

__attribute__((visibility("default")))
const PJRT_Api *GetPjrtApi() {
  return &GetStaticApi();
}

} // extern "C"
