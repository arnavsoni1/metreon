#ifndef METREON_TPU_PROFILES_TD
#define METREON_TPU_PROFILES_TD

include "MetreonHardwareProfiles.td"

// Build-time TPU verification profiles and Mosaic ABI schema exported as JSON.
// Contexts and loop evidence remain compile-time metadata and never materialize
// as runtime SSA values, kernel arguments, or memory payloads.

def Metreon_TpuVectorCompute : MetreonGrantProfile<"vector_compute",
    ["element_type"],
    "Authorize VPU elementwise, reduction, and layout ops for the element type.">;
def Metreon_TpuVmemAccess : MetreonGrantProfile<"tpu_vmem", [],
    "Authorize direct vector or tile loads and stores within on-chip VMEM.">;
def Metreon_TpuSmemAccess : MetreonGrantProfile<"tpu_smem", [],
    "Authorize scalar loads and stores within on-chip SMEM.">;
def Metreon_TpuVmemBudget : MetreonGrantProfile<"vmem_budget", ["bytes"],
    "Declare a compile-time peak VMEM scratchpad footprint ceiling in bytes.">;
def Metreon_TpuSmemBudget : MetreonGrantProfile<"smem_budget", ["bytes"],
    "Declare a compile-time peak SMEM scratchpad footprint ceiling in bytes.">;

class MetreonTpuLoopEvidenceProfile<string name, string domain, int arityCount,
                                    list<MetreonGrantProfile> grants> {
  string context_name = name;
  string execution_domain = domain;
  int arity = arityCount;
  list<MetreonGrantProfile> supported_grants = grants;
  bit runtime_materializable = 0;
  bit grants_execution_authority = 0;
  assert !ne(name, ""), "a TPU loop evidence profile must have a name";
  assert !eq(arityCount, 0),
      "loop evidence contexts cannot declare generic parameters";
  assert !empty(grants),
      "loop evidence contexts cannot grant execution capabilities";
}

def Metreon_TpuLoopEvidence
    : MetreonTpuLoopEvidenceProfile<"Tpu::Loop", "Tpu", 0, []>;

def Metreon_TpuVectorUnit : MetreonContextProfile<
    "Tpu::VectorUnit", [],
    [Metreon_DmaCopy, Metreon_AwaitCompletion, Metreon_TpuVectorCompute,
     Metreon_TpuVmemAccess, Metreon_TpuSmemAccess, Metreon_SemaphoreSignal], 0> {
  string core_type = "tc";
  bit mxu_eligible = 0;
  bit gpu_eligible = 0;
  list<string> dereferenceable_memory_spaces = ["vmem", "smem", "cmem"];
  list<string> dma_only_memory_spaces = ["hbm", "remote_hbm"];
  string lowering_domain = "mosaic_tpu_vpu";
}

def Metreon_TpuCoreGroup : MetreonContextProfile<
    "Tpu::CoreGroup", [],
    [Metreon_DmaCopy, Metreon_AwaitCompletion, Metreon_SemaphoreSignal], 0> {
  string core_type = "tc";
  bit gpu_eligible = 0;
  list<string> dereferenceable_memory_spaces = ["vmem", "smem", "cmem"];
  list<string> dma_only_memory_spaces = ["hbm", "remote_hbm"];
  string lowering_domain = "mosaic_tpu_megacore";
}

def Metreon_TpuChip : MetreonContextProfile<
    "Tpu::Chip", [],
    [Metreon_DmaCopy, Metreon_AwaitCompletion, Metreon_SemaphoreSignal], 0> {
  string core_type = "tc";
  bit gpu_eligible = 0;
  list<string> dereferenceable_memory_spaces = ["vmem", "smem", "cmem"];
  list<string> dma_only_memory_spaces = ["hbm", "remote_hbm"];
  string lowering_domain = "mosaic_tpu_ici";
}

class MetreonTpuTargetProfile<string id, string targetName, int vmemBytes,
    int smemBytes, int tileSublanes, int tileLanes, list<string> mxuDtypes,
    int minPingPongCapacity, bit allowDirectHbmAccess,
    string mosaicSchemaVersion> {
  string profile_id = id;
  string target_name = targetName;
  int vmem_bytes = vmemBytes;
  int smem_bytes = smemBytes;
  int tile_sublanes = tileSublanes;
  int tile_lanes = tileLanes;
  list<string> mxu_dtypes = mxuDtypes;
  int min_ping_pong_capacity = minPingPongCapacity;
  bit allow_direct_hbm_access = allowDirectHbmAccess;
  string mosaic_schema_version = mosaicSchemaVersion;
  int pinned_llvm_major = 18;
  int index_bits = 64;
  list<string> dereferenceable_memory_spaces = ["vmem", "smem", "cmem"];
  list<string> dma_only_memory_spaces = ["hbm", "remote_hbm"];
  list<string> sync_memory_spaces = ["semaphore_mem"];
  string conservation_invariant = "free + in_flight_dma + ready_compute = capacity";
  bit seq_eligible = 0;
  bit gpu_eligible = 0;
  assert !ne(id, ""), "TPU target profile must have a profile_id";
  assert !ne(targetName, ""), "TPU target profile must have a target_name";
  assert !gt(vmemBytes, 0), "TPU VMEM budget must be positive";
  assert !gt(smemBytes, 0), "TPU SMEM budget must be positive";
  assert !and(!eq(tileSublanes, 8), !eq(tileLanes, 128)),
      "TPU VREG tile geometry must be (8, 128) sublanes x lanes";
  assert !gt(!size(mxuDtypes), 0),
      "TPU target profile must declare at least one MXU element type";
  assert !ge(minPingPongCapacity, 2),
      "TPU ping-pong double-buffer capacity must be at least 2";
  assert !not(allowDirectHbmAccess),
      "TPU off-chip HBM cannot be directly dereferenced; DMA is mandatory";
  assert !ne(mosaicSchemaVersion, ""),
      "TPU target profile must pin a Mosaic schema version";
}

def Metreon_TpuV4Profile
    : MetreonTpuTargetProfile<"tpu.mosaic.v4.v1", "tpu-v4",
                              16777216, 1048576, 8, 128,
                              ["bf16", "f32", "i8"], 2, 0, "mosaic_tpu_v1">;

def Metreon_TpuV5eProfile
    : MetreonTpuTargetProfile<"tpu.mosaic.v5e.v1", "tpu-v5e",
                              16777216, 1048576, 8, 128,
                              ["bf16", "f16", "f32", "i8"], 2, 0,
                              "mosaic_tpu_v1">;

def Metreon_TpuV5pProfile
    : MetreonTpuTargetProfile<"tpu.mosaic.v5p.v1", "tpu-v5p",
                              33554432, 2097152, 8, 128,
                              ["bf16", "f16", "f32", "i8", "f8e4m3fn"], 2, 0,
                              "mosaic_tpu_v1">;

def Metreon_TpuV6eProfile
    : MetreonTpuTargetProfile<"tpu.mosaic.v6e.v1", "tpu-v6e",
                              33554432, 2097152, 8, 128,
                              ["bf16", "f16", "f32", "i8", "f8e4m3fn"], 2, 0,
                              "mosaic_tpu_v1">;

def Metreon_MosaicTpuAbiContract {
  string schema_version = "mosaic_tpu_v1";
  int pinned_llvm_major = 18;
  string entry_op = "func.func";
  string core_type_attr = "tpu.core_type";
  string iteration_bounds_attr = "tpu.iteration_bounds";
  string dimension_semantics_attr = "tpu.dimension_semantics";
  string window_params_attr = "tpu.window_params";
  string hbm_arg_memory_space = "hbm";
  string scratch_alloc_op = "memref.alloca";
  string semaphore_alloc_op = "tpu.sem_alloc";
  string dma_enqueue_op = "tpu.enqueue_dma";
  string dma_wait_op = "tpu.wait_dma";
  string dma_wait_v2_op = "tpu.wait_dma2";
  list<string> required_standard_dialects =
      ["func", "scf", "arith", "math", "memref", "vector"];
  bit require_pure_scf = 1;
  bit forbid_cf_branches = 1;
  bit forbid_simt_ops = 1;
  bit forbid_direct_hbm_access = 1;
}

#endif // METREON_TPU_PROFILES_TD
