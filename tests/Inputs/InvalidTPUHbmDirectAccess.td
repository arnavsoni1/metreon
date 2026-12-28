include "MetreonTPUProfiles.td"

def InvalidTPUHbmDirectAccess
    : MetreonTpuTargetProfile<"tpu.invalid.direct_hbm", "tpu-v5e",
                              16777216, 1048576, 8, 128, ["bf16"], 2, 1,
                              "mosaic_tpu_v1">;
