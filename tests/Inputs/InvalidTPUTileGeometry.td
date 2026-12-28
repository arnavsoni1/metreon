include "MetreonTPUProfiles.td"

def InvalidTPUTileGeometry
    : MetreonTpuTargetProfile<"tpu.invalid.tile_geometry", "tpu-v5e",
                              16777216, 1048576, 4, 64, ["bf16"], 2, 0,
                              "mosaic_tpu_v1">;
