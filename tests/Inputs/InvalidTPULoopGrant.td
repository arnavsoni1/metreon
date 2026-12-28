include "MetreonTPUProfiles.td"

def InvalidTPULoopGrant
    : MetreonTpuLoopEvidenceProfile<"Tpu::Loop", "Tpu", 0, [Metreon_DmaCopy]>;
