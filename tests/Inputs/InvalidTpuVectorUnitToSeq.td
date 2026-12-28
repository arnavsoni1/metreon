include "MetreonTPUProfiles.td"
include "Conversion/GraphIRToSeq.td"

def InvalidTpuVectorUnitToSeq
    : GraphIRToSeqRule<Metreon_TpuVectorUnit, "invalid_tpu_vpu_seq",
                       ["seq.compreg"], ["must fail seq_eligible assert"]>;
