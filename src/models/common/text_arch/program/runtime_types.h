#pragma once
#include "models/common/text_arch/frontend/frontend.h"
#include "models/common/text_arch/program/program.h"

namespace ninfer::models::text_arch {
struct RuntimeTypes {
    using Frontend          = text_arch::Frontend;
    using PreparedPrompt    = text_arch::PreparedPrompt;
    using OutputSession     = text_arch::OutputSession;
    using PublishedOutput   = text_arch::PublishedOutput;
    using SequencePlanner   = text_arch::SequencePlanner;
    using SequencePlan      = text_arch::SequencePlan;
    using RequestBasePlan   = text_arch::RequestBasePlan;
    using SequenceHandle    = text_arch::SequenceHandle;
    using CheckpointHandle  = text_arch::CheckpointHandle;
    using CheckpointSummary = text_arch::CheckpointSummary;
    using SourceCandidate   = text_arch::SourceCandidate;
    using ResumeState       = text_arch::ResumeState;
    using ExecutionUnit     = text_arch::ExecutionUnit;
    using ExecutionUnitKind = text_arch::ExecutionUnitKind;
    using ContextProgress   = text_arch::ContextProgress;
    using PendingBatch      = text_arch::PendingBatch;
    using PrefillProgress   = text_arch::PrefillProgress;
    using ReplayProgress    = text_arch::ReplayProgress;
    using CommitResult      = text_arch::CommitResult;
    using DiscardResult     = text_arch::DiscardResult;
    using FinishResult      = text_arch::FinishResult;
    using AbortResult       = text_arch::AbortResult;
    using Program           = text_arch::Program;
    // Namespace-level, not nested in Program, so the runtime layer needs it named here to build the
    // payload an external cache hands back.
    using CheckpointExport  = text_arch::CheckpointExport;
    using CheckpointStateExport = text_arch::CheckpointStateExport;
    using CacheSessionKey   = text_arch::PreparedSessionKey;
};
} // namespace ninfer::models::text_arch
